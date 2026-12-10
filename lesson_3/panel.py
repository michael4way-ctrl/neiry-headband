import argparse
import asyncio
import json
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk

import numpy as np
from bleak import BleakClient

from alpha_car import CAR_PROTOCOLS, RX, CarNotFound, command_payload, find_car
from contact_map import ContactMap
from head_model import CHANNELS, MODEL, ROOT, closed_score
from panel_signal import read_band

NAMES = {"F": "Вперёд", "B": "Назад", "S": "Стоп"}
COMMANDS = {"F": b"F,100", "B": b"B,100", "S": b"S"}
PAPER, INK, MUTED = "#f6f7f5", "#192b29", "#51635e"
COLORS = ("#007e72", "#5a62ab", "#ac572a", "#784c86")


class Car:
    def __init__(self, log):
        self.log = log
        self.client = None
        self.name = "neuro_car_black"
        self.lock = asyncio.Lock()

    async def connect(self, name):
        target = await find_car(name)
        self.name = name
        client = BleakClient(target, timeout=12)
        try:
            await client.connect()
            await self.write(client, "S")
        except BaseException:
            if client.is_connected:
                await client.disconnect()
            raise
        self.client = client
        print(f"{name} [{target.address}] · подключена, отправлен стоп", flush=True)

    @property
    def connected(self):
        return self.client is not None and self.client.is_connected

    async def write(self, client, key):
        payload = command_payload(COMMANDS[key], CAR_PROTOCOLS[self.name])
        start = time.monotonic()
        try:
            await asyncio.wait_for(client.write_gatt_char(RX, payload), 2)
        except Exception as exc:
            self.log("ble_error", car=self.name, command=key, error=repr(exc))
            raise
        self.log("ble_write", car=self.name, command=key, payload=payload.decode(),
                 write_ms=round((time.monotonic() - start) * 1000, 2))

    async def stop(self):
        async with self.lock:
            if self.connected:
                await self.write(self.client, "S")

    async def disconnect(self):
        try:
            await self.stop()
        finally:
            client, self.client = self.client, None
            if client and client.is_connected:
                await client.disconnect()


def plot(canvas, data):
    canvas.delete("all")
    w, h = canvas.winfo_width(), canvas.winfo_height()
    if w < 60 or h < 60:
        return
    if data is None:
        canvas.create_text(w / 2, h / 2, text="Ожидание свежего сигнала", fill=MUTED)
        return
    x0, x1, top, bottom = 78, w - 15, 8, h - 26
    samples = data["samples"]
    if samples is None:
        canvas.create_text(w / 2, h / 2, text="Помеха в ЭЭГ", fill=MUTED)
        return
    centered = samples - np.median(samples, axis=0)
    span = max(10, float(np.max(np.abs(centered))))
    height = (bottom - top) / len(data["names"])
    for sec in range(4):
        x = x0 + (x1 - x0) * sec / 3
        canvas.create_line(x, top, x, bottom, fill="#e1e9e5", dash=(2, 4))
        canvas.create_text(x, bottom + 14, text=f"{sec - 3} с", fill=MUTED)
    for i, name in enumerate(data["names"]):
        y = top + (i + 0.5) * height
        color = COLORS[i % len(COLORS)]
        canvas.create_text(
            8, y - 10, text=name, anchor="w", fill=color, font=("Helvetica", 12, "bold")
        )
        canvas.create_text(8, y + 10, text=f"±{span:.0f} мкВ", anchor="w", fill=MUTED)
        canvas.create_line(x0, y, x1, y, fill="#d6e0db")
        xs = np.linspace(x0, x1, len(samples))
        ys = y - centered[:, i] * (0.43 * height / span)
        canvas.create_line(
            *np.column_stack((xs, ys)).ravel().tolist(), fill=color, width=1.5
        )


class Panel:
    def __init__(self, root, serial, log, car_name="neuro_car_black", *, chimera=False):
        self.root, self.car, self.log = root, Car(log), log
        self.chimera = chimera
        self.serial = tk.StringVar(value=serial)
        self.band_status = tk.StringVar(value="Отключена")
        self.car_status = tk.StringVar(value="Отключена")
        self.signal_status = tk.StringVar(value="—")
        self.contact_status = tk.StringVar(value="Нет показаний")
        self.contact_at = None
        self.action = tk.StringVar(value="—")
        self.preview = tk.StringVar(value="Нужна калибровка")
        self.reader = self.cancel = self.data = self.connect_task = None
        self.messages = queue.Queue()
        self.updated = 0
        self.closing = self.disconnecting = False
        self.weights = json.loads(MODEL.read_text()) if MODEL.exists() else None
        self.armed = False
        self.last_command = None
        self.last_write = 0.
        self.model_task = None
        self.manual_direction = None
        self.reset_model()

        root.title("ЭЭГ и машинка")
        root.geometry("1000x660")
        root.minsize(740, 590)
        root.configure(bg=PAPER)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Helvetica", 12), background=PAPER, foreground=INK)
        style.configure("TButton", padding=(10, 7))
        style.configure("Title.TLabel", font=("Helvetica", 23, "bold"))
        style.configure("H.TLabel", font=("Helvetica", 14, "bold"))
        page = ttk.Frame(root, padding=18)
        page.pack(expand=True, fill="both")
        ttk.Label(page, text="ЭЭГ и машинка", style="Title.TLabel").pack(anchor="w")
        devices = ttk.Frame(page, padding=(0, 8))
        devices.pack(fill="x")
        devices.columnconfigure(2, weight=1)
        for row, name, status in (
            (0, "Повязка", self.band_status),
            (1, "Машинка", self.car_status),
        ):
            ttk.Label(devices, text=name, style="H.TLabel").grid(
                row=row, column=0, sticky="w", padx=(0, 14)
            )
            ttk.Label(devices, textvariable=status, wraplength=265).grid(
                row=row, column=2, sticky="w", padx=12
            )
        self.entry = ttk.Entry(devices, textvariable=self.serial, width=15)
        self.entry.grid(row=0, column=1, sticky="w")
        self.car_picker = ttk.Combobox(
            devices, values=tuple(CAR_PROTOCOLS), state="readonly", width=16
        )
        self.car_picker.set(car_name)
        self.car_picker.grid(row=1, column=1, sticky="w")
        self.band_button = ttk.Button(
            devices, text="Подключить", command=self.toggle_band
        )
        self.band_button.grid(row=0, column=3, sticky="ew", pady=2)
        self.car_button = ttk.Button(
            devices, text="Подключить", command=lambda: self.run(self.toggle_car())
        )
        self.car_button.grid(row=1, column=3, sticky="ew", pady=2)

        signals = ttk.Frame(page)
        signals.pack(fill="both", expand=True, pady=(6, 0))
        signals.columnconfigure(0, weight=1)
        signals.rowconfigure(1, weight=1)
        header = ttk.Frame(signals)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        ttk.Label(header, text="Сигнал ЭЭГ", style="H.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.signal_status).pack(side="right")
        self.canvas = tk.Canvas(
            signals,
            bg="#ffffff",
            width=280,
            height=180,
            highlightthickness=1,
            highlightbackground="#d2dfd8",
        )
        self.canvas.grid(row=1, column=0, rowspan=2, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _: plot(self.canvas, self.data))

        ttk.Label(signals, text="Контакт электродов", style="H.TLabel").grid(
            row=0, column=1, sticky="w", padx=(12, 0), pady=(0, 3))
        self.contacts = ContactMap(signals)
        self.contacts.grid(row=1, column=1, sticky="nsew", padx=(12, 0))
        ttk.Label(signals, textvariable=self.contact_status).grid(
            row=2, column=1, sticky="w", padx=(12, 0), pady=(3, 0))

        tabs = ttk.Notebook(page)
        tabs.pack(fill="x", pady=(12, 5))
        manual = ttk.Frame(tabs, padding=10)
        model = ttk.Frame(tabs, padding=10)
        tabs.add(manual, text="Вручную")
        tabs.add(model, text="По повязке")
        tabs.select(model)
        self.directions = []
        for i, key in enumerate(("F", "B")):
            b = ttk.Button(manual, text=NAMES[key], command=lambda k=key: self.drive(k))
            b.grid(row=0, column=i, sticky="ew", padx=2)
            manual.columnconfigure(i, weight=1)
            self.directions.append(b)
        ttk.Label(manual, text="Выбранное направление действует до смены направления или выхода из режима.").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(7, 0)
        )
        self.calibrate = ttk.Button(model, text="Калибровать", command=self.begin_step)
        self.calibrate.grid(row=0, column=0, sticky="w")
        self.try_model = ttk.Button(model, text="Начать движение", command=self.arm)
        self.try_model.grid(row=0, column=1, padx=6)
        tabs.bind("<<NotebookTabChanged>>", lambda _: self.finish_drive())
        ttk.Label(model, textvariable=self.preview, wraplength=560).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(7, 0)
        )
        footer = ttk.Frame(page)
        footer.pack(fill="x")
        ttk.Label(footer, text="Команда:").pack(side="left")
        ttk.Label(footer, textvariable=self.action, style="H.TLabel").pack(
            side="left", padx=6
        )
        root.protocol("WM_DELETE_WINDOW", self.close)

    def reset_model(self):
        self.threshold = None
        self.step = 0
        self.collecting = False
        self.open_score = None
        self.eyes_closed = None
        self.decision = None
        self.notice = ""
        self.stable_since = time.monotonic()
        self.preview.set("Ждём сигнал повязки")

    def run(self, coro):
        task = asyncio.create_task(coro)

        def done(t):
            if not t.cancelled() and t.exception():
                self.action.set(f"Ошибка: {t.exception()}")

        task.add_done_callback(done)
        return task

    def toggle_band(self):
        if self.reader:
            self.cancel.set()
            self.band_button.state(["disabled"])
            self.band_status.set("Отключение…")
            self.clear_signal()
            self.clear_contacts()
            return
        serial = self.serial.get().strip()
        if not serial.isdigit():
            self.band_status.set("Введи серийный номер")
            return
        self.cancel = threading.Event()
        self.band_status.set("Поиск…")
        self.entry.state(["disabled"])
        self.band_button.configure(text="Отключить")

        def worker():
            error = ""
            try:
                read_band(
                    serial,
                    lambda data: self.messages.put(("frame", (time.monotonic(), data))),
                    self.cancel,
                    lambda values, source: self.messages.put(
                        ("contact", (time.monotonic(), values, source))),
                    chimera=self.chimera,
                )
            except Exception as exc:
                error = str(exc)
            self.messages.put(("end", error))

        self.reader = threading.Thread(target=worker, daemon=True)
        self.reader.start()

    def clear_signal(self):
        self.disarm()
        self.data = None
        self.signal_status.set("—")
        self.reset_model()
        plot(self.canvas, None)

    def clear_contacts(self):
        self.contact_at = None
        self.contacts.update_values({})
        self.contact_status.set("Нет свежих показаний")

    async def toggle_car(self):
        if self.disconnecting:
            return
        if self.connect_task:
            self.connect_task.cancel()
            return
        self.connect_task = asyncio.current_task()
        name = self.car_picker.get()
        self.car_picker.state(["disabled"])
        try:
            if self.car.connected:
                self.disconnecting = True
                self.car_button.state(["disabled"])
                self.finish_drive()
                await self.car.disconnect()
                self.car_status.set("Отключена")
                self.log("car_disconnected")
            else:
                self.car_button.configure(text="Отменить")
                self.car_status.set(f"Ищу {name}…")
                while True:
                    try:
                        await self.car.connect(name)
                        break
                    except CarNotFound as exc:
                        self.log("car_search", car=name, detail=str(exc))
                        self.car_status.set(f"Поиск продолжается. {exc}")
                self.car_status.set("Подключена · BLE")
                self.log("car_connected", car=name, address=self.car.client.address)
                self.action.set("Стоп")
        except asyncio.CancelledError:
            self.car_status.set("Поиск отменён")
            raise
        except Exception as exc:
            self.car_status.set(str(exc) or "Не удалось подключиться")
        finally:
            self.connect_task = None
            self.disconnecting = False
            self.car_button.configure(
                text="Отключить" if self.car.connected else "Подключить"
            )
            self.car_button.state(["!disabled"])
            if not self.car.connected:
                self.car_picker.state(["!disabled"])

    def drive(self, key):
        if self.car.connected and not self.disconnecting and not self.closing:
            self.manual_direction = key
            self.control()

    def stop(self):
        self.armed = False
        self.log("stop")
        if self.model_task and not self.model_task.done():
            self.model_task.cancel()
        self.model_task = None
        self.manual_direction = None
        self.last_command = None

        async def send():
            await self.car.stop()
            self.action.set("Стоп" if self.car.connected else "Машинка отключена")

        self.run(send())

    def disarm(self):
        if self.armed:
            self.stop()

    def finish_drive(self):
        if self.armed or self.manual_direction:
            self.stop()

    def begin_step(self):
        if not self.data or self.collecting or not self.weights:
            return
        self.disarm()
        if self.threshold is not None:
            self.reset_model()
        self.notice = ""
        self.collecting = True
        self.values = []
        self.start = self.data["end"]
        self.next_window = self.start + 4
        self.log("calibration_start", step=self.step, cue=self.instruction())
        self.preview.set(self.instruction())

    def instruction(self):
        return (
            "Смотри прямо с открытыми глазами 12 с",
            "Закрой глаза на 12 с",
        )[self.step]

    def model(self, d):
        if not self.weights or tuple(d["names"]) != CHANNELS:
            self.disarm()
            self.reset_model()
            self.preview.set("Для этих каналов нет обученной модели")
            return
        score = closed_score(d["alpha"], self.weights)
        end = d["end"]
        if self.collecting:
            elapsed = end - self.start
            if end >= self.next_window:
                self.next_window = end + 3
                if score is not None:
                    self.values.append(score)
            if elapsed < 12:
                self.preview.set(
                    f"{self.instruction()} · ещё {int(np.ceil(12 - elapsed))} с"
                )
                return
            self.collecting = False
            if len(self.values) < 2:
                self.notice = "Мало чистых данных. "
                return
            value = float(np.median(self.values))
            if self.step == 0:
                self.open_score = value
                self.step = 1
            else:
                separation = value - self.open_score
                if separation < 0.10:
                    self.reset_model()
                    self.notice = "Глаза плохо различаются. "
                    return
                self.threshold = (self.open_score + value) / 2
                self.eye_margin = 0.15 * separation
                self.log("calibrated", threshold=self.threshold, margin=self.eye_margin)

        estimate = (
            "помеха" if score is None else ("закрыты" if score >= 0.5 else "открыты")
        )
        if self.threshold is None:
            self.preview.set(
                f"{self.notice}{self.instruction()} · нажми «Записать». ЭЭГ: {estimate}"
            )
            return
        if score is None:
            self.decision = None
            held = self.last_command if self.armed else None
            self.eyes_closed = (held == "B") if held else None
            message = f"Продолжаем {NAMES[held].lower()}" if held else "Ждём сигнал"
            self.preview.set(f"Помеха в ЭЭГ · {message}")
            return

        if self.eyes_closed is None:
            self.eyes_closed = score >= self.threshold
        elif score >= self.threshold + self.eye_margin:
            self.eyes_closed = True
        elif score <= self.threshold - self.eye_margin:
            self.eyes_closed = False
        key = "B" if self.eyes_closed else "F"
        if key != self.decision:
            self.stable_since = time.monotonic()
        self.decision = key
        eyes = "закрыты" if self.eyes_closed else "открыты"
        self.preview.set(f"Глаза {eyes} → {NAMES[key]}")

    def arm(self):
        if self.armed:
            self.stop()
        elif (
            self.car.connected
            and self.threshold is not None
            and self.data
            and time.monotonic() - self.updated < self.stream_timeout()
        ):
            self.last_command = None
            self.armed = True
            self.log("drive_enabled")
            self.stable_since = time.monotonic()

    def stream_timeout(self):
        return 3.5 if self.data and self.data["source"] == "Capsule" else 1.0

    def drive_direction(self):
        if self.armed:
            return self.decision or self.last_command
        return self.manual_direction

    def control(self):
        now = time.monotonic()
        if self.armed and now - self.updated > self.stream_timeout():
            self.disarm()
            return
        if not self.car.connected:
            self.finish_drive()
            return
        if self.model_task and not self.model_task.done():
            return
        key = self.drive_direction()
        if not key:
            return
        if key == self.last_command:
            if now - self.last_write < 0.5:
                return
        elif self.armed and now - self.stable_since < 0.25:
            return
        self.model_task = self.run(self.send_model_command(key))

    async def send_model_command(self, key):
        try:
            async with self.car.lock:
                if key != self.drive_direction() or not self.car.connected:
                    return
                await self.car.write(self.car.client, key)
                self.last_command = key
                self.last_write = time.monotonic()
                self.action.set(NAMES[key])
        except Exception:
            self.stop()
            raise

    def tick(self):
        while not self.messages.empty():
            kind, d = self.messages.get_nowait()
            if kind == "end":
                self.band_status.set(
                    "Отключена" if self.cancel.is_set() or not d else d
                )
                self.reader = None
                self.entry.state(["!disabled"])
                self.band_button.configure(text="Подключить")
                self.band_button.state(["!disabled"])
                self.clear_signal()
                self.clear_contacts()
                self.log("band_end", reason=d or "disconnected")
            elif kind == "contact":
                stamp, values, source = d
                if not self.cancel.is_set() and time.monotonic() - stamp < 5:
                    self.contact_at = stamp
                    self.contacts.update_values(values)
                    self.contact_status.set(f"Вид сверху · {source}" if values else "Нет показаний")
            elif not self.cancel.is_set():
                stamp, d = d
                if time.monotonic() - stamp > 1:
                    continue
                queue_ms = round((time.monotonic() - stamp) * 1000, 2)
                if d is None:
                    self.clear_signal()
                    self.log("eeg_gap")
                    self.band_status.set("Ожидание непрерывного окна ЭЭГ")
                    continue
                self.data = d
                self.updated = stamp
                self.band_status.set(f"Подключена · {d['source']} · {d['rate']} Гц")
                a = d["alpha"]
                self.signal_status.set(
                    "Альфа 8–13 Гц: " + ("помеха" if a is None else f"{a:.0%}")
                )
                self.model(d)
                self.log("frame", source=d["source"], serial=self.serial.get(),
                         analysis_ms=d["analysis_ms"], queue_ms=queue_ms,
                         signal_time=d["end"], alpha=a, closed_score=closed_score(a, self.weights) if self.weights else None,
                         calibrated=self.threshold is not None, decision=self.decision,
                         armed=self.armed)
                plot(self.canvas, d)
        if self.contact_at is not None and time.monotonic() - self.contact_at >= 5:
            self.clear_contacts()
        if self.data and time.monotonic() - self.updated > self.stream_timeout():
            self.band_status.set("Ждём свежие данные…")
            self.clear_signal()
        if self.car.client and not self.car.connected and not self.connect_task:
            self.car.client = None
            self.car_picker.state(["!disabled"])
            self.car_status.set("Связь потеряна")
            self.car_button.configure(text="Подключить")
            self.action.set("Нет связи")
            self.log("car_disconnected")
        self.control()
        can_drive = self.car.connected and not self.disconnecting
        for b in self.directions:
            b.state(["!disabled" if can_drive else "disabled"])
        self.calibrate.configure(
            text="Заново" if self.threshold is not None else "Записать"
        )
        self.calibrate.state(
            [
                "!disabled"
                if self.data
                and self.weights
                and tuple(self.data["names"]) == CHANNELS
                and not self.collecting
                else "disabled"
            ]
        )
        self.try_model.configure(
            text="Завершить заезд" if self.armed else "Начать движение"
        )
        self.try_model.state(
            [
                "!disabled"
                if can_drive and self.data and self.threshold is not None
                else "disabled"
            ]
        )

    def close(self):
        self.closing = True
        self.armed = False
        if self.cancel:
            self.cancel.set()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="822580")
    parser.add_argument("--car", choices=CAR_PROTOCOLS, default="neuro_car_black")
    parser.add_argument("--connect", action="store_true")
    parser.add_argument("--connect-band", action="store_true", help="открыть мониторинг повязки")
    parser.add_argument("--chimera", action="store_true", help="читать текущую запись Capsule Chimera на macOS")
    args = parser.parse_args()
    root = tk.Tk()
    folder = ROOT / "recordings" / "panel"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    journal = path.open("x", encoding="utf-8", buffering=1)

    def log(event, **fields):
        row = dict(time=datetime.now().astimezone().isoformat(timespec="milliseconds"), event=event, **fields)
        journal.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Журнал пульта: {path}", flush=True)
    panel = Panel(root, args.serial, log, car_name=args.car, chimera=args.chimera)
    log("started", serial=args.serial, car=panel.car_picker.get(),
        source="Capsule" if args.chimera else "SDK")
    try:
        if args.connect or args.connect_band:
            panel.toggle_band()
        if args.connect:
            panel.run(panel.toggle_car())
        while not panel.closing:
            root.update()
            panel.tick()
            await asyncio.sleep(0.035)
    finally:
        panel.close()
        if panel.model_task and not panel.model_task.done():
            panel.model_task.cancel()
            await asyncio.gather(panel.model_task, return_exceptions=True)
        if panel.connect_task:
            task = panel.connect_task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        try:
            await panel.car.disconnect()
        finally:
            log("closed")
            journal.close()
            root.destroy()


if __name__ == "__main__":
    asyncio.run(main())
