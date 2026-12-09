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

from alpha_car import BLACK_COMMANDS, RX, CarNotFound, find_car
from head_model import CHANNELS, MODEL, ROOT, closed_score, normalize, tilt_command
from panel_signal import read_band

NAMES = {"F": "Вперёд", "B": "Назад", "L": "Влево", "R": "Вправо", "S": "Стоп"}
PAYLOAD = {
    "F": BLACK_COMMANDS[b"F,35"],
    "L": BLACK_COMMANDS[b"L,35"],
    "R": BLACK_COMMANDS[b"R,35"],
    "S": BLACK_COMMANDS[b"S"],
    "B": BLACK_COMMANDS[b"B,35"],
}
CAR = "neuro_car_black"
TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
PAPER, INK, MUTED = "#f6f7f5", "#192b29", "#51635e"
COLORS = ("#007e72", "#5a62ab", "#ac572a", "#784c86")


class Car:
    def __init__(self, log):
        self.log = log
        self.client = None
        self.lock = asyncio.Lock()
        self.version = 0
        self.turn_payloads = {}

    async def connect(self):
        target = await find_car(CAR)
        client = BleakClient(target, timeout=12)
        try:
            await client.connect()
            await self.write(client, "S")
            self.turn_payloads.clear()
        except BaseException:
            if client.is_connected:
                await client.disconnect()
            raise
        self.client = client
        print(f"{CAR} [{target.address}] · подключена, отправлен стоп", flush=True)

    @property
    def connected(self):
        return self.client is not None and self.client.is_connected

    async def write(self, client, key, payload=None):
        payload = payload or PAYLOAD[key]
        try:
            await asyncio.wait_for(client.write_gatt_char(RX, payload), 2)
        except Exception as exc:
            self.log("ble_error", command=key, error=repr(exc))
            raise
        self.log("ble_write", command=key, payload=payload.decode())

    async def reply(self, expected):
        for _ in range(5):
            await asyncio.sleep(0.04)
            value = await asyncio.wait_for(self.client.read_gatt_char(TX), 1)
            if value.strip() == expected:
                return True
        return False

    async def drive(self, key):
        if key not in ("L", "R"):
            await self.write(self.client, key)
            return True
        if key not in self.turn_payloads:
            await self.write(self.client, "S")
            tx = self.client.services.get_characteristic(TX)
            if tx is not None and "read" in tx.properties and await self.reply(b"ACK"):
                await self.write(self.client, "ping", b"ping")
                if await self.reply(b"OK"):
                    for payload in (PAYLOAD[key], f"{key},35".encode()):
                        await self.write(self.client, key, payload)
                        if await self.reply(b"ACK"):
                            self.turn_payloads[key] = payload
                            self.log("turn_ack", command=key, payload=payload.decode())
                            return True
                    self.turn_payloads[key] = None
                    self.log("turn_unconfirmed", command=key)
            if key not in self.turn_payloads:
                self.turn_payloads[key] = PAYLOAD[key]
        payload = self.turn_payloads[key]
        if payload is None:
            await self.write(self.client, "S")
            return False
        await self.write(self.client, key, payload)
        return True

    async def stop(self):
        self.version += 1
        async with self.lock:
            if self.connected:
                await self.write(self.client, "S")

    async def pulse(self, key, report):
        self.version += 1
        version = self.version
        status = "Стоп"
        try:
            async with self.lock:
                if version != self.version or not self.connected:
                    return
                if not await self.drive(key):
                    status = f"Стоп · плата не подтвердила «{NAMES[key]}»"
                    return
            report(NAMES[key])
            await asyncio.sleep(0.6)
        finally:
            if version == self.version:
                await self.stop()
                report(status)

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
    def __init__(self, root, serial, log):
        self.root, self.car, self.log = root, Car(log), log
        self.serial = tk.StringVar(value=serial)
        self.band_status = tk.StringVar(value="Отключена")
        self.car_status = tk.StringVar(value="Отключена")
        self.signal_status = tk.StringVar(value="—")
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
        self.pulse_task = None
        self.reset_model()

        root.title("ЭЭГ и машинка")
        root.geometry("860x650")
        root.minsize(630, 545)
        root.configure(bg=PAPER)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Helvetica", 12), background=PAPER, foreground=INK)
        style.configure("TButton", padding=(10, 7))
        style.configure("Title.TLabel", font=("Helvetica", 23, "bold"))
        style.configure("H.TLabel", font=("Helvetica", 14, "bold"))
        style.configure(
            "Stop.TButton", foreground="#9d362e", font=("Helvetica", 12, "bold")
        )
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
        ttk.Label(devices, text=CAR).grid(row=1, column=1, sticky="w")
        self.band_button = ttk.Button(
            devices, text="Подключить", command=self.toggle_band
        )
        self.band_button.grid(row=0, column=3, sticky="ew", pady=2)
        self.car_button = ttk.Button(
            devices, text="Подключить", command=lambda: self.run(self.toggle_car())
        )
        self.car_button.grid(row=1, column=3, sticky="ew", pady=2)

        header = ttk.Frame(page)
        header.pack(fill="x", pady=(6, 3))
        ttk.Label(header, text="Сигнал ЭЭГ", style="H.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.signal_status).pack(side="right")
        self.canvas = tk.Canvas(
            page,
            bg="#ffffff",
            height=180,
            highlightthickness=1,
            highlightbackground="#d2dfd8",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: plot(self.canvas, self.data))

        tabs = ttk.Notebook(page)
        tabs.pack(fill="x", pady=(12, 5))
        manual = ttk.Frame(tabs, padding=10)
        model = ttk.Frame(tabs, padding=10)
        tabs.add(manual, text="Вручную")
        tabs.add(model, text="По повязке")
        tabs.select(model)
        self.directions = []
        for i, key in enumerate(("L", "F", "B", "R")):
            b = ttk.Button(manual, text=NAMES[key], command=lambda k=key: self.drive(k))
            b.grid(row=0, column=i, sticky="ew", padx=2)
            manual.columnconfigure(i, weight=1)
            self.directions.append(b)
        ttk.Label(manual, text="Одно нажатие — импульс 0,6 с.").grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(7, 0)
        )
        self.calibrate = ttk.Button(model, text="Калибровать", command=self.begin_step)
        self.calibrate.grid(row=0, column=0, sticky="w")
        self.try_model = ttk.Button(model, text="Начать движение", command=self.arm)
        self.try_model.grid(row=0, column=1, padx=6)
        tabs.bind("<<NotebookTabChanged>>", lambda _: self.disarm())
        ttk.Label(model, textvariable=self.preview, wraplength=560).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(7, 0)
        )
        footer = ttk.Frame(page)
        footer.pack(fill="x")
        ttk.Label(footer, text="Команда:").pack(side="left")
        ttk.Label(footer, textvariable=self.action, style="H.TLabel").pack(
            side="left", padx=6
        )
        ttk.Button(
            footer, text="Стоп  ·  пробел", style="Stop.TButton", command=self.stop
        ).pack(side="right")
        root.bind_class("CarStop", "<KeyPress-space>", lambda _: self.stop_key())
        root.bind_class("CarStop", "<KeyRelease-space>", lambda _: "break")

        def stop_binding(widget):
            widget.bindtags(("CarStop", *widget.bindtags()))
            for child in widget.winfo_children():
                stop_binding(child)

        stop_binding(root)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def reset_model(self):
        self.threshold = None
        self.neutral = None
        self.step = 0
        self.collecting = False
        self.open_score = None
        self.eyes_closed = None
        self.decision = "S"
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

    async def toggle_car(self):
        if self.disconnecting:
            return
        if self.connect_task:
            self.connect_task.cancel()
            return
        self.connect_task = asyncio.current_task()
        try:
            if self.car.connected:
                self.disconnecting = True
                self.car_button.state(["disabled"])
                self.disarm()
                await self.car.disconnect()
                self.car_status.set("Отключена")
                self.log("car_disconnected")
            else:
                self.car_button.configure(text="Отменить")
                self.car_status.set("Ищу машинку…")
                while True:
                    try:
                        await self.car.connect()
                        break
                    except CarNotFound as exc:
                        self.log("car_search", detail=str(exc))
                        self.car_status.set(f"Поиск продолжается. {exc}")
                self.car_status.set("Подключена · BLE")
                self.log("car_connected", address=self.car.client.address)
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

    def drive(self, key):
        if self.car.connected and not self.disconnecting and not self.closing:
            self.pulse_task = self.run(self.car.pulse(key, self.action.set))

    def stop(self):
        self.armed = False
        self.log("stop")
        if self.model_task and not self.model_task.done():
            self.model_task.cancel()
        self.model_task = None
        if self.pulse_task and not self.pulse_task.done():
            self.pulse_task.cancel()
        self.pulse_task = None

        async def send():
            await self.car.stop()
            self.action.set("Стоп" if self.car.connected else "Машинка отключена")

        self.run(send())

    def disarm(self):
        if self.armed:
            self.stop()

    def stop_key(self):
        self.stop()
        return "break"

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
            "Смотри прямо с открытыми глазами",
            "Закрой глаза на 12 с",
            "Открой глаза и держи голову ровно",
        )[self.step]

    def model(self, d):
        if not self.weights or tuple(d["names"]) != CHANNELS:
            self.disarm()
            self.decision = "S"
            self.threshold = None
            self.preview.set("Для этих каналов нет обученной модели")
            return
        score = closed_score(d["alpha"], self.weights)
        end, pose = d["end"], d["pose"]
        if self.collecting:
            elapsed = end - self.start
            if self.step < 2:
                if end >= self.next_window:
                    self.next_window = end + 3
                    if score is not None:
                        self.values.append(score)
                duration = 12
            else:
                if elapsed >= 1 and pose is not None:
                    self.values.append(pose)
                duration = 3
            if elapsed < duration:
                self.preview.set(
                    f"{self.instruction()} · ещё {int(np.ceil(duration - elapsed))} с"
                )
                return
            self.collecting = False
            if len(self.values) < (2 if self.step < 2 else 4):
                self.notice = "Мало чистых данных. "
                return
            value = np.median(self.values, axis=0)
            if self.step == 0:
                self.open_score = value
            elif self.step == 1:
                separation = value - self.open_score
                if separation < 0.10:
                    self.reset_model()
                    self.notice = "Глаза плохо различаются. "
                    return
                self.eye_limit = (self.open_score + value) / 2
                self.eye_margin = 0.15 * separation
            else:
                if np.linalg.norm(value) < 0.95:
                    self.notice = "Голова двигалась. "
                    return
                self.neutral = normalize(value)
            self.step += 1
            if self.step == 3 or (self.step == 2 and d["source"] == "Capsule"):
                self.threshold = self.eye_limit
                self.log("calibrated", threshold=self.threshold, margin=self.eye_margin,
                         steering=self.neutral is not None,
                         neutral=self.neutral.tolist() if self.neutral is not None else None)

        estimate = (
            "помеха" if score is None else ("закрыты" if score >= 0.5 else "открыты")
        )
        if self.threshold is None:
            self.preview.set(
                f"{self.notice}{self.instruction()} · нажми «Записать». ЭЭГ: {estimate}"
            )
            return
        key = "S"
        if score is None:
            self.eyes_closed = None
        else:
            if self.eyes_closed is None:
                self.eyes_closed = score >= self.threshold
            elif score >= self.threshold + self.eye_margin:
                self.eyes_closed = True
            elif score <= self.threshold - self.eye_margin:
                self.eyes_closed = False
            if self.eyes_closed:
                key = "B"
            elif self.neutral is None:
                key = "F"
            else:
                key = tilt_command(
                    pose, self.neutral, self.weights["offsets"], self.decision
                )
        if key != self.decision:
            self.stable_since = time.monotonic()
        self.decision = key
        hint = (
            " · только глаза (Capsule). Для наклонов нужен поток SDK"
            if d["source"] == "Capsule"
            else " · ровно / наклон к плечу"
        )
        self.preview.set(f"Прогноз: {NAMES[key]}{hint}")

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

    def control(self):
        now = time.monotonic()
        if not self.armed:
            return
        age = now - self.updated
        if (
            age > self.stream_timeout()
            or not self.car.connected
        ):
            self.disarm()
            return
        if self.model_task and not self.model_task.done():
            return
        key = self.decision
        if key != "S" and now - self.stable_since < 0.45:
            return
        unsupported = key in self.car.turn_payloads and self.car.turn_payloads[key] is None
        if key == self.last_command and (key == "S" or unsupported or now - self.last_write < 0.5):
            return
        self.model_task = self.run(self.send_model_command(key))

    async def send_model_command(self, key):
        try:
            async with self.car.lock:
                if not self.armed or key != self.decision or not self.car.connected:
                    return
                accepted = await self.car.drive(key)
                self.last_command = key
                self.last_write = time.monotonic()
                self.action.set(NAMES[key] if accepted else f"Стоп · плата не подтвердила «{NAMES[key]}»")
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
                self.log("band_end", reason=d or "disconnected")
            elif not self.cancel.is_set():
                stamp, d = d
                if time.monotonic() - stamp > 1:
                    continue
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
                         signal_time=d["end"], alpha=a, closed_score=closed_score(a, self.weights) if self.weights else None,
                         pose=None if d["pose"] is None else d["pose"].tolist(),
                         calibrated=self.threshold is not None, decision=self.decision,
                         armed=self.armed)
                plot(self.canvas, d)
        if self.data and time.monotonic() - self.updated > self.stream_timeout():
            self.band_status.set("Ждём свежие данные…")
            self.clear_signal()
        if self.car.client and not self.car.connected and not self.connect_task:
            self.car.client = None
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
            text="Остановить" if self.armed else "Начать движение"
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
    parser.add_argument("--connect", action="store_true")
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
    log("started", serial=args.serial, car=CAR)
    panel = Panel(root, args.serial, log)
    try:
        if args.connect:
            panel.toggle_band()
            panel.run(panel.toggle_car())
        while not panel.closing:
            root.update()
            panel.tick()
            await asyncio.sleep(0.035)
    finally:
        panel.close()
        for task in (panel.model_task, panel.pulse_task):
            if task and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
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
