import argparse
import csv
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import h5py
import numpy as np

from eeg_control import analyze

parser = argparse.ArgumentParser(description="Мысленные задания в активной сессии Capsule Chimera")
parser.add_argument("source", type=Path, help="открытый в Capsule файл session.h5")
parser.add_argument("--rest-test", action="store_true", help="покой и счёт, затем проверка морганий")
args = parser.parse_args()
with h5py.File(args.source, locking=False) as f:
    serial = str(f.attrs["deviceSerialNumber"])
    channels = list(f.attrs["channelNames"])

other = "покой" if args.rest_test else "маршрут"
tasks = ["счёт", other, other, "счёт", other, "счёт", "счёт", other]
seconds = 20 if args.rest_test else 15
if args.rest_test:
    tasks.extend(["контроль: покой", "контроль: моргания"])
instructions = {
    "счёт": "Мысленно вычитай 7 из 100. Губами не двигай.",
    "покой": "Спокойно смотри в одну точку.",
    "маршрут": "Представляй прогулку по знакомой дороге.",
    "контроль: покой": "Смотри в точку, постарайся сидеть неподвижно.",
    "контроль: моргания": "Смотри в ту же точку и мягко моргай примерно раз в две секунды.",
}
out = Path(__file__).resolve().parents[1] / "recordings" / time.strftime("session-%Y%m%d-%H%M%S")
out.mkdir(parents=True)
root = tk.Tk()
root.title(f"Тест ЭЭГ · {serial}")
root.geometry("730x610")
root.attributes("-topmost", True)
root.after(1800, lambda: root.attributes("-topmost", False))
title = tk.StringVar(value="Проверка сигнала")
message = tk.StringVar(value="Держи глаза открытыми. Подсказки будут меняться автоматически.\n"
                       "Поправь электроды, если оба канала постоянно отмечены как шумные.")
contact = tk.StringVar(value="Ждём сигнал Capsule…")
for value, size in [(title, 22), (message, 15), (contact, 13)]:
    tk.Label(root, textvariable=value, font=("", size), wraplength=680).pack(pady=8)

events = []
anchors = []
entries = []


def write_marks():
    with (out / "метки.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["block", "prompt", "start_unix_s", "end_unix_s", "self_report"])
        writer.writerows(events)


def poll():
    try:
        stamp = args.source.stat().st_mtime
        if not anchors or stamp != anchors[-1][0]:
            with h5py.File(args.source, locking=False) as f:
                chunk = f["Raw EEG"][-750:]
            last = chunk[-1]["timestamp"] / 1e6
            if args.source.stat().st_mtime == stamp and (not anchors or last > anchors[-1][1]):
                anchors.append((stamp, last))
                if not events and len(chunk) == 750:
                    data = np.column_stack([chunk[f"ch{i+1}"] for i in range(len(channels))])
                    rate = round(1e6 / np.median(np.diff(chunk["timestamp"])))
                    *_, good = analyze(data, rate, (13, 30))
                    status = [f"{name}: {'годен' if ok else 'шум'}" for name, ok in zip(channels, good)]
                    contact.set("Последнее окно ЭЭГ — " + "   ".join(status))
        if not anchors or time.time() - anchors[-1][0] > 6:
            contact.set("Нет свежего пакета ЭЭГ. Проверь Start Signal в Capsule.")
    except (OSError, KeyError, ValueError, IndexError):
        contact.set("Ждём пакет ЭЭГ…")
    if not entries:
        root.after(450, poll)


def export():
    wall, device = np.array(anchors).T
    with h5py.File(args.source, locking=False) as f:
        signal = f["Raw EEG"][:]
    times = signal["timestamp"] / 1e6
    with (out / "eeg.csv.tmp").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["block", "prompt", "eeg_time_s", *channels])
        for number, task, start, end, _ in events:
            start, end = start + 2, end - 1
            if start < wall[0] or end > wall[-1]:
                continue
            gaps = (wall[1:] > start) & (wall[:-1] < end) & (np.diff(wall) > 6)
            if gaps.any():
                continue
            a, b = np.interp([start, end], wall, device)
            for s in signal[(times >= a) & (times < b)]:
                writer.writerow([number, task, s["timestamp"] / 1e6,
                                 *(s[f"ch{i+1}"] for i in range(len(channels)))])
    (out / "eeg.csv.tmp").replace(out / "eeg.csv")


def save_reports():
    for event, field in zip(events, entries):
        event[-1] = field.get().strip() or "пропуск"
    write_marks()
    title.set("Метки сохранены")
    message.set("Можно снять повязку и закрыть окно.")
    button.destroy()


def review():
    if anchors[-1][0] < events[-1][3] - 1:
        title.set("Ждём последние отсчёты")
        root.after(700, review)
        return
    try:
        export()
    except OSError:
        root.after(700, review)
        return
    title.set("Что было в каждом блоке?")
    message.set("Оставь метку или исправь её. Если отвлёкся, напиши «пропуск».")
    contact.set("")
    for number, task, *_ in events:
        line = tk.Frame(root)
        line.pack()
        tk.Label(line, text=f"{number}. {task}", width=20, anchor="w").pack(side="left")
        field = tk.Entry(line, width=40)
        field.insert(0, task)
        field.pack(side="left")
        entries.append(field)
    button.configure(text="Сохранить мои метки", command=save_reports)
    button.pack(pady=12)


def advance():
    now = time.time()
    if events and events[-1][3] == "":
        events[-1][3] = now
        write_marks()
    if len(events) == len(tasks):
        review()
        return
    if not anchors or now - anchors[-1][0] > 6:
        title.set("Ждём свежую ЭЭГ")
        root.after(700, advance)
        return
    index = len(events)
    task = tasks[index]
    title.set(f"{index + 1} / {len(tasks)}     {task.upper()}")
    message.set(instructions[task])
    contact.set("")
    events.append([index + 1, task, now, "", ""])
    write_marks()
    root.after(1000 * (15 if index >= 8 else seconds), advance)


def start():
    button.pack_forget()
    advance()


button = ttk.Button(root, text="Начать тест", command=start)
button.pack(pady=16)
root.after(0, poll)
root.lift()
root.focus_force()
root.mainloop()
