import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lesson_1"))

from headband import connection, streaming, wait_for


def cue(text):
    print(text, flush=True)
    if sys.platform == "darwin":
        subprocess.Popen(["say", "-v", "Milena", text])
    else:
        print("\a", end="", flush=True)


def record(locator, device, session, folder):
    channels = device.get_channel_names()
    names = [channels.get_name_by_index(i) for i in range(len(channels))]
    rate = device.get_eeg_sample_rate()
    packet_rows = []

    def on_eeg(_, packet):
        for i in range(packet.get_samples_count()):
            values = [packet.get_raw_value(ch, i) for ch in range(len(names))]
            packet_rows.append((packet.get_timestamp(i), values))

    device.set_on_eeg(on_eeg)
    with streaming(device):
        wait_for(locator, lambda: bool(packet_rows), 12, "Повязка подключена, но ЭЭГ не поступает")
        print(f"Получен сигнал: {rate:g} Гц, каналы {', '.join(names)}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{session}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        partial = path.with_suffix(".partial.csv")
        with partial.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp_ms", "block", "condition", *names])
            conditions = ["open", "closed"] if session == "calibration" else ["closed", "open"]
            for block, condition in enumerate(conditions * 3, 1):
                start = packet_rows[-1][0]
                packet_rows.clear()
                cue("Открой глаза" if condition == "open" else "Закрой глаза")
                last = start
                deadline = time.monotonic() + 22
                while last - start < 15000:
                    locator.update()
                    for stamp, values in packet_rows:
                        if stamp > last + 500:
                            raise RuntimeError("Разрыв сигнала больше 0,5 с. Запись сохранена как partial.")
                        if last < stamp <= start + 15000:
                            label = condition if stamp - start >= 3000 else "transition"
                            writer.writerow([stamp, block, label, *values])
                        last = max(last, stamp)
                    if last - start < 15000:
                        packet_rows.clear()
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Поток ЭЭГ прервался. Запись сохранена как partial.")
                    time.sleep(0.01)
                file.flush()
        partial.rename(path)
        cue("Запись закончена. Можно открыть глаза.")
        return path


def main():
    parser = argparse.ArgumentParser(description="Запись ЭЭГ с метками положения глаз")
    parser.add_argument("session", choices=["calibration", "test"])
    parser.add_argument("--serial", help="серийный номер повязки")
    args = parser.parse_args()
    args.band = True
    with connection(args) as (locator, device):
        path = record(locator, device, args.session, ROOT / "recordings")
    print(path)


if __name__ == "__main__":
    main()
