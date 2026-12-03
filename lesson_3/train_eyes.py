import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_2"))
from eeg_control import analyze, band_power


def alpha_fraction(samples, rate):
    _, freq, psd, alpha, good = analyze(samples, rate, (8, 13))
    total = band_power(freq, psd.T, 4, 30)
    good &= np.isfinite(alpha) & np.isfinite(total) & (total > 0)
    if good.any():
        return float(np.mean(alpha[good] / total[good]))
    return None


def train(session, labels, output):
    with h5py.File(session) as file:
        eeg = file["EEG"][:]
        serial = str(file.attrs["deviceSerialNumber"])
        channels = list(file.attrs["channelNames"])
    with labels.open(encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames[3:] != channels:
            raise ValueError("Каналы в разметке и сессии различаются.")
        blocks = {}
        for row in reader:
            number = int(row["block"])
            label = row["condition"]
            if label not in ("open", "closed"):
                raise ValueError("Неизвестная метка положения глаз.")
            block_label, times = blocks.setdefault(number, (label, []))
            if label != block_label:
                raise ValueError("В блоке несколько меток.")
            times.append(round(float(row["eeg_time_s"]) * 1e6))
    rates = np.diff(eeg["timestamp"])
    rate = round(1e6 / np.median(rates))
    width = 3 * rate
    ids = sorted(blocks)
    if len(ids) < 4:
        raise ValueError("Нужны отдельные пары блоков для обучения и проверки.")
    scores = {}
    for number in ids:
        label, times = blocks[number]
        start = np.searchsorted(eeg["timestamp"], times[0])
        rows = eeg[start:start + len(times)]
        if not np.array_equal(rows["timestamp"], times):
            raise ValueError("Времена сессии и разметки различаются.")
        samples = np.column_stack([rows[f"ch{i+1}"] for i in range(len(channels))])
        scores[number] = []
        for i in range(0, len(rows) - width + 1, width):
            deltas = np.diff(rows["timestamp"][i:i + width])
            if np.any((deltas <= 0) | (deltas > 1.5e6 / rate)):
                continue
            value = alpha_fraction(samples[i:i + width], rate)
            if value is not None:
                scores[number].append(value)
        print(f"Блок {number} ({label}): {len(scores[number])}/{len(rows)//width} окон")

    medians = {}
    for label in ("open", "closed"):
        train_blocks = [np.median(scores[n]) for n in ids[:-2] if blocks[n][0] == label and scores[n]]
        if not train_blocks:
            raise ValueError(f"Нет пригодных обучающих блоков {label}.")
        medians[label] = np.median(train_blocks)
    if medians["closed"] <= medians["open"]:
        raise ValueError("В обучающих блоках доля альфа не выросла при закрытии глаз.")
    threshold = float(np.mean(list(medians.values())))
    if {blocks[n][0] for n in ids[-2:]} != {"open", "closed"}:
        raise ValueError("Для проверки нужны оба состояния.")
    for n in ids[-2:]:
        correct = sum((x >= threshold) == (blocks[n][0] == "closed") for x in scores[n])
        print(f"Проверка блока {n}: {correct}/{len(scores[n])}")
    model = dict(feature="processed_alpha_8_13_over_4_30", threshold=threshold, serial=serial,
                 channels=channels, rate=rate)
    output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n")
    print(f"Порог: {threshold:.4f}. Файл: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Порог для открытых и закрытых глаз")
    for name in ("session", "labels", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train(args.session, args.labels, args.output)
