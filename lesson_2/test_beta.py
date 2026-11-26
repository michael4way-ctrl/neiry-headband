import argparse
import csv
from pathlib import Path

import numpy as np

from eeg_control import analyze


def main():
    parser = argparse.ArgumentParser(description="Проверка бета-ритма на размеченных блоках")
    parser.add_argument("folder", type=Path, help="папка с eeg.csv и метки.csv")
    args = parser.parse_args()
    with (args.folder / "метки.csv").open(encoding="utf-8") as file:
        marks = list(csv.DictReader(file))
    labels = {int(r["block"]): r["self_report"].strip().lower() for r in marks}
    classes = ("счёт", "покой" if any(r["prompt"] == "покой" for r in marks) else "маршрут")
    with (args.folder / "eeg.csv").open(encoding="utf-8") as file:
        reader = csv.DictReader(file)
        channels = reader.fieldnames[3:]
        blocks = {}
        for row in reader:
            number = int(row["block"])
            blocks.setdefault(number, []).append([float(row["eeg_time_s"]), *(float(row[c]) for c in channels)])

    scores = {}
    for number in sorted(labels):
        rows = blocks.get(number, [])
        if len(rows) < 3:
            print(f"Блок {number}: нет данных")
            continue
        data = np.array(rows)
        rate = round(1 / np.median(np.diff(data[:, 0])))
        width = 3 * rate
        powers = []
        for i in range(0, len(rows) - width + 1, width):
            window = data[i:i+width]
            if np.max(np.diff(window[:, 0])) > 1.5 / rate:
                continue
            _, _, _, power, good = analyze(window[:, 1:], rate, (13, 30))
            if good.any():
                powers.append(power[good].mean())
        if number <= 8 and powers and labels[number] in classes:
            scores[number] = np.median(powers)
        print(f"Блок {number}: метка «{labels[number]}», принято окон {len(powers)}/{len(rows)//width}")

    medians = {}
    for label in classes:
        train = [p for n, p in scores.items() if n <= 4 and labels[n] == label]
        if not train:
            print("Недостаточно размеченных чистых блоков для подбора порога.")
            return
        medians[label] = np.median(train)
    threshold = np.mean(list(medians.values()))
    high, low = sorted(medians, key=medians.get, reverse=True)
    print(f"Порог по первым четырём блокам: {threshold:.3e} В². Выше порога: {high}.")
    correct = total = 0
    for n, p in scores.items():
        if n > 4:
            predicted = high if p >= threshold else low
            print(f"Блок {n}: прогноз «{predicted}», метка «{labels[n]}»")
            total += 1
            correct += predicted == labels[n]
    print(f"Верно на проверке: {correct} из {total}. Доступно блоков: {total} из 4.")


if __name__ == "__main__":
    main()
