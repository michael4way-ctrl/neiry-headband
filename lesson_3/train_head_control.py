import csv
import json
from itertools import groupby

import h5py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from head_model import CHANNELS, MODEL, ROOT, features, normalize, tilt_command
from panel_signal import SESSIONS


def windows(eeg, start, stop):
    for i in range(start, stop - 749, 750):
        rows = eeg[i : i + 750]
        if len(rows) == 750 and np.all(np.diff(rows["timestamp"]) == 4000):
            samples = np.column_stack((rows["ch1"], rows["ch2"]))
            x = features(samples, 250)
            if x is not None:
                yield x


def dataset():
    base = ROOT / "recordings"
    november = base / "822587-531d92ca"
    december = base / "821733-c1bc7c2c"
    rows = []

    def add(day, block, label, values):
        rows.extend((day, block, int(label == "closed"), x) for x in values)

    local = november / "session.h5"
    session = local if local.exists() else next(SESSIONS.glob("531d92ca-*/session.h5"))
    with h5py.File(session) as f, (november / "calibration_eeg.csv").open() as labels:
        assert (
            tuple(f.attrs["channelNames"]) == CHANNELS
            and str(f.attrs["deviceSerialNumber"]) == "822587"
        )
        eeg = f["EEG"][:]
        for (block, eyes), items in groupby(
            csv.DictReader(labels), lambda r: (r["block"], r["condition"])
        ):
            stamps = [round(float(r["eeg_time_s"]) * 1e6) for r in items]
            start = np.searchsorted(eeg["timestamp"], stamps[0])
            assert eyes in ("open", "closed") and np.array_equal(
                eeg["timestamp"][start : start + len(stamps)], stamps
            )
            add("26.11", int(block), eyes, windows(eeg, start, start + len(stamps)))

    with h5py.File(december / "session.h5") as f:
        assert (
            tuple(f.attrs["channelNames"]) == CHANNELS
            and str(f.attrs["deviceSerialNumber"]) == "821733"
        )
        eeg = f["EEG"][:]
        for block, line in enumerate(
            (december / "prompted_blocks.jsonl").read_text().splitlines(), 1
        ):
            cue, stamp, recorded = json.loads(line)
            start = np.searchsorted(eeg["timestamp"], stamp, side="right")
            values = list(windows(eeg, start, start + 3000))
            assert np.allclose([x[0] for x in values], recorded)
            add("03.12", block, cue.split("_")[-1], values)
    days, blocks, y, x = zip(*rows)
    return np.array(days), np.array(blocks), np.array(y), np.array(x)


def estimators():
    return {
        "alpha_lr": make_pipeline(
            StandardScaler(), LogisticRegression(C=1, class_weight="balanced")
        ),
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.25, class_weight="balanced")
        ),
        "forest": RandomForestClassifier(
            n_estimators=160,
            min_samples_leaf=3,
            max_features=1.0,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
    }


def train():
    days, blocks, y, x = dataset()
    print(
        "Окон по каждому блоку",
        sorted(
            (day, g, int(((days == day) & (blocks == g)).sum()))
            for day, g in set(zip(days.tolist(), blocks.tolist()))
        ),
    )
    results = {}
    for name in ("alpha", *estimators()):
        reports = []
        for day in sorted(set(days)):
            test = days == day
            if name == "alpha":
                scores = x[test, 0]
                threshold = np.mean(
                    [np.median(x[(y == cls) & ~test, 0]) for cls in (0, 1)]
                )
            else:
                values = x[:, :1] if name == "alpha_lr" else x
                model = estimators()[name].fit(values[~test], y[~test])
                scores = model.predict_proba(values[test])[:, 1]
                threshold = 0.5
            labels = y[test]
            pred = scores >= threshold
            tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
            reports.append(
                {
                    "date": day,
                    "auc": float(roc_auc_score(labels, scores)),
                    "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
                    "open_correct": int(tn),
                    "open_total": int(tn + fp),
                    "closed_correct": int(tp),
                    "closed_total": int(tp + fn),
                }
            )
        results[name] = reports
        print(name, json.dumps(reports, ensure_ascii=False))
    model = estimators()["alpha_lr"].fit(x[:, :1], y)
    scale, classifier = model.steps[0][1], model.steps[1][1]
    weight = float(classifier.coef_[0, 0] / scale.scale_[0])
    intercept = float(classifier.intercept_[0] - weight * scale.mean_[0])

    folder = ROOT / "recordings/821733-c1bc7c2c"
    offsets = []
    centers = []
    for path in (folder / "tilt_reference.json", folder / "tilt_reference_repeat.json"):
        obs = json.loads(path.read_text())
        poses = np.array(
            [normalize(np.array(obs[k])) for k in ("center", "left", "right")]
        )
        centers.append(poses[0])
        offsets.append(poses - poses[0])
    for i in (0, 1):
        print(
            "Наклоны, другой повтор",
            [
                tilt_command(v + centers[i], centers[i], offsets[1 - i])
                for v in offsets[i]
            ],
        )
    artifact = {
        "version": 1,
        "name": "alpha_lr",
        "weight": weight,
        "intercept": intercept,
        "offsets": np.mean(offsets, axis=0).tolist(),
        "channels": list(CHANNELS),
        "validation": results,
    }
    temp = MODEL.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
    temp.replace(MODEL)
    print("Сохранено", MODEL)


if __name__ == "__main__":
    train()
