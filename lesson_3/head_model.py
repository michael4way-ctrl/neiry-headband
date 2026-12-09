from pathlib import Path

import numpy as np
from scipy.special import expit

from train_eyes import analyze, band_power

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "recordings" / "head_control.json"
CHANNELS = ("O1-T3", "O2-T4")


def features(samples, rate):
    if (
        samples.shape != (round(3 * rate), len(CHANNELS))
        or not np.isfinite(samples).all()
    ):
        return None
    _, freq, psd, alpha, good = analyze(samples, rate, (8, 13))
    total = band_power(freq, psd.T, 4, 30)
    good &= np.isfinite(total) & (total > 0)
    if not good.any():
        return None
    values = [np.mean(alpha[good] / total[good])]
    for lo, hi in ((4, 8), (8, 10), (10, 13), (13, 20), (20, 30)):
        power = band_power(freq, psd.T[good], lo, hi)
        values.append(np.mean(np.log(np.maximum(power / total[good], 1e-8))))
    return np.array(values)


def normalize(vector):
    return vector / np.linalg.norm(vector)


def tilt_command(pose, neutral, offsets, previous=None):
    if pose is None or neutral is None:
        return "S"
    pose = np.asarray(pose)
    if not np.isfinite(pose).all() or np.linalg.norm(pose) < 1e-6:
        return "S"
    _, left, right = np.asarray(offsets)
    lateral = normalize(left - right)
    side = np.dot(normalize(pose) - neutral, lateral)
    # A smaller release angle prevents chatter while returning to centre.
    if side >= (0.18 if previous == "L" else 0.30):
        return "L"
    if side <= -(0.18 if previous == "R" else 0.30):
        return "R"
    return "F"


def closed_score(alpha, model):
    if alpha is None or not np.isfinite(alpha):
        return None
    return float(expit(model["intercept"] + model["weight"] * alpha))
