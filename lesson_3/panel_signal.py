import json
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from alpha_car import MEMS, HeadTilt, alpha_fraction, connection, streaming

SESSIONS = (
    Path.home() / "Library/Containers/com.brainbit.CapsuleChimera/Capsule Data/Sessions"
)


def active_session(serial):
    for meta in sorted(
        SESSIONS.glob("*/session.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            info = json.loads(meta.read_text())
            file = meta.with_name("session.h5")
            if (
                str(info["deviceInfo"]["serial"]) == serial
                and not info["sessionInfo"]["endUTCUnixTimestamp"]
                and file.exists()
                and time.time() - file.stat().st_mtime < 10
            ):
                return file
        except (ValueError, KeyError, OSError):
            continue


def frame(samples, times, names, rate, source, pose=None):
    if len(times) != round(rate * 3) or not np.isfinite(samples).all():
        return None
    if not np.allclose(np.diff(times), 1 / rate, rtol=0.25, atol=1e-6):
        return None
    return {
        "samples": samples * 1e6,
        "names": names,
        "rate": rate,
        "source": source,
        "alpha": alpha_fraction(samples, rate),
        "pose": pose,
        "end": float(times[-1]),
    }


def from_capsule(file, serial, publish, stop):
    previous = None
    last_change = time.monotonic()
    while not stop.is_set():
        with h5py.File(file, "r", locking=False) as f:
            if str(f.attrs["deviceSerialNumber"]) != serial:
                raise RuntimeError("В записи другой серийный номер")
            names = list(f.attrs["channelNames"])
            rows = f["EEG"][-750:]
        if len(rows):
            stamp = rows["timestamp"][-1]
            if previous is not None and stamp != previous:
                values = np.column_stack(
                    [rows[f"ch{i + 1}"] for i in range(len(names))]
                )
                publish(frame(values, rows["timestamp"] / 1e6, names, 250, "Capsule"))
                last_change = time.monotonic()
            previous = stamp
        if time.monotonic() - last_change > 5:
            raise RuntimeError("Запись Capsule перестала обновляться")
        stop.wait(0.25)


def from_sdk(serial, publish, stop):
    with connection(
        SimpleNamespace(serial=serial, band=True), bipolar_channels=True
    ) as (locator, device):
        if stop.is_set():
            return
        rate = device.get_eeg_sample_rate()
        channels = device.get_channel_names()
        names = [channels.get_name_by_index(i) for i in range(len(channels))]
        samples = deque(maxlen=round(3 * rate))
        times = deque(maxlen=samples.maxlen)
        tilt = HeadTilt()
        mems = MEMS(device, locator.get_lib())
        mems.set_on_update(tilt.receive)

        def eeg(_, packet):
            for i in range(packet.get_samples_count()):
                times.append(packet.get_timestamp(i) / 1000)
                samples.append(
                    [packet.get_processed_value(ch, i) for ch in range(len(names))]
                )

        device.set_on_eeg(eeg)
        with streaming(device):
            previous = None
            refresh = 0
            last_change = time.monotonic()
            while not stop.is_set() and device.is_connected():
                locator.update()
                now = time.monotonic()
                if now >= refresh and times and previous != times[-1]:
                    pose = tilt.position()
                    publish(
                        frame(
                            np.asarray(samples),
                            np.asarray(times),
                            names,
                            rate,
                            "SDK",
                            pose,
                        )
                    )
                    previous, refresh, last_change = times[-1], now + 0.25, now
                if now - last_change > 6:
                    raise RuntimeError("Повязка перестала присылать ЭЭГ")
                stop.wait(0.015)
            if not stop.is_set():
                raise RuntimeError("Связь с повязкой потеряна")


def read_band(serial, publish, stop):
    file = active_session(serial)
    if file:
        from_capsule(file, serial, publish, stop)
    else:
        from_sdk(serial, publish, stop)
