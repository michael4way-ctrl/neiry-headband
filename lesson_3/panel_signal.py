import json
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from alpha_car import alpha_fraction, connection, streaming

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


def frame(samples, times, names, rate, source):
    started = time.monotonic()
    if len(times) != round(rate * 3):
        return None
    if not np.allclose(np.diff(times), 1 / rate, rtol=0.25, atol=1e-6):
        return None
    finite = np.isfinite(samples).all()
    return {
        "samples": samples * 1e6 if finite else None,
        "names": names,
        "rate": rate,
        "source": source,
        "alpha": alpha_fraction(samples, rate) if finite else None,
        "end": float(times[-1]),
        "analysis_ms": round((time.monotonic() - started) * 1000, 2),
    }


def from_capsule(file, serial, publish, stop):
    previous = None
    last_change = time.monotonic()
    while not stop.is_set():
        try:
            with h5py.File(file, "r", locking=False) as f:
                if str(f.attrs["deviceSerialNumber"]) != serial:
                    raise RuntimeError("В записи другой серийный номер")
                names = list(f.attrs["channelNames"])
                rows = f["EEG"][-750:]
        except OSError:
            # Chimera can extend the dataset while the last chunk is being read.
            if time.monotonic() - last_change > 5:
                raise
            stop.wait(0.1)
            continue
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
        stop.wait(0.1)


def from_sdk(serial, publish, stop, contact):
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
        hop = max(1, round(0.1 * rate))
        new_samples = 0

        def eeg(_, packet):
            nonlocal new_samples
            count = packet.get_samples_count()
            for i in range(count):
                times.append(packet.get_timestamp(i) / 1000)
                samples.append(
                    [packet.get_processed_value(ch, i) for ch in range(len(names))]
                )
            new_samples += count

        def resistances(_, packet):
            values = {packet.get_channel_name(i): packet.get_value(i) / 1000
                      for i in range(len(packet))}
            contact(values, "SDK")

        device.set_on_resistances(resistances)
        device.set_on_eeg(eeg)
        with streaming(device):
            previous = None
            last_change = time.monotonic()
            while not stop.is_set() and device.is_connected():
                locator.update()
                now = time.monotonic()
                if new_samples >= hop and times and previous != times[-1]:
                    new_samples %= hop
                    publish(
                        frame(
                            np.asarray(samples),
                            np.asarray(times),
                            names,
                            rate,
                            "SDK",
                        )
                    )
                    previous, last_change = times[-1], now
                if now - last_change > 6:
                    raise RuntimeError("Повязка перестала присылать ЭЭГ")
                stop.wait(0.015)
            if not stop.is_set():
                raise RuntimeError("Связь с повязкой потеряна")


@contextmanager
def capsule_contacts(serial, contact):
    swift = shutil.which("swift") if sys.platform == "darwin" else None
    process = None
    if swift:
        try:
            process = subprocess.Popen(
                [swift, str(Path(__file__).with_name("capsule_contacts.swift")), serial],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError:
            pass
    if process is None:
        yield
        return

    def listen():
        for line in process.stdout:
            try:
                values = {k: float(v) for k, v in json.loads(line).items()}
            except (ValueError, TypeError, AttributeError):
                continue
            contact(values, "окно Capsule")

    thread = threading.Thread(target=listen, daemon=True)
    thread.start()
    try:
        yield
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        thread.join()
        process.stdout.close()


def read_band(serial, publish, stop, contact, *, chimera=False):
    if not chimera:
        return from_sdk(serial, publish, stop, contact)

    file = active_session(serial)
    if file is None:
        raise RuntimeError(f"В Capsule Chimera нет активной записи повязки № {serial}")
    with capsule_contacts(serial, contact):
        from_capsule(file, serial, publish, stop)
