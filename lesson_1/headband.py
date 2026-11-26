import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

COURSE = Path(__file__).resolve().parents[1] / "course"
sys.path.insert(0, str(COURSE))

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType


def parser(description):
    options = argparse.ArgumentParser(description=description)
    options.add_argument("--band", action="store_true", help="подключить физический HeadBand")
    options.add_argument("--serial", help="серийный номер устройства")
    return options


def wait_for(locator, ready, seconds, message):
    deadline = time.monotonic() + seconds
    while not ready():
        locator.update()
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        time.sleep(0.02)


@contextmanager
def connection(args, bipolar_channels=False):
    library = {"darwin": "libCapsuleClient.dylib", "win32": "CapsuleClient.dll"}[sys.platform]
    sdk = Capsule(str(COURSE / "CapsuleSDK" / library))
    sdk.set_log_level(Capsule_Log_Level.Error)
    locator = DeviceLocator(sdk.get_lib())
    serials = []

    def on_devices(_, devices, reason):
        for i in range(len(devices)):
            serial = devices[i].get_serial()
            if args.serial is None or serial == args.serial:
                serials.append(serial)

    locator.set_on_devices_list(on_devices)
    locator.request_devices(DeviceType.Band if args.band else DeviceType.Noise, 15)
    wait_for(locator, lambda: bool(serials), 20, "Устройство не найдено")
    device = Device(locator, serials[0], sdk.get_lib())
    try:
        device.connect(bipolarChannels=bipolar_channels)
        wait_for(locator, device.is_connected, 40, "Нет подключения")
        yield locator, device
    finally:
        try:
            if device.is_connected():
                device.disconnect()
        finally:
            device.release()


@contextmanager
def streaming(device):
    device.start()
    try:
        yield
    finally:
        device.stop()


def listen(locator):
    try:
        while True:
            locator.update()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
