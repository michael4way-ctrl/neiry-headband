import argparse
import asyncio
import os
import sys
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from bleak import BleakClient, BleakScanner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_2"))
from eeg_control import analyze
from headband import connection, streaming
from CapsuleSDK.MEMS import MEMS
from steering import HeadTilt

RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"


def alpha_power(samples, rate):
    _, _, _, powers, good = analyze(np.asarray(samples), rate, (8, 13))
    good &= np.isfinite(powers)
    if good.any():
        return float(powers[good].mean())
    return None


class Monitor:
    def __init__(self, device):
        self.contact = ""
        self.updated = 0
        device.set_on_resistances(self.on_contact)

    def on_contact(self, _, packet):
        values = []
        for i in range(len(packet)):
            ohms = packet.get_value(i)
            value = f"{ohms / 1000:.0f} кОм" if np.isfinite(ohms) and ohms >= 0 else "—"
            values.append(f"{packet.get_channel_name(i)} {value}")
        self.contact = " · ".join(values)
        self.updated = time.monotonic()

    def show(self, power, threshold=None, status=""):
        signal = "нет пригодного окна" if power is None else f"α {power * 1e12:.1f} мкВ²"
        if power is not None and threshold:
            count = min(20, round(10 * power / threshold))
            meter = "█" * count + "·" * (20 - count)
            signal += f"  {meter[:10]}│{meter[10:]}  порог {threshold * 1e12:.1f}"
        contact = self.contact or "ждём значения"
        if self.contact:
            contact += f" ({time.monotonic() - self.updated:.0f} с назад)"
        print(f"{signal}  |  {status}  |  Датчики: {contact}", flush=True)


async def readings(locator, device, step):
    rate = device.get_eeg_sample_rate()
    samples = deque(maxlen=round(3 * rate))
    last_stamp = None
    count = 0

    def receive(_, packet):
        nonlocal last_stamp, count
        channels = packet.get_channels_count()
        for i in range(packet.get_samples_count()):
            stamp = packet.get_timestamp(i)
            if last_stamp is not None and not 0 < stamp - last_stamp <= 1.5 * 1000 / rate:
                samples.clear()
                count = 0
            samples.append([packet.get_raw_value(ch, i) for ch in range(channels)])
            last_stamp = stamp
            count += 1

    device.set_on_eeg(receive)
    next_read = time.monotonic() + step
    with streaming(device):
        while device.is_connected():
            locator.update()
            if time.monotonic() >= next_read:
                power = None
                if len(samples) == samples.maxlen and count >= round(0.7 * rate * step):
                    power = alpha_power(samples, rate)
                if count == 0:
                    samples.clear()
                count = 0
                next_read = time.monotonic() + step
                yield power
            await asyncio.sleep(0.02)
    raise RuntimeError("Потеряна связь с повязкой")


async def calibrate(locator, device, state, monitor):
    input(f"Нажми Enter и {state} глаза на 15 секунд. ")
    powers = []
    stream = readings(locator, device, 3)
    try:
        for index in range(5):
            power = await anext(stream)
            monitor.show(power, status=f"Калибровка {index + 1}/5")
            if index > 0 and power is not None:
                powers.append(power)
    finally:
        await stream.aclose()
    if len(powers) < 2:
        raise RuntimeError("Мало чистого сигнала. Поправь повязку и повтори запуск.")
    return float(np.median(powers))


async def find_car(name):
    result = await asyncio.wait_for(BleakScanner.discover(timeout=5, return_adv=True), 20)
    matches = [d for d, ad in result.values() if (ad.local_name or d.name) == name]
    if len(matches) != 1:
        raise RuntimeError(f"Машинок с именем {name}: {len(matches)}. Проверь питание и имя.")
    return matches[0]


async def main():
    parser = argparse.ArgumentParser(description="Управление машинкой по альфа-ритму")
    parser.add_argument("--serial", default=os.environ.get("HEADBAND_SERIAL"))
    parser.add_argument("--car", default="neuro_car_red")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--turn", choices=["left", "right"], help="проверить поворот на полсекунды")
    modes.add_argument("--check", action="store_true", help="проверить Bluetooth командой остановки")
    modes.add_argument("--monitor", action="store_true", help="смотреть ЭЭГ и сопротивление без машинки")
    modes.add_argument("--practice", action="store_true", help="показать команды без машинки")
    args = parser.parse_args()
    if args.check or args.turn:
        car = await find_car(args.car)
        async with BleakClient(car) as client:
            try:
                if args.turn:
                    command = b"L,35" if args.turn == "left" else b"R,35"
                    await client.write_gatt_char(RX, command, response=True)
                    await asyncio.sleep(0.5)
            finally:
                await client.write_gatt_char(RX, b"S", response=True)
            print("Отправлена команда остановки.")
        return

    if not args.serial:
        parser.error("Укажи серийный номер повязки через --serial.")
    car = None if args.monitor or args.practice else await find_car(args.car)
    args.band = True
    with connection(args, bipolar_channels=True) as (locator, device):
        monitor = Monitor(device)
        if args.monitor:
            stream = readings(locator, device, 0.5)
            try:
                async for power in stream:
                    monitor.show(power, status="Наблюдение · моторы отключены")
            finally:
                await stream.aclose()
            return
        tilt = HeadTilt()
        mems = MEMS(device, locator.get_lib())
        mems.set_on_update(tilt.receive)
        baseline = await calibrate(locator, device, "открой", monitor)
        active = await calibrate(locator, device, "закрой", monitor)
        if active <= baseline:
            raise RuntimeError("При закрытых глазах альфа не выросла. Проверь контакт и повтори.")
        threshold = (baseline + active) / 2
        print(f"Порог: {threshold:.2e} В². Закрытые глаза — стоп. Открой глаза для настройки руля.")
        await tilt.calibrate(locator, device)
        input("Нажми Enter для тренировки. " if args.practice else "Поставь машинку на старт и нажми Enter. Ctrl+C — выход. ")
        async with (nullcontext() if args.practice else BleakClient(car)) as client:
            stream = readings(locator, device, 0.5)
            try:
                async for power in stream:
                    command = tilt.command(power, threshold)
                    if client is not None:
                        await client.write_gatt_char(RX, command, response=True)
                    names = {b"F,35": "вперёд", b"L,35": "влево", b"R,35": "вправо", b"S": "стоп"}
                    mode = "Тренировка" if args.practice else "Отправлено"
                    monitor.show(power, threshold, f"{mode}: {names[command]}")
            finally:
                try:
                    if client is not None and client.is_connected:
                        await client.write_gatt_char(RX, b"S", response=True)
                finally:
                    await stream.aclose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except (RuntimeError, TimeoutError) as error:
        sys.exit(str(error) or "Истекло время ожидания Bluetooth. Проверь доступ к Bluetooth.")
