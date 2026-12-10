import argparse
import asyncio
import json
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
from train_eyes import alpha_fraction

RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
UART_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"

BLACK_COMMANDS = {
    b"F,100": b"AA516,1023",
    b"B,100": b"AA615,1023",
    b"L,35": b"AA813",
    b"R,35": b"AA714",
    b"S": b"AA507",
}


CAR_PROTOCOLS = {"neuro_car_black": "aa", "neuro_car_red": "percent"}


def command_payload(command, protocol):
    return BLACK_COMMANDS[command] if protocol == "aa" else command


async def send_command(client, command, protocol):
    await client.write_gatt_char(RX, command_payload(command, protocol))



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

    def show(self, power, threshold=None, status="", relative=False):
        signal = "нет пригодного окна" if power is None else f"α {power * 1e12:.1f} мкВ²"
        if relative and power is not None:
            signal = f"Доля α {power:.1%}"
        if power is not None and threshold:
            count = min(20, round(10 * power / threshold))
            meter = "█" * count + "·" * (20 - count)
            limit = f"{threshold:.1%}" if relative else f"{threshold * 1e12:.1f}"
            signal += f"  {meter[:10]}│{meter[10:]}  порог {limit}"
        contact = self.contact or "ждём значения"
        if self.contact:
            contact += f" ({time.monotonic() - self.updated:.0f} с назад)"
        print(f"{signal}  |  {status}  |  Датчики: {contact}", flush=True)


async def readings(locator, device, step, relative=False):
    rate = device.get_eeg_sample_rate()
    samples = deque(maxlen=round(3 * rate))
    last_stamp = None
    count = 0

    def receive(_, packet):
        nonlocal last_stamp, count
        channels = packet.get_channels_count()
        value = packet.get_processed_value if relative else packet.get_raw_value
        for i in range(packet.get_samples_count()):
            stamp = packet.get_timestamp(i)
            if last_stamp is not None and not 0 < stamp - last_stamp <= 1.5 * 1000 / rate:
                samples.clear()
                count = 0
            samples.append([value(ch, i) for ch in range(channels)])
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
                    feature = alpha_fraction if relative else alpha_power
                    power = feature(np.asarray(samples), rate)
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


class CarNotFound(RuntimeError):
    pass


async def find_car(name):
    matches = {}
    uart_names = {}

    def on_detected(device, advertisement):
        advertised_name = advertisement.local_name or device.name
        if advertised_name == name:
            matches[device.address] = device
        if UART_SERVICE in (uuid.lower() for uuid in advertisement.service_uuids):
            uart_names[device.address] = advertised_name or "без имени"

    async with BleakScanner(on_detected):
        await asyncio.sleep(20)

    if len(matches) == 1:
        return next(iter(matches.values()))
    if matches:
        raise RuntimeError(f"Несколько машинок с именем {name}")
    if uart_names:
        raise CarNotFound(f"В эфире: {', '.join(sorted(set(uart_names.values())))}")
    raise CarNotFound("За 20 с машинка не появилась в эфире BLE")


async def main():
    parser = argparse.ArgumentParser(description="Управление машинкой по альфа-ритму")
    parser.add_argument("--serial", default=os.environ.get("HEADBAND_SERIAL"))
    parser.add_argument("--car", default="neuro_car_black")
    parser.add_argument("--protocol", choices=["aa", "percent"], help="формат команд прошивки")
    parser.add_argument("--model", type=Path, help="файл порога для обработанной ЭЭГ")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--turn", choices=["left", "right"], help="проверить поворот на полсекунды")
    modes.add_argument("--check", action="store_true", help="проверить Bluetooth командой остановки")
    modes.add_argument("--monitor", action="store_true", help="смотреть ЭЭГ и сопротивление без машинки")
    modes.add_argument("--practice", action="store_true", help="показать команды без машинки")
    parser.add_argument("--auto-model", type=Path, help="использовать сохранённый порог для совпадающего серийного номера")
    args = parser.parse_args()
    protocol = args.protocol or CAR_PROTOCOLS.get(args.car, "percent")
    if args.auto_model and args.model is None and args.auto_model.is_file():
        saved = json.loads(args.auto_model.read_text())
        if saved.get("serial") == args.serial:
            args.model = args.auto_model
        else:
            print("Для этой повязки измерим порог заново.")
    if args.check or args.turn:
        car = await find_car(args.car)
        async with BleakClient(car) as client:
            try:
                if args.turn:
                    command = b"L,35" if args.turn == "left" else b"R,35"
                    await send_command(client, command, protocol)
                    await asyncio.sleep(0.5)
            finally:
                await send_command(client, b"S", protocol)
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
        if args.model:
            model = json.loads(args.model.read_text())
            channels = device.get_channel_names()
            names = [channels.get_name_by_index(i) for i in range(len(channels))]
            if (model["feature"] != "processed_alpha_8_13_over_4_30" or
                    model["serial"] != args.serial or model["channels"] != names or
                    model["rate"] != device.get_eeg_sample_rate()):
                raise RuntimeError("Модель рассчитана для другой записи или конфигурации повязки.")
            threshold = float(model["threshold"])
            if not 0 < threshold < 1:
                raise ValueError("Некорректный порог доли альфа.")
            print(f"Порог из записи: {threshold:.1%}. Выше порога — задний ход.")
        else:
            baseline = await calibrate(locator, device, "открой", monitor)
            active = await calibrate(locator, device, "закрой", monitor)
            if active <= baseline:
                raise RuntimeError("При закрытых глазах альфа не выросла. Проверь контакт и повтори.")
            threshold = (baseline + active) / 2
            print(f"Порог: {threshold:.2e} В². Закрытые глаза — задний ход.")
        print("Открой глаза для настройки руля.")
        await tilt.calibrate(locator, device)
        input("Нажми Enter для тренировки. " if args.practice else "Поставь машинку на старт и нажми Enter. Ctrl+C — выход. ")
        async with (nullcontext() if args.practice else BleakClient(car)) as client:
            stream = readings(locator, device, 0.5, relative=bool(args.model))
            try:
                async for power in stream:
                    command = tilt.command(power, threshold)
                    if client is not None:
                        await send_command(client, command, protocol)
                    names = {b"F,100": "вперёд", b"B,100": "назад", b"L,35": "влево", b"R,35": "вправо", b"S": "стоп"}
                    mode = "Тренировка" if args.practice else "Отправлено"
                    monitor.show(power, threshold, f"{mode}: {names[command]}", relative=bool(args.model))
            finally:
                try:
                    if client is not None and client.is_connected:
                        await send_command(client, b"S", protocol)
                finally:
                    await stream.aclose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except (RuntimeError, TimeoutError) as error:
        sys.exit(str(error) or "Истекло время ожидания Bluetooth. Проверь доступ к Bluetooth.")
