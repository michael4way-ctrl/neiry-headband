import asyncio
import time
from collections import deque

import numpy as np


class HeadTilt:
    def __init__(self):
        self.samples = deque()
        self.reference = []

    def receive(self, _, packet):
        now = time.monotonic()
        while self.samples and now - self.samples[0][0] > 0.6:
            self.samples.popleft()
        for i in range(len(packet)):
            a = packet.get_accelerometer(i)
            vector = np.array([a.x, a.y, a.z])
            length = np.linalg.norm(vector)
            if np.isfinite(length) and length > 0:
                self.samples.append((now, vector / length))

    def position(self):
        now = time.monotonic()
        recent = [v for stamp, v in self.samples if now - stamp <= 0.6]
        if recent:
            average = np.mean(recent, axis=0)
            length = np.linalg.norm(average)
            if length > 0.95:
                return average / length
        return None

    async def calibrate(self, locator, device):
        from headband import streaming

        for label in ("ровно", "с наклоном к левому плечу", "с наклоном к правому плечу"):
            input(f"Держи голову {label}, нажми Enter и замри на 2 секунды. ")
            self.samples.clear()
            positions = []
            with streaming(device):
                end = time.monotonic() + 2
                while time.monotonic() < end:
                    locator.update()
                    pos = self.position()
                    if pos is not None:
                        positions.append(pos)
                    await asyncio.sleep(0.05)
            if len(positions) < 10:
                raise RuntimeError("Мало данных акселерометра. Проверь повязку и повтори запуск.")
            avg = np.mean(positions, axis=0)
            self.reference.append(avg / np.linalg.norm(avg))
        center, left, right = self.reference
        left_offset = left - center
        right_offset = right - center
        too_small = min(np.linalg.norm(left_offset), np.linalg.norm(right_offset)) < 0.17
        if too_small or np.dot(left_offset, right_offset) >= 0:
            raise RuntimeError("Наклоны плохо различаются. Повтори калибровку в обе стороны.")
        self.samples.clear()

    def command(self, power, threshold):
        pos = self.position()
        if power is None or not np.isfinite(power):
            return b"S"
        if power >= threshold:
            return b"B,100"
        if pos is None:
            return b"S"
        distances = np.linalg.norm(np.asarray(self.reference) - pos, axis=1)
        if min(distances) > 0.26:
            return b"S"
        return (b"F,100", b"L,35", b"R,35")[np.argmin(distances)]
