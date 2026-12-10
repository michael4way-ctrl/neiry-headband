import asyncio
import sys
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_3"))

from head_model import CHANNELS
from panel import Panel, RX


class DriveTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.panel = Panel(self.root, "test", lambda *args, **kwargs: None)
        self.client = Mock(is_connected=True, write_gatt_char=AsyncMock())
        self.panel.car.client = self.client

    def frame(self, end, alpha, source="SDK"):
        data = {"names": CHANNELS, "end": end, "alpha": alpha, "source": source}
        self.panel.data = data
        self.panel.updated = time.monotonic()
        self.panel.model(data)

    def record(self, start, alpha, source="SDK"):
        self.frame(start, alpha, source)
        self.panel.begin_step()
        for elapsed in (4, 7, 10, 12):
            self.frame(start + elapsed, alpha, source)

    async def test_forward_reverse_and_signal_loss(self):
        self.record(0, 0.1)
        self.assertIsNone(self.panel.threshold)
        self.record(20, 0.8)
        self.assertIsNotNone(self.panel.threshold)
        self.client.write_gatt_char.assert_not_called()
        self.panel.arm()
        self.assertTrue(self.panel.armed)
        for end, alpha, payload in [(40, 0.1, b"AA516"), (45, 0.8, b"AA615"), (50, None, b"AA507")]:
            self.frame(end, alpha)
            self.panel.stable_since -= 1
            self.panel.control()
            await self.panel.model_task
            self.client.write_gatt_char.assert_awaited_with(RX, payload)
        self.frame(55, 0.1)
        self.panel.updated -= 5
        self.panel.control()
        self.assertFalse(self.panel.armed)
        # Let the stop write queued by the UI finish before checking it.
        async with asyncio.timeout(1):
            while self.client.write_gatt_char.await_count < 4:
                await asyncio.sleep(0)
        self.client.write_gatt_char.assert_awaited_with(RX, b"AA507")

    async def test_rejects_indistinguishable_calibration(self):
        self.record(0, 0.1, "Capsule")
        self.record(20, 0.1, "Capsule")
        self.panel.arm()
        self.assertIsNone(self.panel.threshold)
        self.assertFalse(self.panel.armed)
        self.client.write_gatt_char.assert_not_called()
