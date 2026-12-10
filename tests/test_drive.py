import asyncio
from contextlib import nullcontext
import threading
import tempfile
import sys
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_3"))

import h5py
import numpy as np

from head_model import CHANNELS
from panel import Panel, RX
from panel_signal import frame as signal_frame, from_capsule, from_sdk, read_band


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

    async def test_car_picker_selects_device_and_command_format(self):
        self.panel.car.client = None
        self.assertEqual(self.panel.car_picker.get(), "neuro_car_black")
        for name, commands in [
            ("neuro_car_red", [b"S", b"F,100", b"B,100", b"S"]),
            ("neuro_car_black", [b"AA507", b"AA516,1023", b"AA615,1023", b"AA507"]),
        ]:
            with self.subTest(name=name):
                client = Mock(is_connected=True, connect=AsyncMock(), disconnect=AsyncMock(),
                              write_gatt_char=AsyncMock())
                self.panel.car_picker.set(name)
                with patch("panel.find_car", new_callable=AsyncMock) as scan, \
                     patch("panel.BleakClient", return_value=client):
                    await self.panel.toggle_car()
                    scan.assert_awaited_once_with(name)
                    self.assertTrue(self.panel.car_picker.instate(["disabled"]))
                    for direction in ("F", "B"):
                        await self.panel.car.write(client, direction)
                    await self.panel.toggle_car()
                self.assertTrue(self.panel.car_picker.instate(["readonly", "!disabled"]))
                self.assertEqual([call.args for call in client.write_gatt_char.await_args_list],
                                 [(RX, cmd) for cmd in commands])

    async def test_forward_reverse_and_signal_loss(self):
        self.record(0, 0.1)
        self.assertIsNone(self.panel.threshold)
        self.record(20, 0.8)
        self.assertIsNotNone(self.panel.threshold)
        self.client.write_gatt_char.assert_not_called()
        self.panel.arm()
        self.assertTrue(self.panel.armed)
        for end, alpha, payload in [(40, 0.1, b"AA516,1023"), (45, 0.8, b"AA615,1023"), (50, None, b"AA615,1023")]:
            self.frame(end, alpha)
            self.panel.stable_since -= 1
            self.panel.last_write -= 1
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

    async def test_noise_cancels_pending_reversal_and_keeps_driving(self):
        self.record(0, 0.1)
        self.record(20, 0.8)
        self.panel.arm()
        self.frame(40, None)
        self.panel.control()
        self.client.write_gatt_char.assert_not_called()
        for direction, alpha, opposite in [("F", 0.1, 0.8), ("B", 0.8, 0.1)]:
            self.frame(41, alpha)
            self.panel.stable_since -= 1
            self.panel.control()
            await self.panel.model_task
            self.frame(42, opposite)
            self.panel.control()
            self.frame(43, None)
            self.panel.last_write -= 1
            self.panel.control()
            await self.panel.model_task
            self.assertEqual(self.panel.last_command, direction)
            self.assertTrue(self.panel.armed)
        self.assertEqual([call.args[1] for call in self.client.write_gatt_char.await_args_list],
                         [b"AA516,1023"] * 2 + [b"AA615,1023"] * 2)

    async def test_manual_direction_repeats_until_changed(self):
        self.panel.drive("F")
        await self.panel.model_task
        self.panel.last_write -= 2
        self.panel.control()
        await self.panel.model_task
        self.panel.drive("B")
        await self.panel.model_task
        self.assertEqual([call.args[1] for call in self.client.write_gatt_char.await_args_list],
                         [b"AA516,1023", b"AA516,1023", b"AA615,1023"])



class SdkStreamTest(unittest.TestCase):
    def test_default_reads_sdk_even_when_chimera_is_recording(self):
        args = ("822421", Mock(), threading.Event(), Mock())
        with patch("panel_signal.active_session", return_value=Path("session.h5")) as session, \
             patch("panel_signal.from_sdk") as sdk:
            read_band(*args)
            session.assert_not_called()
            sdk.assert_called_once_with(*args)

    def test_requested_chimera_mode_requires_an_active_recording(self):
        with patch("panel_signal.active_session", return_value=None), \
             self.assertRaisesRegex(RuntimeError, "822421"):
            read_band("822421", Mock(), threading.Event(), Mock(), chimera=True)

    def test_invalid_amplitude_is_noise_but_missing_samples_are_a_gap(self):
        times = np.arange(750) / 250
        samples = np.zeros((750, 2))
        samples[-1, 1] = np.nan
        self.assertIsNone(signal_frame(samples, times, CHANNELS, 250, "SDK")["alpha"])
        times[-1] += 1
        self.assertIsNone(signal_frame(samples, times, CHANNELS, 250, "SDK"))

    def test_publishes_each_new_tenth_second_with_a_full_three_second_window(self):
        device, locator, packet = Mock(), Mock(), Mock()
        stop = threading.Event()
        device.get_eeg_sample_rate.return_value = 250
        device.get_channel_names.return_value = []
        packet.get_samples_count.return_value = 25
        ends = []
        counter = 0

        def update():
            nonlocal counter
            packet.get_timestamp.side_effect = lambda i: (counter + i) * 4
            device.set_on_eeg.call_args.args[0](device, packet)
            counter += 25
            if counter == 800:
                stop.set()

        def capture(samples, times, names, rate, source):
            if len(times) == 750:
                ends.append(times[-1])

        locator.update.side_effect = update
        with patch("panel_signal.connection", return_value=nullcontext((locator, device))), \
             patch("panel_signal.streaming", return_value=nullcontext()), \
             patch("panel_signal.frame", side_effect=capture), patch.object(stop, "wait"):
            from_sdk("822421", lambda data: None, stop, lambda values, source: None)
        self.assertEqual(ends, [2.996, 3.096, 3.196])

class CapsuleStreamTest(unittest.TestCase):
    def test_reads_fresh_window_after_concurrent_write_error(self):
        stop = threading.Event()
        frames = []
        rows = np.zeros(751, dtype=[("timestamp", "i8"), ("ch1", "f8"), ("ch2", "f8")])
        rows["timestamp"] = np.arange(751) * 4000

        def publish(data):
            frames.append(data)
            stop.set()

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "session.h5"
            with h5py.File(file, "w") as f:
                f.attrs["deviceSerialNumber"] = "822421"
                f.attrs["channelNames"] = ["O1-T3", "O2-T4"]
                f.create_dataset("EEG", data=rows[:750], maxshape=(None,))

            opened = h5py.File
            attempts = 0

            def read(*args, **kwargs):
                nonlocal attempts
                attempts += 1
                if attempts == 2:
                    with opened(file, "r+") as writer:
                        writer["EEG"].resize((751,))
                        writer["EEG"][-1] = rows[-1]
                    raise OSError("incomplete HDF5 chunk")
                return opened(*args, **kwargs)

            with patch("panel_signal.h5py.File", side_effect=read):
                from_capsule(file, "822421", publish, stop)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["end"], 3.0)
