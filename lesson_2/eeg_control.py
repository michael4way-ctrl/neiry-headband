import sys
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, detrend, sosfiltfilt, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_1"))
from headband import connection, parser, streaming
from spectrum import band_power


def analyze(samples, rate, band):
    sos = butter(4, [1, 40], btype="bandpass", fs=rate, output="sos")
    filtered = sosfiltfilt(sos, detrend(samples, axis=0), axis=0)
    margin = round(rate / 2)
    middle = filtered[margin:-margin]
    amplitude = np.ptp(middle, axis=0)
    good = (amplitude >= 0.5e-6) & (amplitude <= 150e-6)
    freq, psd = welch(middle, fs=rate, nperseg=round(rate), axis=0)
    power = band_power(freq, psd.T, *band)
    return middle, freq, psd, power, good


def main():
    options = parser("ЭЭГ, сопротивление электродов и управление по мощности ритма")
    options.add_argument("--rhythm", choices=["alpha", "beta"], default="beta")
    options.add_argument("--threshold", type=float, default=6e-12)
    options.add_argument("--bipolar", action="store_true", help="биполярные каналы, как в записи теста")
    args = options.parse_args()
    band = (8, 13) if args.rhythm == "alpha" else (13, 30)
    with connection(args, bipolar_channels=args.bipolar) as (locator, device):
        channels = device.get_channel_names()
        names = [channels.get_name_by_index(i) for i in range(len(channels))]
        rate = device.get_eeg_sample_rate()
        buffer = deque(maxlen=round(3 * rate))
        new_samples = 0
        progress = 0

        fig, (eeg_ax, psd_ax, bar_ax) = plt.subplots(3, figsize=(8, 7))
        fig.subplots_adjust(hspace=0.65, top=0.87)
        contact = fig.suptitle("Сопротивление электродов: ждём данные SDK", fontsize=11)
        lines = [eeg_ax.plot([], [], label=name)[0] for name in names]
        spectra = [psd_ax.plot([], [])[0] for name in names]
        eeg_ax.legend(loc="upper right")
        eeg_ax.set(xlabel="Время, с", ylabel="ЭЭГ, мкВ")
        psd_ax.set(xlabel="Частота, Гц", ylabel="PSD, В²/Гц", xlim=(1, 40), yscale="log")
        psd_ax.axvspan(*band, color="gold", alpha=0.25)
        bar = bar_ax.barh([0], [0])[0]
        bar_ax.set(xlim=(0, 100), yticks=[], xlabel="Прогресс, %")

        def on_contact(_, packet):
            values = []
            for i in range(len(packet)):
                ohms = packet.get_value(i)
                value = f"{ohms / 1000:.0f} кОм" if np.isfinite(ohms) and ohms >= 0 else "нет контакта"
                values.append(f"{packet.get_channel_name(i)}: {value}")
            contact.set_text("Сопротивление электродов: " + "   ".join(values))

        def on_eeg(_, packet):
            nonlocal new_samples
            for i in range(packet.get_samples_count()):
                buffer.append([packet.get_raw_value(ch, i) for ch in range(len(names))])
            new_samples += packet.get_samples_count()

        def update(_):
            nonlocal new_samples, progress
            locator.update()
            if len(buffer) < buffer.maxlen or new_samples < rate / 2:
                return
            new_samples = 0
            signal, freq, psd, powers, good = analyze(np.asarray(buffer), rate, band)
            for i, (line, spectrum) in enumerate(zip(lines, spectra)):
                line.set_data(np.arange(len(signal)) / rate, signal[:, i] * 1e6)
                spectrum.set_data(freq, np.maximum(psd[:, i], 1e-22))
            eeg_ax.relim()
            eeg_ax.autoscale_view()
            psd_ax.relim()
            psd_ax.autoscale_view(scalex=False)
            if not good.any():
                bar_ax.set_title("Артефакт: прогресс на паузе")
                return
            power = powers[good].mean()
            progress = int(np.clip(progress + (2 if power >= args.threshold else -1), 0, 100))
            bar.set_width(progress)
            bar_ax.set_title(f"{band[0]}–{band[1]} Гц: {power:.2e} В² · порог {args.threshold:.2e} В²")

        device.set_on_resistances(on_contact)
        device.set_on_eeg(on_eeg)
        with streaming(device):
            animation = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
            plt.show()


if __name__ == "__main__":
    main()
