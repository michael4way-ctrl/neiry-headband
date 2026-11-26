from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from headband import connection, parser, streaming
from spectrum import band_power, read_psd


def main():
    options = parser("Управление прогресс-баром по альфа-ритму")
    options.add_argument("--threshold", type=float, default=6e-12, help="порог альфа-мощности в В²")
    args = options.parse_args()
    with connection(args) as (locator, device):
        channels = device.get_channel_names()
        names = [channels.get_name_by_index(i) for i in range(len(channels))]
        rate = device.get_eeg_sample_rate()
        traces = [deque(maxlen=round(5 * rate)) for _ in names]
        history = deque(maxlen=120)
        progress = 0

        fig, (eeg_ax, psd_ax, alpha_ax, bar_ax) = plt.subplots(4, figsize=(8, 8), layout="constrained")
        eeg_lines = [eeg_ax.plot([], [], label=name)[0] for name in names]
        psd_lines = [psd_ax.plot([], [])[0] for _ in names]
        eeg_ax.set(xlabel="Время до последнего отсчёта, с", ylabel="ЭЭГ, мкВ")
        eeg_ax.legend(ncol=len(names), loc="upper right")
        psd_ax.set(xlabel="Частота, Гц", ylabel="PSD, В²/Гц")
        psd_ax.axvspan(8, 13, color="gold", alpha=0.25)
        alpha_line, = alpha_ax.plot([], [])
        alpha_ax.axhline(args.threshold, color="gray", linestyle="--")
        alpha_ax.set(xlabel="Последние пакеты PSD", ylabel="Альфа, В²")
        bar = bar_ax.barh([0], [0])[0]
        bar_ax.set(xlim=(0, 100), yticks=[], xlabel="Прогресс, %")

        def on_eeg(_, packet):
            for ch, trace in enumerate(traces):
                trace.extend(packet.get_processed_value(ch, i) * 1e6
                             for i in range(packet.get_samples_count()))

        def on_psd(_, packet):
            nonlocal progress
            freq, power = read_psd(packet)
            alpha = band_power(freq, power, 8, 13).mean()
            history.append(alpha)
            active = alpha >= args.threshold
            progress = min(100, max(0, progress + (2 if active else -1)))
            for line, row in zip(psd_lines, power):
                line.set_data(freq, row)
            alpha_line.set_data(range(len(history)), list(history))
            bar.set_width(progress)
            bar.set_color("tab:green" if active else "tab:blue")
            bar_ax.set_title(f"{progress}%")

        def update(_):
            locator.update()
            for line, trace in zip(eeg_lines, traces):
                line.set_data(np.arange(1 - len(trace), 1) / rate, list(trace))
            for ax in (eeg_ax, psd_ax, alpha_ax):
                ax.relim()
                ax.autoscale_view()

        device.set_on_eeg(on_eeg)
        device.set_on_psd(on_psd)
        with streaming(device):
            animation = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
            plt.show()


if __name__ == "__main__":
    main()
