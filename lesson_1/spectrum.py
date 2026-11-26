import numpy as np


def read_psd(packet):
    n = packet.get_frequencies_count()
    freq = np.array([packet.get_frequency(i) for i in range(n)])
    power = np.array([[packet.get_psd(ch, i) for i in range(n)]
                      for ch in range(packet.get_channels_count())])
    return freq, power


def band_power(freq, power, low, high):
    if len(freq) < 2 or freq[0] > low or freq[-1] < high:
        raise ValueError(f"PSD не покрывает диапазон {low}–{high} Гц")
    inside = (freq > low) & (freq < high)
    grid = np.r_[low, freq[inside], high]
    return np.array([np.trapezoid(np.interp(grid, freq, row), grid) for row in power])
