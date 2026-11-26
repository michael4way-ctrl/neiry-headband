from headband import connection, listen, parser, streaming
from spectrum import band_power, read_psd


def main():
    args = parser("Пик PSD и мощность ритмов по каналам").parse_args()
    with connection(args) as (locator, device):
        channels = device.get_channel_names()
        names = [channels.get_name_by_index(i) for i in range(len(channels))]

        def on_psd(_, packet):
            freq, power = read_psd(packet)
            alpha = band_power(freq, power, 8, 13)
            beta = band_power(freq, power, 13, 30)
            for name, row, a, b in zip(names, power, alpha, beta):
                peak = row.argmax()
                print(f"{packet.get_timestamp()} {name}: пик {freq[peak]:.1f} Гц "
                      f"({row[peak]:.2e} В²/Гц), α {a:.2e} В², β {b:.2e} В²")

        device.set_on_psd(on_psd)
        with streaming(device):
            listen(locator)


if __name__ == "__main__":
    main()
