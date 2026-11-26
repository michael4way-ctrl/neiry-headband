from headband import connection, listen, parser, streaming
from CapsuleSDK.MEMS import MEMS


def on_mems(_, data):
    for i in range(len(data)):
        a = data.get_accelerometer(i)
        g = data.get_gyroscope(i)
        print(f"{data.get_timestamp(i)} {a.x:.4f} {a.y:.4f} {a.z:.4f} "
              f"{g.x:.4f} {g.y:.4f} {g.z:.4f}")


def main():
    options = parser("Поток акселерометра и гироскопа HeadBand")
    options.set_defaults(band=True)
    args = options.parse_args()
    with connection(args) as (locator, device):
        mems = MEMS(device, locator.get_lib())
        mems.set_on_update(on_mems)
        print("time_ms ax ay az gx gy gz")
        with streaming(device):
            listen(locator)


if __name__ == "__main__":
    main()
