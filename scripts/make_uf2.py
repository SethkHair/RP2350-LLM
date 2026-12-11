import argparse
import struct
from pathlib import Path

FAMILY = {"rp2040": 0xE48BFF56, "rp2350": 0xE48BFF57}
XIP_BASE = 0x10000000


def make_uf2(data, flash_offset, family):
    data = data + b"\x00" * (-len(data) % 256)
    n = len(data) // 256
    out = bytearray()
    for i in range(n):
        block = struct.pack(
            "<8I", 0x0A324655, 0x9E5D5157, 0x00002000,
            XIP_BASE + flash_offset + i * 256, 256, i, n, FAMILY[family],
        )
        block += data[i * 256 : (i + 1) * 256]
        block += b"\x00" * 220
        block += struct.pack("<I", 0x0AB16F30)
        out += block
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("uf2")
    ap.add_argument("--offset", type=lambda x: int(x, 0), default=0x40000)
    ap.add_argument("--family", choices=FAMILY, default="rp2350")
    args = ap.parse_args()
    data = Path(args.bin).read_bytes()
    Path(args.uf2).write_bytes(make_uf2(data, args.offset, args.family))
    print(f"{args.uf2}: {len(data)} bytes at flash offset {hex(args.offset)}")


if __name__ == "__main__":
    main()