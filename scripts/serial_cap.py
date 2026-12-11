import argparse
import sys
import time

import serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem1101")
    ap.add_argument("--send")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--until")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    t0 = time.time()
    while True:
        try:
            port = serial.Serial(args.port, args.baud, timeout=0.2)
            break
        except serial.SerialException:
            if time.time() - t0 > 15:
                raise
            time.sleep(0.5)
    with port as s:
        time.sleep(0.3)
        s.reset_input_buffer()
        if args.send is not None:
            s.write((args.send + "\n").encode())
            s.flush()
        buf = b""
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            chunk = s.read(4096)
            if chunk:
                buf += chunk
                import os
                os.write(1, chunk)
                if args.until and args.until.encode() in buf:
                    time.sleep(0.3)
                    tail = s.read(4096)
                    sys.stdout.write(tail.decode("utf-8", "replace"))
                    break


if __name__ == "__main__":
    main()