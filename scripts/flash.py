import glob
import shutil
import sys
import time
from pathlib import Path


def find_bootsel():
    for pat in ("/Volumes/RPI-RP2", "/Volumes/RP2350", "/media/*/RPI-RP2"):
        for v in glob.glob(pat):
            if Path(v, "INFO_UF2.TXT").exists():
                return v
    return None


def wait_bootsel(timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = find_bootsel()
        if v:
            return v
        time.sleep(0.5)
    return None


def wait_unmount(vol, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not Path(vol, "INFO_UF2.TXT").exists():
            return True
        time.sleep(0.5)
    return False


def touch_1200(port):
    import serial

    with serial.Serial(port, 1200):
        pass


def main():
    files = sys.argv[1:]
    if not files:
        print("usage: flash.py file.uf2 [file2.uf2 ...] [--port /dev/cu.usbmodemXXX]")
        raise SystemExit(2)
    port = None
    if "--port" in files:
        i = files.index("--port")
        port = files[i + 1]
        files = files[:i] + files[i + 2 :]

    for i, f in enumerate(files):
        vol = find_bootsel()
        if not vol:
            if port is None:
                ports = glob.glob("/dev/cu.usbmodem*")
                port = ports[0] if ports else None
            if port:
                print(f"rebooting {port} into BOOTSEL")
                touch_1200(port)
            vol = wait_bootsel()
        if not vol:
            print("no BOOTSEL volume found; hold BOOTSEL while plugging in")
            raise SystemExit(1)
        print(f"copying {f} -> {vol}")
        shutil.copy(f, vol)
        wait_unmount(vol)
        if i < len(files) - 1:
            time.sleep(2)
    print("done")


if __name__ == "__main__":
    main()