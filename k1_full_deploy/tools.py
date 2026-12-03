#!/usr/bin/env python3
"""Small helpers for the scripts in this folder. Needs nothing but Python.

    python3 tools.py get  <url>               print what the address answers
    python3 tools.py wait <url> [seconds]     wait until the address answers
    python3 tools.py walk <base url> <vx> <vy> <wz> <seconds>    send a walking command for a while, then stop
"""
import sys
import time
from urllib.request import urlopen


def get(url, timeout=3.0):
    with urlopen(url, timeout=timeout) as r:
        return r.read().decode().strip()


def main():
    cmd = sys.argv[1]
    if cmd == "get":
        print(get(sys.argv[2]))
    elif cmd == "wait":
        end = time.time() + float(sys.argv[3] if len(sys.argv) > 3 else 15)
        while time.time() < end:
            try:
                print(get(sys.argv[2], 1.0))
                return
            except Exception:  # noqa: BLE001
                time.sleep(0.3)
        sys.exit("no answer from " + sys.argv[2])
    elif cmd == "walk":
        base, vx, vy, wz, secs = sys.argv[2].rstrip("/"), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
        end = time.time() + secs
        try:
            while time.time() < end:
                print(get("%s/move?vx=%.3f&vy=%.3f&wz=%.3f" % (base, vx, vy, wz), 1.0))
                time.sleep(0.1)
        finally:
            print(get(base + "/stop", 2.0))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
