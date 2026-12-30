#!/usr/bin/env python3
"""dora node, one per sensor node: writes every message it gets to RECORD_DIR, images packed (recording.py). Play it with play.py.
Low priority: a busy computer slows this process, not the sensor nodes. dora then drops the oldest images."""
import os
import threading
import time

from dora import Node

from recording import Writer

os.nice(10)
out, counts, dropped, stop = Writer(os.environ["RECORD_DIR"]), {}, {}, threading.Event()
MAX_WAITING = 600  # messages, about 1 s


def write():
    while not stop.is_set():
        if not out.write_next():
            time.sleep(0.005)


thread = threading.Thread(target=write)
thread.start()
for ev in Node():
    if ev["type"] == "STOP":
        break
    if ev["type"] != "INPUT" or ev["id"] == "tick":
        continue
    name = ev["id"]
    if len(out.todo) >= MAX_WAITING:
        if name not in dropped:
            print(f"record: the disk or the encoder is too slow, dropping {name}", flush=True)
        dropped[name] = dropped.get(name, 0) + 1
        continue
    if not thread.is_alive():
        raise RuntimeError("the writer stopped, see above")
    out.add(name, time.time_ns(), ev["value"])
    counts[name] = counts.get(name, 0) + 1
stop.set()
thread.join()
out.close()
print("recorded", counts, "MB", {k: round(v / 1e6, 1) for k, v in out.bytes.items()}, "dropped", dropped, flush=True)
