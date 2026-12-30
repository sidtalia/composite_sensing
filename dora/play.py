#!/usr/bin/env python3
"""dora node: plays a recording of record.py into the nodes' fake sensors, at the speed it was recorded.
PLAY (JSON): {"path": directory, "delay_s": 5 (the nodes start up), "start_s": 0, "duration_s": 0 (all of it)}

Every stamp moves by the same amount, so the data looks live to the nodes and stays in step between the sensors.
Speed is 1x only: the nodes use the host clock."""
import json
import os
import queue
import threading
import time

from dora import Node

from recording import message, read, shift

cfg = json.loads(os.environ["PLAY"])
start_ns, duration_ns = int(cfg.get("start_s", 0) * 1e9), int(cfg.get("duration_s", 0) * 1e9)
node = Node()
wanted = set(node.node_config()["outputs"])  # the recording may hold more than this dataflow uses
ahead = queue.Queue(maxsize=2000)  # unpacked in time, 1-2 s


def reader():
    first, latched = None, {}
    for name, arrival, *msg in read(cfg["path"]):
        first = first or arrival
        if name not in wanted:
            continue
        if arrival - first < start_ns:
            if name.endswith("_static_tf"):  # a node sends it once, at its start
                latched[name] = msg
            continue
        if duration_ns and arrival - first > start_ns + duration_ns:
            break
        for n, m in latched.items():
            ahead.put((n, arrival, m))
        latched = {}
        ahead.put((name, arrival, msg))


thread = threading.Thread(target=reader, daemon=True)
thread.start()
time.sleep(cfg.get("delay_s", 5))
while thread.is_alive() and not ahead.full():
    time.sleep(0.05)
moved, sent, late_ms = None, {}, 0.0
while thread.is_alive() or not ahead.empty():
    try:
        name, arrival, msg = ahead.get(timeout=0.5)
    except queue.Empty:
        continue
    if moved is None:
        moved = time.time_ns() - arrival
    shift(msg[1], moved)
    msg = message(*msg)
    wait = (arrival + moved - time.time_ns()) * 1e-9
    if wait > 0:
        time.sleep(wait)
    late_ms = max(late_ms, -wait * 1e3)
    node.send_output(name, msg)
    sent[name] = sent.get(name, 0) + 1
    if (ev := node.try_recv()) and ev["type"] == "STOP":
        break
time.sleep(1.0)  # the last messages
print("PLAY_DONE", sent, f"latest {late_ms:.0f} ms late", flush=True)
