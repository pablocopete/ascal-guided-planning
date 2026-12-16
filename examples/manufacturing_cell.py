"""A stand-in for someone else's software: a manufacturing-cell simulator.

It runs as a separate process and speaks JSON lines on stdin/stdout. Each
request is ``{"state": [...facts...], "action": [name, arg, ...]}``; each reply
is ``{"ok": true, "state": [...]}`` or ``{"ok": false}``. Facts are lists such
as ``["in", "part1", "cutter"]``. Used by ``03_external_program.py``.

Rules: a part waiting on the belt can be loaded into an idle machine; a cutter
cuts the part inside it; a painter paints a part that has been cut; unloading
puts the part back on the belt; a painted part on the belt can be stored.
"""

import json
import sys


def step(state, action):
    s = {tuple(f) for f in state}
    name, *args = action
    if name == "load":
        part, machine = args
        if ("waiting", part) in s and ("idle", machine) in s:
            return s - {("waiting", part), ("idle", machine)} | {("in", part, machine)}
    elif name == "cut":
        part, machine = args
        if ("in", part, machine) in s and ("cutter", machine) in s:
            return s | {("is-cut", part)}
    elif name == "paint":
        part, machine = args
        if ("in", part, machine) in s and ("painter", machine) in s and ("is-cut", part) in s:
            return s | {("is-painted", part)}
    elif name == "unload":
        part, machine = args
        if ("in", part, machine) in s:
            return s - {("in", part, machine)} | {("waiting", part), ("idle", machine)}
    elif name == "store":
        (part,) = args
        if ("waiting", part) in s and ("is-painted", part) in s:
            return s - {("waiting", part)} | {("stored", part)}
    return None


for line in sys.stdin:
    request = json.loads(line)
    nxt = step(request["state"], request["action"])
    reply = {"ok": False} if nxt is None else {"ok": True, "state": sorted(nxt)}
    print(json.dumps(reply), flush=True)
