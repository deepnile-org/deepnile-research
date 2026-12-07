"""Round M258 (21 Nov): the towers' speed over home lines against today's chain by layers. A Monte Carlo; no model is
trained, and a towers model's QUALITY is not simulated (only training tells).

Inputs (from rounds M254-M255 on this PC + the Mac, MTP with 3 guesses = 4 rows a step):
  - C_TOTAL: the whole model's compute for one step of 4 rows on PC-like members, calibrated so that the two-device
    chain gives M254's ~97 ms a step (the check below).
  - DRAFT: MTP's own drafting, 14 ms a step (M255: "between steps" at k=3).
  - words a step: 3.76 (code), 2.84 (English) (M254).
  - one-way trip: 5.75 ms (M255's hello 11.5 / 2), 10.5 (13 Nov's day line, 21 / 2), 0.5 (a LAN).
  - 4 KB a row on the bf16 wire (2048 numbers); 4 rows a step.
  - each link's jitter: an exponential delay a trip, mean 2 ms (wired) or 6 ms (Wi-Fi).
Chain by layers, N devices: a loop of N trips a step; the compute is summed (C_TOTAL whatever N); each trip carries
the step's rows. Towers, N devices: each computes C_TOTAL / N plus a fixed 5 ms (the parts that do not shrink with
the width); one trip a step; each waits for the slowest of the N-1 others; each sends its 1/N share of every row to the
N-1 others. Hub: the word chosen on the asker's device (the privacy decision): towers -> asker -> towers, two trips.
    python experiments\\M258-towers-sim.py
"""
import random, statistics, sys
# (21 Nov 05:25) optional: SCALE (the model's compute against the 35B's) and DRAFT ms, e.g. 3.3 28 for a 122B-A10B class
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

ROWS = 4; KB_ROW = 4.0; DRAFT = float(sys.argv[2]) if len(sys.argv) > 2 else 14.0; FIXED = 5.0; STEPS = 20000
WORDS = {"code": 3.76, "english": 2.84}

def link(one_way, jit, kbytes, mbit):
    return one_way + random.expovariate(1.0 / jit) + kbytes * 8.0 / (mbit * 1000.0) * 1000.0   # ms

def chain_step(n, c_total, one_way, jit, mbit):
    t = c_total + DRAFT
    for _ in range(n):
        t += link(one_way, jit, ROWS * KB_ROW, mbit)
    return t

def towers_step(n, c_total, one_way, jit, mbit, hub):
    comp = c_total / n + FIXED + DRAFT
    if n == 1:
        return c_total + DRAFT
    up_kb = (n - 1) * ROWS * KB_ROW / n          # what each tower uploads a step
    wait = max(link(one_way, jit, up_kb, mbit) for _ in range(n - 1))
    t = comp + wait
    if hub:                                       # the word on the asker's device: back to every tower
        t += max(link(one_way, jit, 0.1, mbit) for _ in range(n))
    return t

def speed(stepfn, *a):
    ms = statistics.fmean(stepfn(*a) for _ in range(STEPS))
    return ms, {k: 1000.0 * w / ms for k, w in WORDS.items()}

random.seed(7)
# calibration: the two-device chain at M254's night (one-way 5.75, wired-ish jitter 2) must give ~97 ms a step
UP_CAL = 15.0
c_total = 97.0 - 14.0 - 2 * (5.75 + 2.0 + ROWS * KB_ROW * 8.0 / (UP_CAL * 1000.0) * 1000.0)
c_total *= SCALE
print(f"scale {SCALE}, draft {DRAFT} ms")
print(f"calibrated (then scaled): the whole model's compute for a step of {ROWS} rows = {c_total:.1f} ms (upload {UP_CAL:.0f} Mbit)")
ms, sp = speed(chain_step, 2, c_total, 5.75, 2.0, UP_CAL)
print(f"check, the chain of 2 at M254's setting: {ms:.1f} ms a step, code {sp['code']:.1f}, English {sp['english']:.1f} words a second (M254: code 40.8-42.8, English 29.9-31.9)")
print()
for label, one_way, jit in (("night line, wired (one-way 5.75 ms)", 5.75, 2.0), ("day line, Wi-Fi (one-way 10.5 ms)", 10.5, 6.0), ("one LAN (0.5 ms)", 0.5, 0.3)):
    for mbit in (5.0, 15.0, 50.0):
        print(f"== {label}, upload {mbit:.0f} Mbit: words a second, code / English")
        row = []
        for n in (1, 2, 4, 8, 16):
            _, c = speed(chain_step, n, c_total, one_way, jit, mbit) if n > 1 else speed(towers_step, 1, c_total, one_way, jit, mbit, False)
            _, t = speed(towers_step, n, c_total, one_way, jit, mbit, False)
            _, h = speed(towers_step, n, c_total, one_way, jit, mbit, True)
            row.append(f"N={n:>2}: chain {c['code']:5.1f}/{c['english']:4.1f} | towers {t['code']:5.1f}/{t['english']:5.1f} | towers+hub {h['code']:5.1f}/{h['english']:5.1f}")
        print("\n".join("   " + r for r in row))
