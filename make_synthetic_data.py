"""Write made-up data in the same format as the real study, so the pipeline can run.

The real ratings and participant details are personal data and are not published.
This file only reproduces the design: 36 listeners (18 per headphone), 24 trials each
(6 conditions x 2 signals x 2 blocks, drums off in block 1 and on in block 2),
5 questions rated on a 1-6 scale. Values are random; any "result" from them is meaningless.

    python make_synthetic_data.py      # writes 00_data/trials_long.csv and 00_data/participants_clean.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
OUT = Path(__file__).resolve().parent / "00_data"
OUT.mkdir(exist_ok=True)

CONDS = ["C1", "C2", "C3", "C4", "C5", "C6"]
CLAB = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6", "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct"}
# made-up condition effects on the 1-6 scale, just so the tests have something to find
SHIFT = {"C1": 0.0, "C2": -0.6, "C3": -0.2, "C4": -0.3, "C5": -0.8, "C6": -1.5}

participants, trials = [], []
for i in range(36):
    pid = f"P{i + 1:04d}"
    hp = "Mushroom" if i % 2 == 0 else "DT770"
    exp = rng.choice(["experienced", "not experienced"])
    height = round(float(rng.normal(176, 8)), 1)
    participants.append(dict(participant=pid, age=int(rng.integers(20, 50)), gender=rng.choice(["male", "female"], p=[.75, .25]),
                             experience=exp, height_raw="", headphone=hp, height_cm=height, height_source="synthetic"))
    listener = rng.normal(0, 0.5)
    t = 0
    for block, drums in ((1, "off"), (2, "on")):
        cells = [(c, s) for c in CONDS for s in ("speech", "sax")]
        for pos, k in enumerate(rng.permutation(len(cells)), start=1):
            c, sig = cells[k]
            t += 1
            row = dict(participant=pid, headphone=hp, experience=exp, trial=t, block=block, position_in_block=pos,
                       signal=sig, drums=drums, condition=c, condition_label=CLAB[c])
            for q in ("q1", "q2", "q3", "q4", "q5"):
                extra = -0.4 if (hp == "DT770" and c in ("C4", "C5") and q == "q3") else 0.0
                row[q] = int(np.clip(np.rint(4.2 + SHIFT[c] + extra + listener + rng.normal(0, 0.9)), 1, 6))
            trials.append(row)

pd.DataFrame(participants).to_csv(OUT / "participants_clean.csv", index=False)
pd.DataFrame(trials).to_csv(OUT / "trials_long.csv", index=False)
print(f"wrote {len(participants)} listeners and {len(trials)} trials to {OUT}")
