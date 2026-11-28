"""Traffic generator: sends SQL queries through the gateway following a load
pattern, so you can watch the ASG scale.

    QUEUE_URL=... python3 loadgen.py --scenario bursty --minutes 20
Scenarios: steady, bursty (4x for 60 s every 4 min), peak (ramp up and down).
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time

import numpy as np

from gateway import Gateway
from workload import gen_spec, spec_to_sql

RATES = {   # queries per second at elapsed time t (seconds)
    "steady": lambda t: 2.0,
    "bursty": lambda t: 1.0 * (4.0 if (t % 240) < 60 else 1.0),
    "peak": lambda t: 0.5 + 4.0 * math.sin(math.pi * t / 1200.0) ** 2,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=RATES, default="steady")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--sla", type=float, default=5.0, help="allowed response time (s)")
    ap.add_argument("--model", default="model.pkl")
    a = ap.parse_args()
    g = Gateway(os.environ["QUEUE_URL"], a.model)
    rng = np.random.default_rng(1)
    t0, n = time.time(), 0
    while time.time() - t0 < a.minutes * 60:
        t = time.time() - t0
        g.submit(spec_to_sql(gen_spec(rng)), a.sla)
        n += 1
        time.sleep(random.expovariate(RATES[a.scenario](t)))
        if n % 50 == 0:
            print(f"t={t:6.0f}s sent={n} rate={RATES[a.scenario](t):.1f}/s", flush=True)
    print("done, sent", n)
