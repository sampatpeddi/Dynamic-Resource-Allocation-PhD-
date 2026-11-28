"""Replay traffic against a *simulated* EC2 Auto Scaling Group (no AWS needed).

Runs the exact scaler_core.decide() that the Lambda uses, once per minute, on
a cluster of 4-vCPU instances with a 120 s boot delay, and compares it with:
  * AWS target tracking on CPU (60 % target, 1-min eval, scale-in after 15 low minutes)
  * fixed-size groups
Usage: python3 local_replay.py [alpha ...]     (default: 0.15 0.27)
"""
from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from policies import Policy, ProposedPolicy, StaticPolicy   # noqa: E402
from scaler_core import Observation, ScalerConfig, decide    # noqa: E402
from simulator import Simulator                              # noqa: E402
from workload import SCENARIOS, generate_queries             # noqa: E402

VCPUS, BOOT_S, HORIZON = 4, 120.0, 1200.0
MAX_INST = 12
CFG = ScalerConfig(vcpus=VCPUS, min_instances=1, max_instances=MAX_INST)


class AwsScalerPolicy(ProposedPolicy):
    """Objectives 1-4 with the Lambda's scaling rule (decide() every 60 s)."""

    def __init__(self):
        super().__init__(parallel=True, feedback=True, n0=VCPUS * 2, kmax=VCPUS)
        self.name = "AWS-Proposed (this work)"
        self.arr = deque(); self.last_out = -1e9; self.last_eval = -1e9
        self.cur_target = VCPUS * 2

    def on_arrival(self, q):
        self.arr.append((q.arrival, self.pw(q)))

    def target(self, sim):
        if sim.t - self.last_eval < 60:
            return self.cur_target
        self.last_eval = sim.t
        while self.arr and self.arr[0][0] < sim.t - 300:
            self.arr.popleft()
        works = [w for _, w in self.arr]
        viol = [v for tt, v in self.recent if tt >= sim.t - 300]
        cur = math.ceil((sim.workers + sim.pending_count) / VCPUS)
        d = decide(CFG, Observation(
            now=sim.t, current=cur, queued=len(sim.queue), in_flight=len(sim.running),
            avg_pred_work_s=(sum(works) / len(works)) if works else 1.0,
            arrival_work_rate=sum(works) / 300.0, bias=self.bias.factor,
            violation_rate=(sum(viol) / len(viol)) if len(viol) >= 10 else None,
            last_scale_out=self.last_out))
        if d.scaled_out:
            self.last_out = sim.t
        self.cur_target = d.desired * VCPUS
        return self.cur_target

    def observe(self, q, t):                       # feedback: bias + violation window
        super().observe(q, t)


class CpuTargetTracking(Policy):
    """AWS 'Target tracking on average CPU = 60 %' with fixed 2 vCPUs per query."""
    name = "AWS CPU target-tracking"

    def __init__(self, target=0.6):
        self.n0, self.t, self.low, self.last, self.cur = VCPUS * 2, target, 0, -1e9, VCPUS * 2

    def choose_k(self, q, free, t): return min(2, free) if free >= 1 else None

    def target(self, sim):
        if sim.t - self.last < 60:
            return self.cur
        self.last = sim.t
        inst = max(1, math.ceil((sim.workers + sim.pending_count) / VCPUS))
        util = sim.busy / max(1, sim.workers)
        want = math.ceil(inst * util / self.t)
        if want > inst:
            self.low, inst = 0, min(MAX_INST, want)
        elif want < inst:
            self.low += 1
            if self.low >= 15:                      # AWS scales in after 15 low 1-min samples
                inst, self.low = max(1, want), 0
        else:
            self.low = 0
        self.cur = inst * VCPUS
        return self.cur


class Fixed(StaticPolicy):
    def __init__(self, inst):
        super().__init__(inst * VCPUS); self.name = f"Fixed {inst} instances"


def run(alpha, seeds=range(10)):
    rows = []
    for scen in SCENARIOS:
        for seed in seeds:
            base = generate_queries(seed, scen, HORIZON)
            rng = np.random.default_rng(seed)                  # predictions: truth x 20 % log-noise
            for q in base:
                q.pred_work = q.work * float(rng.lognormal(0, 0.2)); q.pred_mem = 0.0
            for pol in [AwsScalerPolicy(), CpuTargetTracking(), Fixed(4), Fixed(9)]:
                qs = [replace(q) for q in base]
                m, _ = Simulator(qs, pol, horizon=HORIZON, alpha=alpha, delay=BOOT_S,
                                 nmin=VCPUS, nmax=VCPUS * MAX_INST).run()
                rows.append(dict(alpha=alpha, scenario=scen, seed=seed, policy=pol.name,
                                 sla_violation_pct=m["sla_violation_pct"], p95_latency=m["p95_latency"],
                                 instance_hours=m["avg_workers"] / VCPUS * HORIZON / 3600))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    alphas = [float(a) for a in sys.argv[1:]] or [0.15, 0.27]
    df = pd.concat([run(a) for a in alphas])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "results", "local_replay_runs.csv"), index=False)
    s = df.groupby(["alpha", "scenario", "policy"])[["sla_violation_pct", "p95_latency", "instance_hours"]].mean().round(2)
    s.to_csv(os.path.join(HERE, "results", "local_replay_summary.csv"))
    print(s.to_string())
