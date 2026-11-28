"""Objective 4 - autoscaling.

ReactiveAutoscaler   : threshold rule on utilisation / queue length (HPA-like baseline).
PredictiveAutoscaler : sizes the cluster from the *predicted* work in the system
                       (queued + running) plus the predicted arrival work rate,
                       multiplied by a headroom factor that a feedback loop
                       tunes from observed SLA violations.
"""
from __future__ import annotations

import math
from collections import deque

from allocator import speedup


class ReactiveAutoscaler:
    def __init__(self, n0=8, nmin=4, nmax=48, interval=15.0):
        self.n0, self.nmin, self.nmax, self.interval = n0, nmin, nmax, interval
        self.last_eval = -1e9
        self.last_up = -1e9
        self.last_target = n0

    def target(self, sim) -> int:
        t = sim.t
        if t - self.last_eval < self.interval:
            return self.last_target
        self.last_eval = t
        util = sim.busy / max(1, sim.workers)
        qlen = len(sim.queue)
        cur = sim.workers + sim.pending_count
        tgt = cur
        if util > 0.8 or qlen > 10:
            tgt = min(self.nmax, cur + max(2, int(cur * 0.25)))
            self.last_up = t
        elif util < 0.3 and qlen == 0 and t - self.last_up > 60:
            tgt = max(self.nmin, cur - max(1, int(cur * 0.1)))
        self.last_target = tgt
        return tgt


class PredictiveAutoscaler:
    def __init__(self, n0=8, nmin=4, nmax=48, horizon_s=20.0, headroom=1.3,
                 eff=0.85, interval=5.0, cooldown=60.0, kmax=8, arr_window=30.0):
        self.n0, self.nmin, self.nmax = n0, nmin, nmax
        self.kmax, self.arr_window = kmax, arr_window
        self.horizon_s, self.headroom, self.eff = horizon_s, headroom, eff
        self.interval, self.cooldown = interval, cooldown
        self.arrivals: deque = deque()      # (time, predicted work)
        self.last_eval = -1e9
        self.last_out = -1e9
        self.last_target = n0

    def on_arrival(self, t: float, pred_work: float) -> None:
        self.arrivals.append((t, pred_work))

    def target(self, sim, pw_fn) -> int:
        t = sim.t
        if t - self.last_eval < self.interval:
            return self.last_target
        self.last_eval = t
        # A query can never use more than kmax workers, so its demand is spread
        # over at least its fastest possible runtime (keeps one huge query from
        # triggering a massive, pointless scale-out).
        sk = speedup(self.kmax, sim.alpha)
        H = self.horizon_s
        demand = 0.0
        for q in sim.queue:                   # queued work, in workers
            w = pw_fn(q)
            demand += (w / self.eff) / max(H, w / sk)
        for _, q in sim.running:              # work still running
            fin = q.start + pw_fn(q) / speedup(q.k, sim.alpha)
            rem = max(0.0, fin - t)
            demand += q.k * rem / max(H, rem)
        while self.arrivals and self.arrivals[0][0] < t - self.arr_window:
            self.arrivals.popleft()
        for _, w in self.arrivals:            # expected new work (arrival rate)
            demand += (w / self.eff) / max(self.arr_window, w / sk)
        tgt = math.ceil(self.headroom * demand)
        tgt = max(self.nmin, min(self.nmax, tgt))
        cur = sim.workers + sim.pending_count
        if tgt < cur and t - self.last_out < self.cooldown:
            tgt = cur                         # damp scale-in
        if tgt > cur:
            self.last_out = t
        self.last_target = tgt
        return tgt
