"""Discrete-time cloud cluster simulator (1 s steps).

A cluster has `workers` VMs (4 GB each).  Queries wait in a queue; the policy
decides ordering, how many workers each query gets, and the target cluster
size.  New VMs take `delay` seconds to become available (provisioning lag) and
are billed from the moment they are requested.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from allocator import exec_time


class Simulator:
    def __init__(self, queries, policy, horizon=1200.0, dt=1.0, worker_mem=4.0,
                 alpha=0.08, price=1e-4, delay=15.0, drain=900.0, nmin=2, nmax=64):
        self.queries = sorted(queries, key=lambda q: q.arrival)
        self.policy, self.horizon, self.dt = policy, horizon, dt
        self.worker_mem, self.alpha, self.price = worker_mem, alpha, price
        self.delay, self.drain, self.nmin, self.nmax = delay, drain, nmin, nmax
        self.t = 0.0
        self.workers = policy.n0
        self.pending: list[list] = []          # [ready_time, count]
        self.queue, self.running, self.completed = [], [], []
        self.busy = 0

    @property
    def pending_count(self) -> int:
        return sum(c for _, c in self.pending)

    def run(self):
        pol, qs = self.policy, self.queries
        pol.bind(self)
        i, busy_ws, prov_ws, series = 0, 0.0, 0.0, []
        t_end = self.horizon + self.drain
        while self.t < t_end:
            t = self.t
            while i < len(qs) and qs[i].arrival <= t:           # arrivals
                self.queue.append(qs[i])
                pol.on_arrival(qs[i])
                i += 1
            still = []                                          # completions
            for f, q in self.running:
                if f <= t:
                    q.finish = f
                    self.completed.append(q)
                    pol.observe(q, t)
                else:
                    still.append((f, q))
            self.running = still
            self.busy = sum(q.k for _, q in self.running)
            ready = [p for p in self.pending if p[0] <= t]      # provisioning
            self.workers += sum(c for _, c in ready)
            self.pending = [p for p in self.pending if p[0] > t]

            cur = self.workers + self.pending_count             # autoscaling
            tgt = int(min(self.nmax, max(self.nmin, pol.target(self))))
            if tgt > cur:
                self.pending.append([t + self.delay, tgt - cur])
            elif tgt < self.workers:
                self.workers -= max(0, min(self.workers - tgt, self.workers - self.busy))

            free = self.workers - self.busy                     # dispatch
            if free > 0 and self.queue:
                for q in pol.order(self.queue, t)[:60]:
                    if free <= 0:
                        break
                    k = pol.choose_k(q, free, t)
                    if not k:
                        continue
                    k = min(k, free)
                    q.k, q.start = k, t
                    q.exec_time = exec_time(q.work, q.mem, k, self.alpha, self.worker_mem)
                    self.running.append((t + q.exec_time, q))
                    self.queue.remove(q)
                    free -= k
                    self.busy += k

            if t < self.horizon:
                busy_ws += self.busy * self.dt
                prov_ws += (self.workers + self.pending_count) * self.dt
            if int(t) % 5 == 0:
                series.append((t, self.workers, self.pending_count, self.busy, len(self.queue)))
            self.t += self.dt
            if t >= self.horizon and not self.queue and not self.running and i >= len(qs):
                break
        return self._metrics(busy_ws, prov_ws), pd.DataFrame(
            series, columns=["t", "workers", "pending", "busy", "queue"])

    def _metrics(self, busy_ws, prov_ws) -> dict:
        lat, viol = [], 0
        for q in self.queries:
            if q.finish is None:                                # never finished
                l = self.t - q.arrival
                viol += 1
            else:
                l = q.finish - q.arrival
                viol += l > q.sla
            lat.append(l)
        lat = np.array(lat)
        return dict(
            policy=self.policy.name, n_queries=len(lat),
            mean_latency=float(lat.mean()), p95_latency=float(np.percentile(lat, 95)),
            sla_violation_pct=100.0 * viol / len(lat),
            utilization_pct=100.0 * busy_ws / max(prov_ws, 1e-9),
            avg_workers=prov_ws / self.horizon,
            cost=prov_ws * self.price,
            cost_per_query=prov_ws * self.price / len(lat),
            throughput=sum(1 for q in self.completed if q.finish <= self.horizon) / self.horizon,
        )
