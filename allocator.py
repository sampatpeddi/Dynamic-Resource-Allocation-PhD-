"""Objective 1 - dynamic resource allocator.

Given the predicted demand of a query (work in core-seconds, memory in GB) and
its remaining time budget (SLA slack), choose the *smallest* number of workers
that still meets the deadline.  Smallest-sufficient allocation is what keeps
cost low: parallel speed-up is sub-linear (Amdahl-style overhead), so giving a
query more workers than it needs wastes capacity other queries could use.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def speedup(k: int, alpha: float) -> float:
    """Sub-linear parallel speed-up with coordination overhead alpha."""
    return k / (1.0 + alpha * (k - 1))


def spill_factor(mem: float, k: int, worker_mem: float) -> float:
    """Slow-down when the per-worker memory share exceeds worker memory."""
    over = mem / (k * worker_mem)
    return min(3.0, 1.0 + 0.6 * max(0.0, over - 1.0))


def exec_time(work: float, mem: float, k: int, alpha: float, worker_mem: float,
              min_time: float = 0.5) -> float:
    """Estimated runtime; min_time is the fixed start-up cost of a query
    (0.5 s in the cluster simulator, ~0 for the small real SQLite demo)."""
    return max(min_time, work / speedup(k, alpha) * spill_factor(mem, k, worker_mem))


@dataclass
class Allocation:
    k: int
    feasible: bool        # True if the deadline is predicted to be met
    est_time: float


class ResourceAllocator:
    def __init__(self, kmax: int = 8, worker_mem: float = 4.0,
                 alpha: float = 0.08, margin: float = 1.1, min_time: float = 0.5):
        self.kmax, self.worker_mem, self.alpha, self.margin = kmax, worker_mem, alpha, margin
        self.min_time = min_time

    def required(self, pred_work: float, pred_mem: float, slack: float) -> Allocation:
        """Smallest k predicted to finish within `slack` seconds."""
        k_mem = 1
        if pred_mem > 0:
            k_mem = max(1, min(self.kmax, math.ceil(pred_mem / self.worker_mem)))
        for k in range(k_mem, self.kmax + 1):
            t = exec_time(pred_work, pred_mem, k, self.alpha, self.worker_mem, self.min_time)
            if t * self.margin <= slack:
                return Allocation(k, True, t)
        t = exec_time(pred_work, pred_mem, self.kmax, self.alpha, self.worker_mem, self.min_time)
        return Allocation(self.kmax, False, t)

    def allocate(self, pred_work: float, pred_mem: float, slack: float,
                 free: int | None = None) -> Allocation | None:
        """Allocation for the current cluster state; None means 'wait'."""
        need = self.required(pred_work, pred_mem, slack)
        if free is None or free >= need.k:
            return need
        k_mem = 1
        if pred_mem > 0:
            k_mem = max(1, min(self.kmax, math.ceil(pred_mem / self.worker_mem)))
        # deadline already unreachable: start as soon as a useful share is free
        if not need.feasible and free >= max(k_mem, math.ceil(need.k / 2)):
            t = exec_time(pred_work, pred_mem, free, self.alpha, self.worker_mem, self.min_time)
            return Allocation(free, False, t)
        return None
