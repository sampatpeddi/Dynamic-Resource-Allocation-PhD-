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
        self.min_gain = 0.2          # an extra worker must add at least this much speed-up

    def useful_kmax(self) -> int:
        """Largest k whose extra worker still gives a real speed-up.
        If parallelism does not pay (e.g. alpha >= 1, or one CPU) this is 1."""
        best = 1
        for k in range(2, self.kmax + 1):
            if speedup(k, self.alpha) < 1.05 or speedup(k, self.alpha) - speedup(k - 1, self.alpha) < self.min_gain:
                break
            best = k
        return best

    def required(self, pred_work: float, pred_mem: float, slack: float) -> Allocation:
        """Smallest k predicted to finish within `slack` seconds.

        Memory is handled through the spill penalty inside exec_time(), not as a
        forced minimum k: extra workers are only added when they actually make
        the deadline, so a few big-memory queries cannot waste capacity when
        parallelism barely pays (high alpha).  If no k meets the deadline, the
        k with the shortest estimated time is returned."""
        kcap = self.useful_kmax()
        best = None
        for k in range(1, kcap + 1):
            t = exec_time(pred_work, pred_mem, k, self.alpha, self.worker_mem, self.min_time)
            if t * self.margin <= slack:
                return Allocation(k, True, t)
            if best is None or t < best.est_time - 1e-9:
                best = Allocation(k, False, t)
        return best

    def allocate(self, pred_work: float, pred_mem: float, slack: float,
                 free: int | None = None) -> Allocation | None:
        """Allocation for the current cluster state; None means 'wait'."""
        need = self.required(pred_work, pred_mem, slack)
        if free is None or free >= need.k:
            return need
        # deadline already unreachable: start as soon as a useful share is free
        if not need.feasible and free >= max(1, math.ceil(need.k / 2)):
            t = exec_time(pred_work, pred_mem, free, self.alpha, self.worker_mem, self.min_time)
            return Allocation(free, False, t)
        return None
