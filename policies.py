"""Scheduling policies compared in the experiments."""
from __future__ import annotations

from collections import deque

from allocator import ResourceAllocator, speedup
from autoscaler import PredictiveAutoscaler, ReactiveAutoscaler
from sql_analyzer import BiasCorrector


class Policy:
    name = "policy"
    n0 = 8

    def bind(self, sim): ...
    def on_arrival(self, q): ...
    def observe(self, q, t): ...
    def order(self, queue, t): return queue


class StaticPolicy(Policy):
    """Fixed-size cluster, FIFO, one worker per query."""

    def __init__(self, n):
        self.n0, self.name = n, f"Static-{n}"

    def choose_k(self, q, free, t): return 1 if free >= 1 else None
    def target(self, sim): return self.n0


class ReactivePolicy(Policy):
    """Threshold autoscaling, FIFO, fixed 2 workers per query."""
    name = "Reactive"

    def __init__(self):
        self.scaler = ReactiveAutoscaler()
        self.n0 = self.scaler.n0

    def choose_k(self, q, free, t): return min(2, free) if free >= 1 else None
    def target(self, sim): return self.scaler.target(sim)


class ProposedPolicy(Policy):
    """Predict -> allocate -> parallel execute -> autoscale, with feedback.

    Flags (for the ablation study):
      parallel : allow >1 worker per query (Objective 3)
      feedback : online bias correction + SLA feedback controller
      oracle   : use true work/memory instead of predictions (upper bound)
    """

    def __init__(self, parallel=True, feedback=True, oracle=False, n0=8, kmax=8):
        self.parallel, self.feedback, self.oracle = parallel, feedback, oracle
        self.n0 = n0
        self.name = "Proposed" + ("" if parallel else "-NoParallel") \
            + ("" if feedback else "-NoFeedback") + ("-Oracle" if oracle else "")
        self.allocator = ResourceAllocator(kmax=kmax)
        self.scaler = PredictiveAutoscaler(n0=n0, kmax=kmax)
        self.bias = BiasCorrector()
        self.recent: deque = deque()          # (time, violated)
        self.last_fb = -1e9

    def bind(self, sim):
        self.allocator.alpha = sim.alpha
        self.allocator.worker_mem = sim.worker_mem
        self.scaler.kmax = self.allocator.useful_kmax()      # demand cap uses the real max speed-up

    # predictions as seen by the policy
    def pw(self, q):
        if self.oracle:
            return q.work
        return self.bias.apply(q.pred_work) if self.feedback else q.pred_work

    def pm(self, q): return q.mem if self.oracle else q.pred_mem

    def on_arrival(self, q): self.scaler.on_arrival(q.arrival, self.pw(q))

    def order(self, queue, t): return sorted(queue, key=lambda q: q.deadline)   # EDF

    def choose_k(self, q, free, t):
        if free < 1:
            return None
        if not self.parallel:
            return 1
        a = self.allocator.allocate(self.pw(q), self.pm(q), q.deadline - t, free)
        return a.k if a else None

    def target(self, sim):
        if self.feedback and sim.t - self.last_fb >= 30:
            self._adapt(sim.t)
        return self.scaler.target(sim, self.pw)

    def _adapt(self, t):
        """Feedback controller on the recent SLA-violation rate."""
        self.last_fb = t
        while self.recent and self.recent[0][0] < t - 60:
            self.recent.popleft()
        if len(self.recent) < 10:
            return
        v = sum(x for _, x in self.recent) / len(self.recent)
        if v > 0.05:
            self.scaler.headroom = min(2.0, self.scaler.headroom + 0.1)
            self.allocator.margin = min(1.6, self.allocator.margin + 0.05)
        elif v < 0.01:
            self.scaler.headroom = max(1.0, self.scaler.headroom - 0.03)
            self.allocator.margin = max(1.05, self.allocator.margin - 0.02)

    def observe(self, q, t):
        self.recent.append((t, (q.finish - q.arrival) > q.sla))
        if self.feedback:
            implied_work = q.exec_time * speedup(q.k, self.allocator.alpha)
            self.bias.update(q.pred_work, implied_work)
