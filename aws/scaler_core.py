"""Objective 4 - pure scaling decision for the EC2 Auto Scaling Group.

No AWS imports, so it is fully unit-testable.  Inputs are numbers read from
SQS / CloudWatch / the ASG; the output is the desired number of instances.

Demand model (same idea as autoscaler.PredictiveAutoscaler in the simulator):
    backlog work   = queued queries x avg predicted work x feedback bias
    arrival work   = predicted core-seconds arriving per second (last window)
    cores needed   = headroom x ( backlog / (eff x drain_s)  +  arrival / eff )
    instances      = ceil( cores needed / (vcpus x parallel_eff) )
Feedback loop (Objective 4):
    bias     = observed runtime / predicted runtime  (workers publish the ratio)
    headroom = rises when the recent SLA-violation rate is high, falls when low.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ScalerConfig:
    vcpus: int = 4                 # vCPUs per instance (c5.xlarge = 4)
    min_instances: int = 1
    max_instances: int = 10        # HARD COST CAP - raise deliberately
    drain_s: float = 60.0          # time in which we want the backlog cleared
    eff: float = 0.85              # fraction of a core usable for query work
    parallel_eff: float = 0.8      # loss from sub-linear parallel speed-up
    base_headroom: float = 1.3
    min_headroom: float = 1.0
    max_headroom: float = 2.0
    viol_high: float = 0.05        # raise headroom above this violation rate
    viol_low: float = 0.01         # lower headroom below this
    bias_lo: float = 0.5
    bias_hi: float = 2.5
    scale_in_max_frac: float = 0.25    # remove at most 25 % of instances per run
    scale_in_cooldown_s: float = 300.0  # wait after a scale-out before scaling in
    idle_scale_in_floor: int = 1


@dataclass
class Observation:
    now: float                     # unix seconds
    current: int                   # instances in service + pending
    queued: int                    # messages waiting in SQS
    in_flight: int                 # messages being processed
    avg_pred_work_s: float         # mean predicted core-seconds per query (recent)
    arrival_work_rate: float       # predicted core-seconds arriving per second
    bias: float = 1.0              # observed/predicted runtime ratio
    violation_rate: float | None = None   # recent SLA violation rate, None if unknown
    last_scale_out: float = 0.0    # unix time of the last scale-out


@dataclass
class Decision:
    desired: int
    reason: str
    cores_needed: float
    headroom: float
    scaled_out: bool = False


def headroom_for(cfg: ScalerConfig, violation_rate: float | None) -> float:
    """Stateless feedback controller on the SLA-violation rate."""
    if violation_rate is None:
        return cfg.base_headroom
    if violation_rate > cfg.viol_high:
        h = cfg.base_headroom + 4.0 * (violation_rate - cfg.viol_high)
    elif violation_rate < cfg.viol_low:
        h = cfg.base_headroom - 0.3 * (1 - violation_rate / cfg.viol_low)
    else:
        h = cfg.base_headroom
    return min(cfg.max_headroom, max(cfg.min_headroom, h))


def decide(cfg: ScalerConfig, o: Observation) -> Decision:
    bias = min(cfg.bias_hi, max(cfg.bias_lo, o.bias if o.bias > 0 else 1.0))
    headroom = headroom_for(cfg, o.violation_rate)
    backlog_work = o.queued * o.avg_pred_work_s * bias          # core-seconds
    running_work = o.in_flight * o.avg_pred_work_s * bias * 0.5  # about half left
    cores = headroom * ((backlog_work + running_work) / (cfg.eff * cfg.drain_s)
                        + o.arrival_work_rate * bias / cfg.eff)
    target = math.ceil(cores / (cfg.vcpus * cfg.parallel_eff)) if cores > 0 else 0
    target = max(cfg.min_instances, min(cfg.max_instances, target))

    if target > o.current:
        return Decision(target, f"scale out {o.current}->{target}", cores, headroom, True)

    if target < o.current:
        if o.now - o.last_scale_out < cfg.scale_in_cooldown_s:
            return Decision(o.current, "hold: scale-in cooldown", cores, headroom)
        if o.queued > 0 or o.in_flight > o.current * cfg.vcpus:
            return Decision(o.current, "hold: work still queued", cores, headroom)
        step = max(1, int(o.current * cfg.scale_in_max_frac))
        new = max(target, o.current - step, cfg.idle_scale_in_floor, cfg.min_instances)
        return Decision(new, f"scale in {o.current}->{new}", cores, headroom)

    return Decision(o.current, "steady", cores, headroom)
