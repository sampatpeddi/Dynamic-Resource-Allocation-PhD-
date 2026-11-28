"""AWS Lambda entry point: runs every minute (EventBridge), reads traffic and
load, calls scaler_core.decide(), then sets the ASG desired capacity.

Environment variables (set by Terraform): ASG_NAME, QUEUE_URL, SSM_PREFIX,
VCPUS, MIN_INSTANCES, MAX_INSTANCES, METRIC_NAMESPACE.
DRY_RUN=1 logs the decision without changing the ASG.
"""
from __future__ import annotations

import json
import os
import time

from scaler_core import Observation, ScalerConfig, decide

NS = os.environ.get("METRIC_NAMESPACE", "DQP")
WINDOW_S = 300


def _cfg() -> ScalerConfig:
    return ScalerConfig(
        vcpus=int(os.environ.get("VCPUS", 4)),
        min_instances=int(os.environ.get("MIN_INSTANCES", 1)),
        max_instances=int(os.environ.get("MAX_INSTANCES", 10)),
    )


def _metric(cw, name, stat, now, period=WINDOW_S):
    """Aggregate one custom metric over the last WINDOW_S seconds."""
    from datetime import datetime, timedelta, timezone
    end = datetime.fromtimestamp(now, timezone.utc)
    r = cw.get_metric_statistics(
        Namespace=NS, MetricName=name, StartTime=end - timedelta(seconds=WINDOW_S),
        EndTime=end, Period=period, Statistics=[stat])
    pts = r.get("Datapoints", [])
    if not pts:
        return None
    if stat == "Sum":
        return sum(p["Sum"] for p in pts)
    if stat == "SampleCount":
        return sum(p["SampleCount"] for p in pts)
    return sum(p[stat] for p in pts) / len(pts)


def observe(sqs, cw, asg, ssm, now: float) -> Observation:
    q = sqs.get_queue_attributes(
        QueueUrl=os.environ["QUEUE_URL"],
        AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"])["Attributes"]
    g = asg.describe_auto_scaling_groups(
        AutoScalingGroupNames=[os.environ["ASG_NAME"]])["AutoScalingGroups"][0]
    current = int(g["DesiredCapacity"])

    work_sum = _metric(cw, "PredictedWork", "Sum", now) or 0.0     # core-seconds
    n_arrived = _metric(cw, "PredictedWork", "SampleCount", now) or 0.0
    ratio = _metric(cw, "RuntimeRatio", "Average", now)            # observed/predicted
    viol = _metric(cw, "SlaViolation", "Average", now)             # 0..1
    try:
        last_out = float(ssm.get_parameter(Name=os.environ["SSM_PREFIX"] + "/last_scale_out")["Parameter"]["Value"])
    except Exception:
        last_out = 0.0
    return Observation(
        now=now, current=current, queued=int(q["ApproximateNumberOfMessages"]),
        in_flight=int(q["ApproximateNumberOfMessagesNotVisible"]),
        avg_pred_work_s=(work_sum / n_arrived) if n_arrived else 1.0,
        arrival_work_rate=work_sum / WINDOW_S, bias=ratio or 1.0,
        violation_rate=viol, last_scale_out=last_out)


def handler(event, context):
    import boto3                                   # imported lazily: not needed for tests
    sqs, cw = boto3.client("sqs"), boto3.client("cloudwatch")
    asg, ssm = boto3.client("autoscaling"), boto3.client("ssm")
    now = time.time()
    cfg, obs = _cfg(), observe(sqs, cw, asg, ssm, now)
    d = decide(cfg, obs)
    print(json.dumps(dict(obs=obs.__dict__, decision=d.__dict__)))

    cw.put_metric_data(Namespace=NS, MetricData=[
        dict(MetricName="DesiredInstances", Value=d.desired),
        dict(MetricName="CoresNeeded", Value=d.cores_needed),
        dict(MetricName="Headroom", Value=d.headroom)])
    if d.desired != obs.current and os.environ.get("DRY_RUN") != "1":
        asg.set_desired_capacity(AutoScalingGroupName=os.environ["ASG_NAME"],
                                 DesiredCapacity=d.desired, HonorCooldown=False)
        if d.scaled_out:
            ssm.put_parameter(Name=os.environ["SSM_PREFIX"] + "/last_scale_out",
                              Value=str(now), Type="String", Overwrite=True)
    return dict(desired=d.desired, reason=d.reason)
