"""Local tests - no AWS account or boto3 needed (AWS clients are replaced by fakes)."""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]

import pytest

import scaler_core as sc
from scaler_core import Observation, ScalerConfig, decide, headroom_for

CFG = ScalerConfig(vcpus=4, min_instances=1, max_instances=10)


def obs(**kw):
    base = dict(now=10_000.0, current=2, queued=0, in_flight=0, avg_pred_work_s=1.0,
                arrival_work_rate=0.0, bias=1.0, violation_rate=None, last_scale_out=0.0)
    base.update(kw)
    return Observation(**base)


def test_idle_stays_at_minimum():
    d = decide(CFG, obs(current=1))
    assert d.desired == 1


def test_backlog_scales_out():
    d = decide(CFG, obs(current=1, queued=400, avg_pred_work_s=2.0))
    assert d.desired > 1 and d.scaled_out


def test_never_exceeds_hard_cap():
    d = decide(CFG, obs(current=1, queued=10**6, avg_pred_work_s=10.0))
    assert d.desired == CFG.max_instances


def test_arrival_rate_alone_triggers_scale_out():
    d = decide(CFG, obs(current=1, arrival_work_rate=20.0))   # 20 core-s/s arriving
    assert d.desired >= 6


def test_scale_in_respects_cooldown_and_queue():
    hold = decide(CFG, obs(current=8, last_scale_out=10_000 - 60))
    assert hold.desired == 8 and "cooldown" in hold.reason
    hold = decide(CFG, obs(current=8, queued=5, last_scale_out=0))
    assert hold.desired == 8 and "queued" in hold.reason


def test_scale_in_is_gradual():
    d = decide(CFG, obs(current=8, last_scale_out=0))
    assert d.desired == 6          # 25 % of 8 = 2 removed per run, never straight to 1


def test_feedback_raises_headroom_on_violations_and_bias_adds_capacity():
    assert headroom_for(CFG, 0.30) > headroom_for(CFG, 0.05) >= CFG.base_headroom
    assert headroom_for(CFG, 0.0) < CFG.base_headroom
    assert headroom_for(CFG, 0.99) <= CFG.max_headroom
    lo = decide(CFG, obs(current=1, queued=100, avg_pred_work_s=2.0, bias=1.0))
    hi = decide(CFG, obs(current=1, queued=100, avg_pred_work_s=2.0, bias=2.0))
    assert hi.cores_needed > lo.cores_needed          # runtimes 2x the prediction -> more capacity


def test_bias_is_clamped():
    a = decide(CFG, obs(current=1, queued=100, bias=1000.0))
    b = decide(CFG, obs(current=1, queued=100, bias=CFG.bias_hi))
    assert a.cores_needed == pytest.approx(b.cores_needed)


# ------------------------------------------------------------ Lambda with fake AWS clients
class FakeSQS:
    def get_queue_attributes(self, **k):
        return {"Attributes": {"ApproximateNumberOfMessages": "120",
                               "ApproximateNumberOfMessagesNotVisible": "4"}}


class FakeASG:
    def __init__(self): self.calls = []
    def describe_auto_scaling_groups(self, **k):
        return {"AutoScalingGroups": [{"DesiredCapacity": 2}]}
    def set_desired_capacity(self, **k): self.calls.append(k)


class FakeCW:
    def get_metric_statistics(self, **k):
        n = k["MetricName"]
        if n == "PredictedWork":
            s = {"Sum": 600.0, "SampleCount": 300.0}
            return {"Datapoints": [{st: s[st] for st in k["Statistics"]}]}
        if n == "RuntimeRatio": return {"Datapoints": [{"Average": 1.4}]}
        if n == "SlaViolation": return {"Datapoints": [{"Average": 0.12}]}
        return {"Datapoints": []}


class FakeSSM:
    def get_parameter(self, **k): raise KeyError("none yet")


def test_lambda_observe_reads_traffic_and_feedback(monkeypatch):
    monkeypatch.setenv("QUEUE_URL", "q"); monkeypatch.setenv("ASG_NAME", "g"); monkeypatch.setenv("SSM_PREFIX", "/dqp")
    import scaler_lambda as sl
    o = sl.observe(FakeSQS(), FakeCW(), FakeASG(), FakeSSM(), time.time())
    assert (o.queued, o.in_flight, o.current) == (120, 4, 2)
    assert o.avg_pred_work_s == pytest.approx(2.0)        # 600 / 300
    assert o.arrival_work_rate == pytest.approx(2.0)      # 600 / 300 s
    assert o.bias == pytest.approx(1.4) and o.violation_rate == pytest.approx(0.12)
    d = decide(sl._cfg(), o)
    assert d.desired > 2                                   # backlog + violations -> scale out


# ------------------------------------------------------------ gateway + worker end to end (local)
@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    from executor import ParallelExecutor, build_databases
    from sql_analyzer import DemandPredictor
    from train_model import measure
    db = str(tmp_path_factory.mktemp("db"))
    build_databases(db, 60_000, 8)
    ex = ParallelExecutor(db, 8)
    sqls, secs = measure(ex, 80)
    cat = {"orders": 60_000, "customers": 6_000, "items": 600}
    pred = DemandPredictor(catalog=cat).fit(sqls, secs); pred.rf_work.n_jobs = 1
    model = os.path.join(db, "model.pkl"); pickle.dump(pred, open(model, "wb"))
    yield ex, model
    ex.close()


class RecSQS:
    def __init__(self): self.sent = []
    def send_message(self, **k): self.sent.append(json.loads(k["MessageBody"]))


class RecCW:
    def __init__(self): self.data = []
    def put_metric_data(self, **k): self.data += k["MetricData"]


def test_gateway_predicts_allocates_and_enqueues(stack):
    ex, model = stack
    from gateway import Gateway
    sqs, cw = RecSQS(), RecCW()
    g = Gateway("q", model, vcpus=4, sqs=sqs, cloudwatch=cw)
    sql = "SELECT o.region AS region, SUM(o.price * o.qty) AS revenue FROM orders o GROUP BY o.region"
    m = g.submit(sql, sla_s=5.0)
    assert sqs.sent[0]["sql"] == sql and 1 <= m["k"] <= 4 and m["pred_work"] > 0
    assert cw.data[0]["MetricName"] == "PredictedWork"
    tight = g.submit(sql, sla_s=1e-4)                       # impossible deadline is reported, and
    assert tight["feasible"] is False                        # no workers are wasted on a query already at its floor


def test_worker_runs_query_and_reports_feedback(stack):
    ex, _ = stack
    import worker
    sql = "SELECT o.region AS region, COUNT(*) AS n FROM orders o GROUP BY o.region"
    msg = dict(sql=sql, k=2, arrival=time.time() - 0.5, sla_s=10.0, raw_pred=0.02)
    out = worker.process(msg, ex)
    assert out["mode"] == "parallel" and out["rows"] == 6 and out["violation"] == 0.0
    assert out["latency"] >= 0.5 and out["ratio"] > 0
    late = worker.process(dict(msg, arrival=time.time() - 30), ex)
    assert late["violation"] == 1.0                         # waited 30 s in the queue > 10 s SLA
