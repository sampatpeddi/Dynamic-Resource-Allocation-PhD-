"""Objective 3 - the process that runs on every EC2 instance of the ASG.

Polls SQS, runs each query with the k parallel workers chosen by the gateway
(shard-parallel on the instance's vCPUs), then publishes the feedback metrics
the scaler uses:  SlaViolation (0/1), RuntimeRatio (observed/predicted),
QueryLatency.  Replace DB_DIR / the executor with your real database client if
you do not use the bundled SQLite demo data.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time

from allocator import speedup
from executor import ParallelExecutor, build_databases

ALPHA = float(os.environ.get("ALPHA", 0.27))
NS =os.environ.get("METRIC_NAMESPACE", "DQP")
QUEUE_URL = os.environ.get("QUEUE_URL", "")
DB_DIR = os.environ.get("DB_DIR", "/opt/dqp/data")
N_ORDERS = int(os.environ.get("N_ORDERS", 200_000))
N_SHARDS = 8
_stop = False


def _term(*_):
    global _stop
    _stop = True          # finish the current query, then exit (ASG scale-in / spot)


def process(msg: dict, ex, now=time.time) -> dict:
    """Run one query message; returns the metrics to publish."""
    t0 = now()
    df, info = ex.execute(msg["sql"], int(msg.get("k", 1)), predicted_serial_s=msg.get("pred_work"))
    done = now()
    latency = done - msg["arrival"]
    # runtime this query would have needed on one worker (same model as the allocator)
    serial_equiv = info["seconds"] * (speedup(info["k"], ALPHA) if info["k"] > 1 else 1.0)
    # sharded-serial is faster than plain serial: do not let it distort the feedback ratio
    ratio = serial_equiv / max(msg["raw_pred"], 1e-3) if info["mode"] != "sharded-serial" else 1.0
    return dict(latency=latency, violation=float(latency > msg["sla_s"]),
                ratio=ratio, exec_s=done - t0, rows=len(df), mode=info["mode"])


def publish(cw, m: dict) -> None:
    cw.put_metric_data(Namespace=NS, MetricData=[
        dict(MetricName="QueryLatency", Value=m["latency"], Unit="Seconds"),
        dict(MetricName="SlaViolation", Value=m["violation"]),
        dict(MetricName="RuntimeRatio", Value=min(max(m["ratio"], 0.01), 100.0))])


def main():
    import boto3
    sqs, cw = boto3.client("sqs"), boto3.client("cloudwatch")
    signal.signal(signal.SIGTERM, _term)
    build_databases(DB_DIR, N_ORDERS, N_SHARDS)
    ex = ParallelExecutor(DB_DIR, N_SHARDS)
    print("worker ready", flush=True)
    while not _stop:
        r = sqs.receive_message(QueueUrl=QUEUE_URL, MaxNumberOfMessages=1,
                                WaitTimeSeconds=10, VisibilityTimeout=300)
        for m in r.get("Messages", []):
            try:
                out = process(json.loads(m["Body"]), ex)
                publish(cw, out)
                sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=m["ReceiptHandle"])
                print(json.dumps(out), flush=True)
            except Exception as e:                      # leave message for retry / DLQ
                print("error:", repr(e), file=sys.stderr, flush=True)
    ex.close()


if __name__ == "__main__":
    main()
