"""Objectives 2 + 1 at the front door.

submit(sql, sla_s):
  1. analyze the SQL and predict its serial runtime        (Objective 2)
  2. choose k = number of parallel workers on one instance (Objective 1)
  3. enqueue the query in SQS with its prediction, k and deadline
  4. publish PredictedWork to CloudWatch so the scaler can see incoming load

Run your application's query path through Gateway.submit() instead of calling
the database directly.
"""
from __future__ import annotations

import json
import os
import pickle
import time
import uuid

from allocator import ResourceAllocator


class Gateway:
    def __init__(self, queue_url: str, model_path: str = "model.pkl", vcpus: int = 4,
                 alpha: float = 0.27, namespace: str = "DQP", region: str | None = None,
                 sqs=None, cloudwatch=None):
        if sqs is None or cloudwatch is None:
            import boto3
            sqs = sqs or boto3.client("sqs", region_name=region)
            cloudwatch = cloudwatch or boto3.client("cloudwatch", region_name=region)
        self.sqs, self.cw, self.queue_url, self.ns = sqs, cloudwatch, queue_url, namespace
        with open(model_path, "rb") as f:
            self.predictor = pickle.load(f)
        # min_time ~ 5 ms: fixed cost of dispatching a query to a worker
        self.alloc = ResourceAllocator(kmax=vcpus, alpha=alpha, margin=1.2, min_time=0.005)

    def submit(self, sql: str, sla_s: float) -> dict:
        pred, _, raw = self.predictor.predict(sql)                    # Objective 2
        plan = self.alloc.required(pred, 0.0, max(sla_s, 1e-3))       # Objective 1
        msg = dict(id=str(uuid.uuid4()), sql=sql, sla_s=sla_s, arrival=time.time(),
                   pred_work=pred, raw_pred=raw, k=plan.k, feasible=plan.feasible)
        self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=json.dumps(msg))
        self.cw.put_metric_data(Namespace=self.ns, MetricData=[
            dict(MetricName="PredictedWork", Value=pred, Unit="Seconds")])
        return msg


if __name__ == "__main__":
    import sys
    g = Gateway(os.environ["QUEUE_URL"], os.environ.get("MODEL_PATH", "model.pkl"))
    print(g.submit(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5.0))
