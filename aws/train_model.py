"""Train the Objective-2 predictor on *measured* runtimes of the real database
and save model.pkl (upload it to the S3 bucket Terraform creates).

    python3 train_model.py --db-dir /opt/dqp/data --n 400 --out model.pkl

For your own database, replace measure() with the runtimes from your query log.
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np

from executor import ParallelExecutor, build_databases
from sql_analyzer import DemandPredictor
from workload import gen_spec, spec_to_sql


def measure(ex, n, seed=0):
    rng = np.random.default_rng(seed)
    sqls, secs = [], []
    for _ in range(n):
        sql = spec_to_sql(gen_spec(rng))
        ex.serial(sql)                                   # warm cache
        t = time.perf_counter(); ex.serial(sql); secs.append(max(time.perf_counter() - t, 1e-3))
        sqls.append(sql)
    return sqls, secs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default="data"); ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--n-orders", type=int, default=200_000); ap.add_argument("--out", default="model.pkl")
    a = ap.parse_args()
    build_databases(a.db_dir, a.n_orders, 8)
    ex = ParallelExecutor(a.db_dir, 8)
    sqls, secs = measure(ex, a.n)
    cat = {"orders": a.n_orders, "customers": a.n_orders // 10, "items": a.n_orders // 100}
    pred = DemandPredictor(catalog=cat).fit(sqls, secs)
    pred.rf_work.n_jobs = 1
    pickle.dump(pred, open(a.out, "wb"))
    print(f"saved {a.out}: trained on {len(sqls)} measured queries")
