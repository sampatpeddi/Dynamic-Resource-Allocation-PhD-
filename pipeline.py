"""End-to-end *real* pipeline on SQLite:

    SQL -> analyzer/predictor (Obj 2) -> allocator (Obj 1) -> parallel executor (Obj 3)
        -> observed runtime -> feedback into the predictor (closed loop)

Run as a script for a demo that calibrates the predictor on measured runtimes
and compares three strategies on the same SLA-tagged queries:
  always-serial | always-parallel(k) | adaptive (this work).
Capacity actually used is reported as core-seconds (k x latency).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from allocator import ResourceAllocator, speedup
from executor import ParallelExecutor, build_databases, decompose
from sql_analyzer import DemandPredictor
from workload import gen_spec, spec_to_sql

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data")
N_ORDERS, N_SHARDS = 200_000, 8
REAL_CATALOG = {"orders": N_ORDERS, "customers": N_ORDERS // 10, "items": N_ORDERS // 100}


class QueryProcessor:
    def __init__(self, executor, predictor, allocator, partition_gain: float = 1.0):
        self.ex, self.pred, self.alloc = executor, predictor, allocator
        self.gain = partition_gain

    def submit(self, sql: str, sla: float) -> dict:
        t0 = time.perf_counter()
        pw, _, raw = self.pred.predict(sql)                   # Objective 2
        # Heavy, splittable queries run faster on the shards even on one worker
        # (measured partition gain), so plan with the reduced work estimate.
        eff = pw / self.gain if (self.gain > 1 and pw >= self.ex.SHARD_MIN_SECONDS
                                 and decompose(sql) is not None) else pw
        a = self.alloc.required(eff, 0.0, sla)                # Objective 1
        t1 = time.perf_counter()
        df, info = self.ex.execute(sql, a.k, predicted_serial_s=pw)   # Objective 3
        lat = time.perf_counter() - t0
        # feedback: serial-equivalent runtime actually observed.  Short parallel
        # runs are dominated by fixed process/merge overhead, which would be
        # mistaken for extra work (and push more queries to parallel: a
        # positive-feedback trap), so only learn from serial runs or from
        # parallel runs long enough for the overhead to be negligible.
        # (sharded-serial runs are faster than plain serial, so they must not feed the
        #  predictor, which models plain-serial runtime: that would bias it downwards)
        if info["mode"] == "serial":
            self.pred.observe(raw, info["seconds"])
        elif info["seconds"] >= 0.1:
            self.pred.observe(raw, info["seconds"] * speedup(info["k"], self.alloc.alpha))
        return dict(pred_serial_s=pw, k=info["k"], mode=info["mode"], planning_s=t1 - t0,
                    exec_s=info["seconds"], latency_s=lat, sla_s=sla, met=lat <= sla,
                    bias=self.pred.bias.factor, rows=len(df))


def main(n_train=400, n_test=80, k_par=2):
    build_databases(DB, N_ORDERS, N_SHARDS)
    ex = ParallelExecutor(DB, N_SHARDS)
    summ_path = os.path.join(HERE, "results", "parallel_summary.json")
    alpha, gain = float(os.environ.get("DQP_ALPHA", 0.19)), 1.0
    if os.path.exists(summ_path) and "DQP_ALPHA" not in os.environ:
        j = json.load(open(summ_path))
        alpha = j.get("estimated_alpha") or alpha     # real pipeline: this machine's own overhead
        gain = min(3.0, max(1.0, j.get("median_partition_speedup_heavy") or 1.0))
    rng = np.random.default_rng(7)

    def measure(n):
        out = []
        for _ in range(n):
            sql = spec_to_sql(gen_spec(rng))
            ex.serial(sql)                                    # warm the page cache
            t = time.perf_counter(); ex.serial(sql); out.append((sql, time.perf_counter() - t))
        return out

    print("calibrating predictor on measured runtimes ...", flush=True)
    train, test = measure(n_train), measure(n_test)
    pred = DemandPredictor(catalog=REAL_CATALOG).fit([s for s, _ in train], [max(t, 1e-3) for _, t in train])
    pred.rf_work.n_jobs = 1                                   # cheap single-query inference
    pw, _ = pred.predict_batch([s for s, _ in test])
    actual = np.array([t for _, t in test])
    mape = float(np.mean(np.abs(actual - pw) / np.maximum(actual, 1e-3)) * 100)
    print(f"predictor on real runtimes: held-out MAPE = {mape:.1f}%  (n={n_test})")

    proc = QueryProcessor(ex, pred, ResourceAllocator(kmax=k_par, alpha=alpha, margin=1.2, min_time=0.002),
                          partition_gain=gain)
    factors = rng.choice([0.6, 1.0, 1.5, 3.0], size=n_test)
    rows = []
    for (sql, t_ser), f in zip(test, factors):
        sla = f * t_ser + 0.05
        r = proc.submit(sql, sla)                             # adaptive
        t = time.perf_counter(); ex.execute(sql, 1); lat_s = time.perf_counter() - t
        t = time.perf_counter(); ex.execute(sql, k_par); lat_p = time.perf_counter() - t
        r.update(sla_factor=f, decomposable=decompose(sql) is not None,
                 serial_latency_s=lat_s, parallel_latency_s=lat_p, sql=sql)
        rows.append(r)
    ex.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results", "pipeline_demo.csv"), index=False)
    cs_adapt = float((df.k * df.latency_s).sum())
    summary = dict(
        n_queries=len(df), predictor_heldout_MAPE_pct=mape, partition_gain_used=gain, alpha_used=alpha, k_parallel=k_par,
        adaptive=dict(sla_met_pct=100 * float(df.met.mean()), core_seconds=cs_adapt,
                      parallel_share_pct=100 * float((df.k > 1).mean()),
                      sharded_serial_share_pct=100 * float((df["mode"] == "sharded-serial").mean())),
        always_serial=dict(sla_met_pct=100 * float((df.serial_latency_s <= df.sla_s).mean()),
                           core_seconds=float(df.serial_latency_s.sum())),
        always_parallel=dict(sla_met_pct=100 * float((df.parallel_latency_s <= df.sla_s).mean()),
                             core_seconds=float((k_par * df.parallel_latency_s).sum())),
        final_feedback_bias=float(df.bias.iloc[-1]),
        mean_planning_overhead_ms=1000 * float(df.planning_s.mean()),
    )
    json.dump(summary, open(os.path.join(HERE, "results", "pipeline_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
