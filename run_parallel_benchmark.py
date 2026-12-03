"""Objective 3 benchmark: serial vs shard-parallel execution on real SQLite data.

Checks (a) the parallel result equals the serial result and (b) the speed-up.
Speed-up is split into two effects:
  * partition effect : full-DB serial  vs  same shard queries run one after another
  * parallel effect  : shard queries run one after another vs  k worker processes
The parallel effect gives the overhead constant `alpha` of the model
speedup(k) = k / (1 + alpha (k - 1)) used by the allocator and simulator.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from executor import ParallelExecutor, build_databases, decompose, same_result
from workload import gen_spec, spec_to_sql

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data")
N_ORDERS, N_SHARDS = 200_000, 8


def ncpu() -> int:
    """CPUs this process may really use (respects taskset / container limits)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def best_of(fn, n=2):
    best, res = 1e9, None
    for _ in range(n):
        t = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t)
    return res, best


def verify(ex, sql, plan, ref, par, k):
    """Exact comparison; for ORDER BY .. LIMIT queries ties may be broken
    differently, so compare the unlimited result and the ordered key values."""
    if plan.limit is None:
        return same_result(ref, par)
    base = sql.split(" ORDER BY ")[0]
    full_ok = same_result(ex.serial(base), ex.execute(base, k)[0])
    keys_ok = all(np.allclose(ref[n].astype(float).values, par[n].astype(float).values)
                  for n, _ in plan.order)
    return full_ok and keys_ok and len(ref) == len(par)


def main(n_queries=60, k=2):
    t0 = time.time()
    build_databases(DB, N_ORDERS, N_SHARDS)
    print(f"databases ready ({time.time() - t0:.1f}s), cpu cores = {ncpu()}")
    ex = ParallelExecutor(DB, N_SHARDS)
    rng = np.random.default_rng(123)
    rows, bad = [], 0
    for qi in range(n_queries):
        sql = spec_to_sql(gen_spec(rng))
        plan = decompose(sql)
        ref, t_serial = best_of(lambda: ex.serial(sql))
        row = dict(q=qi, decomposable=plan is not None, serial_s=t_serial, sql=sql)
        if plan is not None:
            _, t_shard = best_of(lambda: ex.sharded_serial(sql))
            (par, _), t_par = best_of(lambda: ex.execute(sql, k))
            ok = verify(ex, sql, plan, ref, par, k)
            bad += (not ok)
            row.update(sharded_serial_s=t_shard, parallel_s=t_par, correct=ok,
                       partition_speedup=t_serial / t_shard,
                       parallel_speedup=t_shard / t_par,
                       total_speedup=t_serial / t_par)
        rows.append(row)
    ex.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results", "parallel_benchmark.csv"), index=False)

    dec = df[df.decomposable]
    heavy = dec[dec.serial_s >= 0.15]
    med = lambda d, c: float(np.median(d[c])) if len(d) else None
    s_par = med(heavy, "parallel_speedup")
    summary = dict(
        cpu_cores=ncpu(), k=k, n_queries=len(df),
        n_decomposable=int(df.decomposable.sum()), n_incorrect=int(bad),
        n_heavy_queries=len(heavy),
        median_partition_speedup_heavy=med(heavy, "partition_speedup"),
        median_parallel_speedup_heavy=s_par,
        median_total_speedup_heavy=med(heavy, "total_speedup"),
        median_total_speedup_all_decomposable=med(dec, "total_speedup"),
        estimated_alpha=(max(0.0, k / s_par - 1) / (k - 1)) if s_par else None,
    )
    summary["representative"] = bool(ncpu() >= k)
    json.dump(summary, open(os.path.join(HERE, "results", "parallel_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if not summary["representative"]:
        print(f"\nWARNING: this machine has {ncpu()} CPU core(s) but the test uses k={k} processes.\n"
              "Parallel speed-up cannot be measured here, so estimated_alpha is NOT representative of a\n"
              "real cluster. The simulator will ignore it and use alpha=0.15 (override with DQP_ALPHA).\n"
              "Re-run this benchmark on a machine with >= 2 vCPUs (e.g. EC2 c5.xlarge).")


if __name__ == "__main__":
    main()
