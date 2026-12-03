# Dynamic Resource Allocation for Query Processing in Cloud Computing

Runnable implementation of the four research objectives (Python, only numpy / pandas /
scikit-learn / scipy / matplotlib + the standard library's `sqlite3`).

```
Incoming SQL --> Obj 2: analyzer + predictor --> Obj 1: allocator --> Obj 3: parallel executor
                                                       ^                          |
                                  Obj 4: autoscaler + feedback  <-- observed runtime / SLA
```

| Objective | File | What it does |
|---|---|---|
| 2. SQL analysis & demand prediction | `sql_analyzer.py` | Dependency-free SQL parser; 16 structural features (joins, aggregates, sub-queries, predicates, estimated scanned rows, self-join ...); Random-Forest predictor of work (core-s) and memory (GB); `BiasCorrector` = online feedback |
| 1. Dynamic resource allocation | `allocator.py` | Smallest number of workers that meets the query's SLA slack, memory-aware (spill penalty), sub-linear speed-up model `k / (1 + alpha (k-1))` |
| 3. Parallel execution | `executor.py` | **Real** execution on SQLite: hash-partitioned shards, query rewrite (COUNT/SUM/MIN/MAX/AVG, GROUP BY, ORDER BY..LIMIT), process pool, result merge, safe serial fallback |
| 4. Autoscaling & optimisation | `autoscaler.py`, `policies.py`, `simulator.py` | Predictive autoscaler (sized from predicted queued + running work + arrival rate) with an SLA feedback controller, vs reactive threshold autoscaling and static clusters, in a cluster simulator with 15 s VM provisioning lag |
| glue | `workload.py`, `pipeline.py`, `run_*.py` | Workload generator, real end-to-end pipeline, experiment runners |

## Run

```bash
pip install numpy pandas scikit-learn scipy matplotlib pytest
python3 run_all.py          # everything, in order (~3.5 min): benchmark -> simulation -> real pipeline -> AWS replay
# or step by step:
python3 run_parallel_benchmark.py   # Obj 3: real SQLite benchmark, measures the parallel overhead alpha
python3 run_experiments.py          # Obj 1,2,4: predictor + 7 policies x 3 load scenarios x 10 seeds
python3 pipeline.py                 # real end-to-end pipeline on SQLite
cd aws && python3 -m pytest tests -q   # 16 tests; AWS deployment guide: aws/README_AWS.md
```
Outputs go to `results/`. **Run the benchmark on a machine with at least 2 CPU cores.** On 1 core parallel
speed-up cannot be measured (it shows alpha > 1); the benchmark then flags its estimate as not representative,
and the simulator ignores it and uses alpha = 0.15. Override with `DQP_ALPHA=0.3 python3 run_experiments.py`.

## Results (2-core machine, alpha = 0.27 measured, 10 seeds, 1200 s runs, cost in $ per run)

**Objective 2 - predictor** (4000 train / 1000 held-out synthetic queries): Random Forest work error 16 % MAPE
(R^2 0.89 on log runtime) vs 37 % for a hand-made complexity score; memory 26 %.

**Objective 3 - real parallel execution** (200k-row SQLite, 8 shards, k = 2): all 52 decomposable queries returned
results identical to serial. On heavy queries (serial >= 0.15 s) partitioning alone gave ~2.1x and parallelism another
~1.6x, giving alpha = 0.27. Light queries lose to the merge overhead, so the executor shards on one worker only
when predicted runtime >= 0.2 s ("sharded-serial" mode).

**Objectives 1 + 4 - cluster simulation**

| Scenario | Policy | SLA violations | p95 latency | Cost |
|---|---|---|---|---|
| steady | Reactive | 12.6 % | 31.1 s | 3.76 |
| | **Proposed** | **6.1 %** | **19.6 s** | 4.56 |
| | Static-Peak(36) | 20.2 % | 27.6 s | 4.32 |
| bursty | Reactive | 22.4 % | 56.0 s | 3.98 |
| | **Proposed** | **17.9 %** | **25.3 s** | 3.88 |
| | Static-Peak(36) | 20.6 % | 28.5 s | 4.32 |
| peak | Reactive | 10.1 % | 22.1 s | 4.17 |
| | **Proposed** | 7.8 % | 18.8 s | 4.41 |
| | Static-Peak(36) | 22.8 % | 27.2 s | 4.32 |

* Proposed vs Reactive violations: steady p < 0.001, bursty p = 0.022, **peak p = 0.27 (not significant)**.
* Proposed costs more than Reactive in steady (+21 %) and peak (+6 %) load, and about the same in bursty load.
* Ablations: no parallel execution -> violations 21.6 / 30.7 / 21.0 % (steady / bursty / peak), the largest drop of any
  component. No feedback -> 12.8 / 37.2 / 9.9 % but 15-22 % cheaper, so feedback is a cost/SLA trade-off.
  Oracle predictions -> 4.2 / 14.9 / 4.0 %, which is the headroom left for a better predictor.
* Sensitivity: the benefit shrinks as alpha grows. At alpha = 1.15 (parallelism useless) Proposed still beat Reactive
  in a 4-seed check (22-28 % vs 35-73 %) but no longer beats a peak-sized fixed cluster in steady/bursty load.

**Real pipeline** (80 queries on SQLite): the adaptive policy met 90 % of SLAs, always-serial 92.5 %: no measurable
advantage on this small, mostly sub-second workload (a 2-query difference). Sharded-serial ran on 3.75 % of queries;
on a 1-core test its gain on 3 queries was 0.97x, so **its benefit is shown by the benchmark but not confirmed end to end**.

## Limitations (read before quoting numbers in a thesis)
1. Cluster results come from a simulator with a synthetic workload; costs, the 15 s provisioning lag, the SLA rule
   (6 s + 0.5 x work) and the hidden work function are my assumptions, and the predictor is tested on the same
   generator, so its accuracy is optimistic. Validate on TPC-H/TPC-DS and public traces (Google/Alibaba/Azure).
2. The real execution layer is one machine with SQLite and 200k rows; processes stand in for cloud workers. alpha comes
   from ~10 heavy queries and moves between runs (0.19 - 0.27 on the same 2-core machine).
3. The baselines (fixed sizes, reactive thresholds, fixed 2 workers per query for Reactive) are my own choices.
4. Not implemented: multi-node deployment tested on real AWS, multi-tenant fairness, energy, spot pricing.

## Design fixes made during testing
* Feedback from short parallel runs treated fixed process overhead as extra work -> only long parallel runs and
  plain-serial runs update the predictor.
* The allocator now adds workers only while each one still gives a real speed-up (`useful_kmax`), and memory no
  longer forces extra workers. Before this, a measured alpha of 1.15 (1-CPU machine) collapsed Proposed to 97 % violations.
* Allocator minimum runtime is a parameter (`min_time`), so fast real queries are not marked infeasible.

## Next steps
Real workloads (TPC-H/DS + traces), a real multi-core/multi-node run (Spark SQL or PostgreSQL replicas on EC2/Kubernetes),
LSTM/XGBoost predictors, RL (PPO/DQN) or metaheuristic (PSO/GWO) allocators as extra baselines to beat.
