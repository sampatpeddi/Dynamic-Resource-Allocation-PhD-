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
python3 run_parallel_benchmark.py   # Obj 3: real SQLite benchmark; measures parallel overhead alpha (~25 s)
python3 run_experiments.py          # Obj 1,2,4: predictor + 7 policies x 3 load scenarios x 10 seeds (~70 s)
python3 pipeline.py                 # end-to-end real pipeline on SQLite (~40 s)
```
Outputs go to `results/` (CSV/JSON tables and figures). Run the benchmark first: the simulator
reads the measured `alpha` from `results/parallel_summary.json` (falls back to 0.08).

## Results (this machine: 2 CPU cores)

**Objective 2 - predictor** (4000 train / 1000 held-out synthetic queries)

| Model | Work MAPE | R^2 (log) |
|---|---|---|
| Random Forest on 16 features | 16.0 % | 0.89 |
| Linear model on hand-made complexity score | 37.1 % | 0.23 |

Memory MAPE 26 %. Most important features: self-join, number of predicates, scanned rows.

**Objective 3 - real parallel execution** (200k-row SQLite, 8 shards, k = 2 processes)
* 52 / 60 generated queries were decomposable; **all 52 returned results identical to serial execution**
  (the other 8 are detected as non-decomposable and run serially; their correctness is trivially
  that of SQLite itself).
* On heavy queries the total speed-up was ~3.1x, of which ~2.0x comes from *partitioning* (smaller
  scans/joins per shard) and ~1.68x from *parallelism* on 2 cores. The latter gives the overhead constant
  **alpha = 0.19**, used by the allocator and simulator.

**Objectives 1 + 4 - cluster simulation** (means over 10 seeds, 1200 s runs, cost in $ per run)

| Scenario | Policy | SLA violations | p95 latency | Cost | Utilization |
|---|---|---|---|---|---|
| steady | Static-16 | 55.0 % | 108.6 s | 1.92 | 84 % |
| | Static-Peak(36) | 20.2 % | 27.6 s | 4.32 | 39 % |
| | Reactive | 10.5 % | 26.9 s | 3.51 | 54 % |
| | **Proposed** | **5.7 %** | **18.9 s** | 4.66 | 44 % |
| bursty | Static-Peak(36) | 20.6 % | 28.5 s | 4.32 | 36 % |
| | Reactive | 23.6 % | 52.7 s | 3.73 | 45 % |
| | **Proposed** | 23.0 % | **26.6 s** | 3.90 | 53 % |
| peak | Static-Peak(36) | 22.8 % | 27.2 s | 4.32 | 51 % |
| | Reactive | 10.0 % | 22.7 s | 4.07 | 60 % |
| | **Proposed** | **6.2 %** | **17.6 s** | 4.42 | 60 % |

Full tables: `results/summary_means.csv`, `results/summary.csv`, paired t-tests in `results/significance.csv`.

What the data supports:
* Proposed has fewer SLA violations than Reactive in steady (p < 0.001) and peak load (p = 0.055,
  borderline), and a much lower p95 latency in all three scenarios.
* **In the bursty scenario the SLA-violation difference vs Reactive and vs Static-Peak is not
  significant** (p = 0.72 and 0.22): 4x bursts combined with a 15 s VM start-up lag cause violations
  no policy can avoid. The gain there is tail latency (p95 26.6 s vs 52.7 s) and 10 % lower cost
  than Static-Peak.
* **Proposed is not cheaper than Reactive** (+5 % to +33 % cost). It buys lower violations and latency with
  more capacity. Versus an always-on peak-sized cluster it costs about the same or less while
  violating far fewer SLAs.
* Ablations: removing parallel execution raises violations ~3.5x in steady/peak load (21.6 % vs 5.7 %,
  20.9 % vs 6.2 %) and 1.3x in bursty load (30.4 % vs 23.0 %), so parallel execution (Objective 3) is the
  largest single contributor. Removing feedback raises violations 1.6-2x but is 11-19 % cheaper, so
  feedback is a cost/SLA trade-off, not a free win. An oracle predictor would cut violations further
  (2.4-2.9 % in steady/peak, 19.9 % in bursty), which quantifies the value of better prediction.

**End-to-end real pipeline** (`pipeline.py`, 40 SLA-tagged sub-second queries on SQLite)

| Strategy | SLA met | Capacity used (core-s) |
|---|---|---|
| Always serial | 90.0 % | 2.86 |
| Always parallel (k=2) | 97.5 % | 4.76 |
| **Adaptive (this work)** | 95.0 % | 3.47 (parallel for only 10 % of queries) |

## Limitations (please read before quoting numbers in a thesis)
1. **The cluster results are from a simulator with a synthetic workload.** Costs, the 15 s provisioning
   lag, the SLA rule (6 s + 0.5 x work) and the hidden work function are my assumptions. The predictor
   is trained and tested on the same generator, so its accuracy is optimistic. Validate on TPC-H/TPC-DS
   and public traces (Google/Alibaba/Azure) before claiming real-world gains.
2. **The real execution layer is one machine, 2 cores, SQLite, 200k rows**, with processes standing in for
   cloud workers. `alpha` was estimated from only 8 heavy queries and is extrapolated to k up to 8.
   The real-pipeline demo has 40 queries and its predictor has ~50 % MAPE on sub-second runtimes.
3. The static baselines (16 and 36 workers) and the reactive thresholds are my own choices; results depend on them.
4. Not implemented: real multi-node cloud deployment (Kubernetes/Spark), multi-tenant fairness, energy, spot pricing.

## Two bugs found and fixed while testing (kept here so you know the design choices)
* Feedback from short parallel runs treated fixed process overhead as extra work, inflating predictions and
  triggering more parallel runs. Now only serial runs, or parallel runs >= 0.1 s, update the bias.
* The allocator carried a 0.5 s minimum runtime from the simulator, making every sub-second real query look
  infeasible. The floor is now a parameter (`min_time`).

## Suggested next steps for the thesis
Replace the synthetic generator with TPC-H/TPC-DS plans and real traces; run the executor on Spark SQL or
Presto on Kubernetes with Prometheus metrics; replace the Random Forest by LSTM/XGBoost and the heuristic
allocator by PPO/DQN or a metaheuristic (PSO/GWO), keeping this code as the baseline to beat.
