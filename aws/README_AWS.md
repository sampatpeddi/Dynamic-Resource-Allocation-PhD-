# Scaling EC2 with the four objectives (AWS version)

```
 your app ──> gateway.py ──> SQS queue ──> EC2 Auto Scaling Group (worker.py on each instance)
              Obj 2: analyze SQL, predict runtime            Obj 3: run query shard-parallel on
              Obj 1: pick k parallel workers                        the instance's vCPUs
                  │ PredictedWork metric                          │ SlaViolation, RuntimeRatio metrics
                  ▼                                               ▼
              CloudWatch  ◄───────────── scaler Lambda (every 1 min) ─────────────► set_desired_capacity
                                          Obj 4: scaler_core.decide()
```

| Objective | AWS piece | File |
|---|---|---|
| 2 SQL analyzer | `Gateway.submit()` predicts runtime from the SQL text | `gateway.py`, `../sql_analyzer.py` |
| 1 Resource allocator | `Gateway.submit()` picks k (1..vCPUs) = smallest that meets the SLA | `gateway.py`, `../allocator.py` |
| 3 Parallel execution | each EC2 worker runs the query over k processes and merges | `worker.py`, `../executor.py` |
| 4 Autoscaling | Lambda sizes the ASG from queue backlog + predicted arriving work, with SLA/runtime feedback | `scaler_core.py`, `scaler_lambda.py` |

## What was tested here (no AWS account was available)
* `python3 -m pytest tests` - 11 tests pass: scaling rules (cap, gradual scale-in, cooldown, feedback), the Lambda's
  metric reading with fake AWS clients, and the gateway + worker path on a real SQLite database.
* `python3 local_replay.py` - replays traffic on a simulated ASG (see results below).
* **Not tested:** the Terraform (not installed here; only brace balance checked), the real EC2 boot script,
  real SQS/CloudWatch calls, IAM permissions. Expect to fix small things on the first `terraform apply`.

## Deploy
Prerequisites: AWS CLI configured (`aws configure`), Terraform >= 1.5, Python 3 with numpy, pandas, scikit-learn, boto3.

```bash
cd aws && ./build.sh                       # packages Lambda + worker code
cd terraform && terraform init
terraform apply -var dry_run=true          # 1) first run: scaler only LOGS what it would do
```
1. Train the predictor on your database's runtimes (the script uses the bundled demo data; replace `measure()` with your query log):
   `cd .. && python3 train_model.py --out model.pkl`
2. Send test traffic: `export QUEUE_URL=$(cd terraform && terraform output -raw queue_url)` then
   `python3 loadgen.py --scenario bursty --minutes 15`
3. Open the CloudWatch dashboard (`terraform output dashboard`) and check the Lambda log: the decisions should look sensible.
4. Switch on real scaling: `terraform apply -var dry_run=false`. Repeat the load test and watch instances rise and fall.
5. Clean up so you stop paying: `terraform destroy`.

Your credentials need `sqs:SendMessage` and `cloudwatch:PutMetricData` for the gateway/load generator.

## Cost safety
* `max_instances` (default 6, a hard cap in the ASG itself) limits the bill. Default type `c5.xlarge` (4 vCPU).
  Check current prices for your region before raising it. Set `use_spot=true` to cut cost (the queue retries reclaimed work).
* An alarm fires when the scaler sits at the cap for 15 minutes (`alarm_email` to receive it).
* The Lambda runs once a minute, a negligible cost. Always `terraform destroy` after experiments.

## Replay results (simulated ASG: 4-vCPU instances, 120 s boot delay, 10 seeds, 20 min of traffic)
Baseline = AWS target tracking on CPU (60 %). Predictions are the true cost with 20 % noise (not a trained model).
SLA violations %, mean over seeds (instance-hours in brackets):

| alpha | Scenario | CPU target tracking | **This work** | Fixed 9 (peak-sized) |
|---|---|---|---|---|
| 0.15 | steady | 27.9 (2.70) | **23.4** (3.01) | 20.2 (3.00) |
| 0.15 | bursty | 31.5 (3.19) | **24.9** (3.02) | 20.6 (3.00) |
| 0.15 | peak | 25.6 (3.12) | **18.2** (3.25) | 22.8 (3.00) |
| 0.27 | steady | 28.2 (3.15) | 28.2 (3.12) | 20.2 (3.00) |
| 0.27 | bursty | 36.2 (3.26) | **27.9** (3.14) | 20.6 (3.00) |
| 0.27 | peak | 27.2 (3.20) | **23.0** (3.30) | 22.8 (3.00) |

What this does and does not show:
* This work has fewer SLA violations than CPU target tracking at similar instance-hours in 5 of 6 cases (tie in steady, alpha 0.27).
* **Its p95 latency is worse** than target tracking (e.g. bursty 137 s vs 110 s at alpha 0.15; peak 67 s vs 42 s),
  so the fewer violations come with a heavier tail.
* A peak-sized fixed group has fewer violations in steady and bursty traffic, and about the same or more in peak
  traffic (22.8 vs 18.2 and 23.0). It also uses about the same instance-hours here, so this synthetic traffic is not spiky
  enough to show a cost saving from autoscaling; that needs real traffic with long quiet periods.
* Violations stay around 20 % even for the best policy because of the simulator's SLA rule and the 120 s boot delay;
  a warm pool or pre-baked AMI (faster boot) would help far more than any scaling rule.
* This is a simulation with synthetic traffic. Repeat on your real traffic before drawing conclusions.

## Known limits
* The queue contains the SQL, so workers need access to the data. The bundled worker builds a demo SQLite dataset at boot;
  point `executor.py` at your real database (e.g. PostgreSQL read replicas) for production.
* Metric calls are one per query (fine for demos, batch them above a few queries per second).
* The predictor trained on the demo data only predicts the demo schema's queries.
* The earlier finding still applies: at high parallel overhead (alpha above about 0.2) the proposed allocator wastes capacity.
  Measure alpha on your real engine and tune `ResourceAllocator` accordingly.
