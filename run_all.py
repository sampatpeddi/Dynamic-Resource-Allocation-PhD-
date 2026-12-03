"""Run the whole project in order and print a short summary.

    python3 run_all.py            # about 3 minutes
Steps: (1) real parallel benchmark -> alpha, (2) cluster simulation (Obj 1,2,4),
(3) real end-to-end pipeline (Obj 1,2,3), (4) AWS-logic tests + EC2 replay (Obj 4).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [("1/4 parallel benchmark (Objective 3)", ["run_parallel_benchmark.py"], HERE),
         ("2/4 cluster simulation (Objectives 1, 2, 4)", ["run_experiments.py"], HERE),
         ("3/4 real pipeline on SQLite (Objectives 1, 2, 3)", ["pipeline.py"], HERE),
         ("4/4 AWS scaling replay (Objective 4)", ["local_replay.py"], os.path.join(HERE, "aws"))]
for title, cmd, cwd in STEPS:
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70, flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=cwd)
    if r.returncode:
        sys.exit(f"step failed: {title}")
res = os.path.join(HERE, "results")
print("\nDone. Files in results/:", ", ".join(sorted(os.listdir(res))))
print("Real pipeline:", json.dumps(json.load(open(os.path.join(res, "pipeline_summary.json"))), indent=1))
