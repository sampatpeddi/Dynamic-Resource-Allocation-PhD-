"""Train the predictor, simulate all policies on all scenarios, write results."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policies import ProposedPolicy, ReactivePolicy, StaticPolicy
from simulator import Simulator
from sql_analyzer import FEATURES, DemandPredictor, complexity_score, extract_features
from workload import SCENARIOS, generate_queries, history_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = range(10)
HORIZON = 1200.0


def measured_alpha(default=0.15):
    """Parallel-overhead constant: DQP_ALPHA env var > measured (if representative) > default."""
    if os.environ.get("DQP_ALPHA"):
        return float(os.environ["DQP_ALPHA"])
    path = os.path.join(OUT, "parallel_summary.json")
    if os.path.exists(path):
        j = json.load(open(path))
        if j.get("representative", True) and j.get("estimated_alpha"):
            return j["estimated_alpha"]
        print(f"(measured alpha ignored: benchmark ran on {j.get('cpu_cores')} CPU core(s); using {default})")
    return default


ALPHA = measured_alpha()


def make_policies():
    return {
        "Static-16": StaticPolicy(16),
        "Static-Peak(36)": StaticPolicy(36),
        "Reactive": ReactivePolicy(),
        "Proposed-NoParallel": ProposedPolicy(parallel=False),
        "Proposed-NoFeedback": ProposedPolicy(feedback=False),
        "Proposed": ProposedPolicy(),
        "Proposed-Oracle": ProposedPolicy(oracle=True),
    }


def train_predictor():
    sqls, work, mem = history_dataset(4000, seed=1)
    test_sqls, tw, tm = history_dataset(1000, seed=2)
    pred = DemandPredictor().fit(sqls, work, mem)
    pw, pm = pred.predict_batch(test_sqls)
    mape = lambda a, p: float(np.mean(np.abs(a - p) / a) * 100)
    r2 = lambda a, p: float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2))
    # baseline: linear regression on the hand-made complexity score
    sc = lambda ss: np.array([[complexity_score(extract_features(s))] for s in ss])
    lin = LinearRegression().fit(sc(sqls), np.log(work))
    lw = np.exp(lin.predict(sc(test_sqls)))
    metrics = {
        "random_forest": {"work_MAPE_%": mape(tw, pw), "work_R2_log": r2(np.log(tw), np.log(pw)),
                          "mem_MAPE_%": mape(tm, pm)},
        "complexity_score_linear": {"work_MAPE_%": mape(tw, lw), "work_R2_log": r2(np.log(tw), np.log(lw))},
        "n_train": len(sqls), "n_test": len(test_sqls),
    }
    imp = sorted(zip(FEATURES, pred.rf_work.feature_importances_), key=lambda x: -x[1])[:6]
    metrics["top_features"] = {k: round(float(v), 3) for k, v in imp}
    json.dump(metrics, open(os.path.join(OUT, "predictor_metrics.json"), "w"), indent=2)
    plt.figure(figsize=(4.5, 4.5))
    plt.loglog(tw, pw, ".", alpha=.35, ms=4)
    lim = [tw.min(), tw.max()]
    plt.loglog(lim, lim, "k--", lw=1)
    plt.xlabel("actual work (core-s)"); plt.ylabel("predicted work (core-s)")
    plt.title("Objective 2: predictor on held-out queries"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_predictor.png"), dpi=140); plt.close()
    return pred, metrics


def main():
    os.makedirs(OUT, exist_ok=True)
    pred, pm = train_predictor()
    print(f"parallel overhead alpha = {ALPHA:.3f}")
    print("Predictor:", json.dumps(pm, indent=1))
    rows, series_store = [], {}
    for scen in SCENARIOS:
        for seed in SEEDS:
            base = generate_queries(seed, scen, HORIZON)
            pw, pmem = pred.predict_batch([q.sql for q in base])
            for q, w, m in zip(base, pw, pmem):
                q.pred_work, q.pred_mem = float(w), float(m)
            for name, pol in make_policies().items():
                qs = [replace(q) for q in base]
                met, ser = Simulator(qs, pol, horizon=HORIZON, alpha=ALPHA).run()
                met.update(scenario=scen, seed=seed, policy=name)
                rows.append(met)
                if seed == 0:
                    series_store[(scen, name)] = ser
        print("done", scen, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "results_all_runs.csv"), index=False)
    cols = ["mean_latency", "p95_latency", "sla_violation_pct", "utilization_pct",
            "avg_workers", "cost", "cost_per_query", "throughput"]
    summ = df.groupby(["scenario", "policy"])[cols].agg(["mean", "std"]).round(3)
    summ.to_csv(os.path.join(OUT, "summary.csv"))
    mean = df.groupby(["scenario", "policy"])[cols].mean().round(2)
    mean.to_csv(os.path.join(OUT, "summary_means.csv"))

    # paired significance: Proposed vs every other policy
    sig = []
    for scen in SCENARIOS:
        a = df[(df.scenario == scen) & (df.policy == "Proposed")].sort_values("seed")
        for other in df.policy.unique():
            if other == "Proposed":
                continue
            b = df[(df.scenario == scen) & (df.policy == other)].sort_values("seed")
            for m in ["sla_violation_pct", "p95_latency", "cost"]:
                t, p = stats.ttest_rel(a[m].values, b[m].values)
                sig.append(dict(scenario=scen, vs=other, metric=m,
                                proposed=a[m].mean(), other=b[m].mean(), p_value=p))
    pd.DataFrame(sig).round(4).to_csv(os.path.join(OUT, "significance.csv"), index=False)

    plot_bars(df)
    plot_series(series_store)
    print(mean.to_string())


def plot_bars(df):
    order = ["Static-16", "Static-Peak(36)", "Reactive", "Proposed-NoParallel",
             "Proposed-NoFeedback", "Proposed", "Proposed-Oracle"]
    metrics = [("sla_violation_pct", "SLA violations (%)"), ("p95_latency", "p95 latency (s)"),
               ("cost", "cost ($ per run)"), ("utilization_pct", "utilization (%)")]
    fig, axes = plt.subplots(len(metrics), 3, figsize=(13, 10), sharex=True)
    for j, scen in enumerate(SCENARIOS):
        for i, (m, lab) in enumerate(metrics):
            g = df[df.scenario == scen].groupby("policy")[m]
            mu, sd = g.mean().reindex(order), g.std().reindex(order)
            colors = ["#999"] * 2 + ["#c77"] + ["#7ab"] * 2 + ["#27a"] + ["#aca"]
            axes[i, j].bar(range(len(order)), mu.values, yerr=sd.values, color=colors, capsize=2)
            axes[i, j].set_ylabel(lab if j == 0 else "")
            if i == 0:
                axes[i, j].set_title(scen)
    for ax in axes[-1]:
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_comparison.png"), dpi=130)
    plt.close()


def plot_series(store):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name, c in [("Static-16", "#999"), ("Reactive", "#c44"), ("Proposed", "#27a")]:
        s = store[("bursty", name)]
        axes[0].plot(s.t, s.workers + s.pending, label=name, color=c)
        axes[1].plot(s.t, s.queue, label=name, color=c)
    axes[0].set_ylabel("provisioned workers"); axes[1].set_ylabel("queue length")
    axes[1].set_xlabel("time (s)"); axes[0].legend()
    axes[0].set_title("Bursty load (bursts of 4x for 60 s every 240 s)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_bursty_timeseries.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
