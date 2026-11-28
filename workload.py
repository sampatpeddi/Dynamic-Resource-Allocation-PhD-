"""Synthetic query workload generator (SQL text + hidden ground-truth cost).

The SQL strings are real and runnable on the SQLite schema built by
executor.build_databases().  The ground-truth work/memory is computed from the
query *spec* (not from the analyzer's features) plus noise, so the predictor
has to genuinely learn it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sql_analyzer import DEFAULT_CATALOG

ROWS = DEFAULT_CATALOG["orders"]

# key: (select expr, group expr, cardinality, needs-join)
GROUPS = {
    "region": ("o.region AS region", "o.region", 6, None),
    "segment": ("c.segment AS segment", "c.segment", 5, "c"),
    "country": ("c.country AS country", "c.country", 40, "c"),
    "category": ("i.category AS category", "i.category", 30, "i"),
    "brand": ("i.brand AS brand", "i.brand", 500, "i"),
    "month": ("substr(o.order_date, 1, 7) AS month", "substr(o.order_date, 1, 7)", 24, None),
    "customer": ("o.customer_id AS customer_id", "o.customer_id", 200_000, None),
}
GROUP_P = np.array([.2, .15, .15, .15, .1, .17, .08])
GROUP_P = GROUP_P / GROUP_P.sum()

AGGS = [
    "SUM(o.price * o.qty) AS revenue",
    "COUNT(*) AS n_orders",
    "AVG(o.price) AS avg_price",
    "MAX(o.qty) AS max_qty",
    "MIN(o.price) AS min_price",
    "COUNT(DISTINCT o.customer_id) AS uniq_customers",
]
AGG_P = np.array([.3, .25, .2, .1, .1, .05])

# (sql, selectivity, needs-join)
PREDS = [
    ("o.qty > 3", 0.6, None),
    ("o.price BETWEEN 10 AND 500", 0.45, None),
    ("o.region = 'EU'", 0.2, None),
    ("o.order_date >= '2025-06-01'", 0.5, None),
    ("c.segment IN ('A', 'B')", 0.4, "c"),
    ("i.category LIKE 'ele%'", 0.1, "i"),
    ("o.discount > 0.1", 0.3, None),
]
SUBQ = "o.customer_id IN (SELECT customer_id FROM customers WHERE country = 'C07')"


def gen_spec(rng: np.random.Generator) -> dict:
    ng = int(rng.choice([0, 1, 2, 3], p=[.3, .4, .25, .05]))
    gkeys = list(rng.choice(list(GROUPS), size=ng, replace=False, p=GROUP_P)) if ng else []
    na = int(rng.integers(1, 4))
    akeys = list(rng.choice(len(AGGS), size=na, replace=False, p=AGG_P))
    npred = int(rng.choice([0, 1, 2, 3], p=[.15, .4, .3, .15]))
    pkeys = list(rng.choice(len(PREDS), size=npred, replace=False)) if npred else []
    needs = {GROUPS[g][3] for g in gkeys} | {PREDS[p][2] for p in pkeys}
    need_c = "c" in needs or rng.random() < 0.1
    need_i = "i" in needs or rng.random() < 0.1
    spec = dict(
        groups=gkeys, aggs=akeys, preds=pkeys, need_c=need_c, need_i=need_i,
        selfjoin=bool(rng.random() < 0.07), subq=bool(rng.random() < 0.15),
        order=bool(ng > 0 and rng.random() < 0.5),
        limit=int(rng.choice([5, 10, 20, 50])),
    )
    return spec


def spec_to_sql(s: dict) -> str:
    sel = [GROUPS[g][0] for g in s["groups"]] + [AGGS[a] for a in s["aggs"]]
    parts = ["SELECT " + ", ".join(sel), "FROM orders o"]
    if s["need_c"]:
        parts.append("JOIN customers c ON o.customer_id = c.customer_id")
    if s["need_i"]:
        parts.append("JOIN items i ON o.item_id = i.item_id")
    if s["selfjoin"]:
        parts.append("JOIN orders o2 ON o.customer_id = o2.customer_id")
    where = [PREDS[p][0] for p in s["preds"]]
    if s["subq"]:
        where.append(SUBQ)
    if where:
        parts.append("WHERE " + " AND ".join(where))
    if s["groups"]:
        parts.append("GROUP BY " + ", ".join(GROUPS[g][1] for g in s["groups"]))
    if s["order"]:
        alias = AGGS[s["aggs"][0]].split(" AS ")[1]
        parts.append(f"ORDER BY {alias} DESC LIMIT {s['limit']}")
    return " ".join(parts)


def true_cost(s: dict, rng: np.random.Generator):
    """Hidden ground truth: work in core-seconds, memory in GB."""
    sel = float(np.prod([PREDS[p][1] for p in s["preds"]])) * (0.05 if s["subq"] else 1.0)
    out = ROWS * sel
    w = ROWS / 1e6                                   # full scan of the fact table
    joins = int(s["need_c"]) + int(s["need_i"])
    w += joins * (0.4 + 0.35 * out / 1e6)            # hash joins
    expand = 25 if s["selfjoin"] else 1              # self-join explodes rows
    if s["selfjoin"]:
        w += 0.9 * out * expand / 1e6
    rows_after = out * expand
    n_distinct = sum(1 for a in s["aggs"] if "DISTINCT" in AGGS[a])
    w += 0.25 * len(s["aggs"]) * rows_after / 1e6 + 1.2 * n_distinct * rows_after / 1e6
    card = 1.0
    if s["groups"]:
        card = min(float(np.prod([GROUPS[g][2] for g in s["groups"]])), rows_after)
        w += 0.45 * math.log10(card + 10) * rows_after / 1e6
    if s["order"]:
        w += 0.15 * math.log10(card + 10)
    if s["subq"]:
        w += 0.5 + 0.2 * ROWS / 1e6
    w = max(0.4, w * float(rng.lognormal(0, 0.12)))
    mem = 0.5 + 0.12 * rows_after / 1e6 + 3.0 * min(1.0, card / 2e5) + (1.0 if n_distinct else 0)
    mem *= float(rng.lognormal(0, 0.10))
    return w, mem


@dataclass
class Query:
    id: int
    arrival: float
    sql: str
    work: float          # true core-seconds (hidden from policies)
    mem: float           # true GB (hidden from policies)
    sla: float           # allowed response time in seconds
    pred_work: float = 0.0
    pred_mem: float = 0.0
    start: float | None = None
    finish: float | None = None
    k: int = 0
    exec_time: float = 0.0

    @property
    def deadline(self) -> float:
        return self.arrival + self.sla


def make_query(qid: int, arrival: float, rng: np.random.Generator) -> Query:
    spec = gen_spec(rng)
    w, m = true_cost(spec, rng)
    return Query(qid, arrival, spec_to_sql(spec), w, m, sla=6.0 + 0.5 * w)


def history_dataset(n: int, seed: int):
    """Historical executions used to train the predictor."""
    rng = np.random.default_rng(seed)
    qs = [make_query(i, 0.0, rng) for i in range(n)]
    return [q.sql for q in qs], np.array([q.work for q in qs]), np.array([q.mem for q in qs])


# arrival-rate profiles (queries / second)
SCENARIOS = {
    "steady": (lambda t: 0.8, 0.8),
    "bursty": (lambda t: 0.4 * (4.0 if (t % 240) < 60 else 1.0), 1.6),
    "peak": (lambda t: 0.3 + 1.5 * math.sin(math.pi * t / 1200.0) ** 2, 1.8),
}


def generate_queries(seed: int, scenario: str, horizon: float = 1200.0) -> list[Query]:
    rng = np.random.default_rng(10_000 + seed)
    lam, lam_max = SCENARIOS[scenario]
    t, qid, out = 0.0, 0, []
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t >= horizon:
            break
        if rng.random() <= lam(t) / lam_max:
            out.append(make_query(qid, t, rng))
            qid += 1
    return out
