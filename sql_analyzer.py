"""Objective 2 - SQL query analyzer and resource-demand predictor.

* A lightweight SQL parser (no external dependency) splits a query into
  clauses and extracts structural features: tables, joins, aggregates,
  sub-queries, group/order columns, predicates, estimated scanned rows ...
* DemandPredictor learns (Random Forest) from historical executions to predict
  the work (core-seconds on one worker) and memory (GB) of an unseen query.
* BiasCorrector closes the feedback loop: observed runtimes continuously
  correct the predictions.
"""
from __future__ import annotations

import math
import re

import numpy as np
from sklearn.ensemble import RandomForestRegressor

DEFAULT_CATALOG = {"orders": 5_000_000, "customers": 200_000, "items": 20_000}

_CLAUSE = re.compile(
    r"\b(SELECT|FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b", re.I)


# ----------------------------------------------------------------- parsing
def mask(s: str) -> str:
    """Replace everything inside quotes/parentheses by '_' so that keyword
    and comma searches only see the top level of the statement."""
    out, depth, quote = [], 0, None
    for ch in s:
        if quote:
            out.append("_")
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append("_")
        elif ch == "(":
            depth += 1
            out.append("_")
        elif ch == ")":
            depth = max(0, depth - 1)
            out.append("_")
        else:
            out.append(ch if depth == 0 else "_")
    return "".join(out)


def balanced(s: str) -> bool:
    depth = 0
    for ch in mask_quotes(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def mask_quotes(s: str) -> str:
    out, quote = [], None
    for ch in s:
        if quote:
            out.append("_")
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append("_")
        else:
            out.append(ch)
    return "".join(out)


def split_clauses(sql: str) -> dict[str, str]:
    """Top-level clauses of a single SELECT statement, keyed by upper-case
    keyword ('SELECT', 'FROM', 'WHERE', 'GROUP BY', ...)."""
    sql = sql.strip().rstrip(";")
    m = mask(sql)
    hits = [(x.start(), x.end(), re.sub(r"\s+", " ", x.group(1).upper()))
            for x in _CLAUSE.finditer(m)]
    out = {}
    for i, (_, e, name) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(sql)
        out[name] = sql[e:end].strip()
    if "SELECT" not in out:
        raise ValueError("not a SELECT statement")
    return out


def split_commas(s: str) -> list[str]:
    m = mask(s)
    parts, last = [], 0
    for i, ch in enumerate(m):
        if ch == ",":
            parts.append(s[last:i].strip())
            last = i + 1
    parts.append(s[last:].strip())
    return [p for p in parts if p]


# ---------------------------------------------------------------- features
FEATURES = [
    "n_tables", "n_joins", "n_subqueries", "n_aggs", "n_group_cols",
    "has_having", "has_order", "has_limit", "has_distinct", "n_predicates",
    "n_like", "n_select_cols", "sql_len", "log_scan_rows", "log_max_rows",
    "selfjoin",
]


def extract_features(sql: str, catalog: dict | None = None) -> dict:
    catalog = catalog or DEFAULT_CATALOG
    c = split_clauses(sql)
    names = [n.lower() for n in
             re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)", sql, re.I)]
    rows = [catalog.get(n, 100_000) for n in names]
    max_all = max(catalog.values())
    where = c.get("WHERE", "")
    return {
        "n_tables": len(names),
        "n_joins": len(re.findall(r"\bJOIN\b", sql, re.I)),
        "n_subqueries": len(re.findall(r"\(\s*SELECT\b", sql, re.I)),
        "n_aggs": len(re.findall(r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", sql, re.I)),
        "n_group_cols": len(split_commas(c["GROUP BY"])) if "GROUP BY" in c else 0,
        "has_having": int("HAVING" in c),
        "has_order": int("ORDER BY" in c),
        "has_limit": int("LIMIT" in c),
        "has_distinct": int(bool(re.search(r"\bDISTINCT\b", sql, re.I))),
        "n_predicates": (len(re.findall(r"\b(?:AND|OR)\b", where, re.I)) + 1) if where else 0,
        "n_like": len(re.findall(r"\bLIKE\b", sql, re.I)),
        "n_select_cols": len(split_commas(c["SELECT"])),
        "sql_len": len(sql),
        "log_scan_rows": math.log10(max(1, sum(rows))),
        "log_max_rows": math.log10(max(1, max(rows, default=1))),
        "selfjoin": int(any(names.count(n) > 1 and catalog.get(n, 0) >= 0.5 * max_all
                            for n in set(names))),
    }


def complexity_score(f: dict) -> float:
    """Hand-made baseline score (used only for comparison with the learned model)."""
    return (1 + 2 * f["n_joins"] + 1.5 * f["n_aggs"] + f["n_group_cols"]
            + 3 * f["n_subqueries"] + 5 * f["selfjoin"] + 0.5 * f["has_order"]
            + f["log_scan_rows"])


# --------------------------------------------------------------- predictor
class BiasCorrector:
    """EWMA of log(actual / predicted): the feedback loop of Objectives 1/4."""

    def __init__(self, alpha: float = 0.1, lo: float = 0.5, hi: float = 2.5):
        self.alpha, self.lo, self.hi, self.log_f = alpha, lo, hi, 0.0

    @property
    def factor(self) -> float:
        return float(np.clip(math.exp(self.log_f), self.lo, self.hi))

    def update(self, raw_pred: float, actual: float) -> None:
        r = math.log(max(actual, 1e-6) / max(raw_pred, 1e-6))
        self.log_f = (1 - self.alpha) * self.log_f + self.alpha * r

    def apply(self, x: float) -> float:
        return x * self.factor


class DemandPredictor:
    """Random-forest regressors for work (core-seconds) and memory (GB)."""

    def __init__(self, catalog: dict | None = None, seed: int = 0):
        self.catalog = catalog or DEFAULT_CATALOG
        kw = dict(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=2)
        self.rf_work = RandomForestRegressor(**kw)
        self.rf_mem = RandomForestRegressor(**kw)
        self.has_mem = False
        self.bias = BiasCorrector()

    def matrix(self, sqls) -> np.ndarray:
        return np.array([[extract_features(s, self.catalog)[k] for k in FEATURES]
                         for s in sqls], dtype=float)

    def fit(self, sqls, work, mem=None) -> "DemandPredictor":
        X = self.matrix(sqls)
        self.rf_work.fit(X, np.log(np.asarray(work, float)))
        if mem is not None:
            self.rf_mem.fit(X, np.log(np.asarray(mem, float)))
            self.has_mem = True
        return self

    def predict_batch(self, sqls):
        """Raw (feedback-free) predictions: (work, mem) arrays."""
        X = self.matrix(sqls)
        work = np.exp(self.rf_work.predict(X))
        mem = np.exp(self.rf_mem.predict(X)) if self.has_mem else np.zeros(len(work))
        return work, mem

    def predict(self, sql: str):
        """Single prediction with the online bias correction applied."""
        w, m = self.predict_batch([sql])
        return self.bias.apply(float(w[0])), float(m[0]), float(w[0])

    def observe(self, raw_pred: float, actual: float) -> None:
        self.bias.update(raw_pred, actual)
