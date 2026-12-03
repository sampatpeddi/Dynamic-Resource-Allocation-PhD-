"""Objective 3 - parallel query execution (real, on SQLite).

The fact table `orders` is hash-partitioned by customer_id into shards; the
small dimension tables are replicated in every shard.  A decomposable
aggregate query is rewritten into a per-shard query, executed in parallel by a
pool of worker processes, and the partial results are merged:

    COUNT/SUM -> sum of partials     MIN/MAX -> min/max of partials
    AVG       -> sum(SUM) / sum(COUNT)    GROUP BY -> merge by group key
    ORDER BY <output column> [DESC] LIMIT n -> applied after the merge

Queries that cannot be decomposed safely (DISTINCT, HAVING, self-joins of the
sharded table, plain row selects ...) fall back to serial execution on the
full database, so results are always correct.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sql_analyzer import balanced, split_clauses, split_commas

REGIONS = ["EU", "NA", "AS", "SA", "AF", "OC"]
CATEGORIES = ["electronics", "electrical", "ele_parts"] + [f"cat{i:02d}" for i in range(27)]

SCHEMA = """
CREATE TABLE orders(order_id INTEGER, customer_id INTEGER, item_id INTEGER, qty INTEGER,
                    price REAL, discount REAL, order_date TEXT, region TEXT);
CREATE TABLE customers(customer_id INTEGER PRIMARY KEY, segment TEXT, country TEXT);
CREATE TABLE items(item_id INTEGER PRIMARY KEY, category TEXT, brand TEXT);
"""


# ------------------------------------------------------------ data building
def _fill(path, orders, customers, items):
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
    con.executemany("INSERT INTO items VALUES (?,?,?)", items)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", orders)
    con.execute("CREATE INDEX idx_o_cust ON orders(customer_id)")
    con.execute("CREATE INDEX idx_o_item ON orders(item_id)")
    con.commit()
    con.close()


def build_databases(db_dir: str, n_orders: int = 200_000, n_shards: int = 8, seed: int = 0):
    """Create full.db and shard_i.db files (skipped if already built)."""
    os.makedirs(db_dir, exist_ok=True)
    meta = os.path.join(db_dir, "meta.txt")
    tag = f"{n_orders},{n_shards},{seed}"
    if os.path.exists(meta) and open(meta).read() == tag:
        return
    rng = np.random.default_rng(seed)
    n_cust, n_items = max(1000, n_orders // 10), max(200, n_orders // 100)
    customers = [(i, "ABCDE"[int(rng.integers(5))], f"C{int(rng.integers(40)):02d}")
                 for i in range(n_cust)]
    items = [(i, CATEGORIES[int(rng.integers(30))], f"B{int(rng.integers(500)):03d}")
             for i in range(n_items)]
    cust = rng.integers(0, n_cust, n_orders)
    month = rng.integers(0, 24, n_orders)
    day = rng.integers(1, 29, n_orders)
    orders = list(zip(
        range(n_orders), cust.tolist(), rng.integers(0, n_items, n_orders).tolist(),
        rng.integers(1, 11, n_orders).tolist(),
        np.round(rng.lognormal(4.5, 0.8, n_orders), 2).tolist(),
        np.round(rng.uniform(0, 0.3, n_orders), 3).tolist(),
        [f"{2024 + m // 12}-{m % 12 + 1:02d}-{d:02d}" for m, d in zip(month.tolist(), day.tolist())],
        [REGIONS[i] for i in rng.integers(0, 6, n_orders).tolist()],
    ))
    _fill(os.path.join(db_dir, "full.db"), orders, customers, items)
    for s in range(n_shards):
        part = [o for o in orders if o[1] % n_shards == s]
        _fill(os.path.join(db_dir, f"shard_{s}.db"), part, customers, items)
    open(meta, "w").write(tag)


# --------------------------------------------------------- query rewriting
_AGG = re.compile(r"^(COUNT|SUM|MIN|MAX|AVG)\s*\((.*)\)\s*(?:AS\s+(\w+))?\s*$", re.I | re.S)
_ALIAS = re.compile(r"^(.*?)\s+AS\s+(\w+)\s*$", re.I | re.S)


@dataclass
class Plan:
    shard_sql: str
    group: list          # (shard column, final name)
    aggs: list           # dict(kind, i, name)
    out: list            # output order: ('g', idx) | ('a', idx)
    order: list          # (final name, descending)
    limit: int | None


def decompose(sql: str, sharded_table: str = "orders") -> Plan | None:
    """Rewrite `sql` for shard-parallel execution, or None if not safe."""
    try:
        c = split_clauses(sql)
    except ValueError:
        return None
    if "FROM" not in c or "HAVING" in c:
        return None
    if re.search(r"\bDISTINCT\b|\bUNION\b|\bOVER\s*\(", sql, re.I):
        return None
    if len(re.findall(rf"\b{sharded_table}\b", sql, re.I)) != 1:
        return None                     # self-join / sub-query on the sharded table
    shard_sel, group, aggs, out = [], [], [], []
    for i, item in enumerate(split_commas(c["SELECT"])):
        m = _AGG.match(item)
        if m and balanced(m.group(2)):
            kind, inner = m.group(1).upper(), m.group(2).strip()
            aggs.append(dict(kind=kind, i=i, name=m.group(3) or item))
            out.append(("a", len(aggs) - 1))
            if kind == "AVG":
                shard_sel += [f"SUM({inner}) AS __s{i}", f"COUNT({inner}) AS __c{i}"]
            else:
                shard_sel.append(f"{kind}({inner}) AS __a{i}")
        else:
            am = _ALIAS.match(item)
            expr, alias = (am.group(1).strip(), am.group(2)) if am else (item, None)
            scol = alias or f"__g{i}"
            group.append((scol, alias or expr.split(".")[-1]))
            out.append(("g", len(group) - 1))
            shard_sel.append(f"{expr} AS {scol}")
    if not aggs or (group and "GROUP BY" not in c):
        return None
    shard_sql = f"SELECT {', '.join(shard_sel)} FROM {c['FROM']}"
    if "WHERE" in c:
        shard_sql += f" WHERE {c['WHERE']}"
    if "GROUP BY" in c:
        shard_sql += f" GROUP BY {c['GROUP BY']}"
    finals = {g[1] for g in group} | {a["name"] for a in aggs}
    order = []
    if "ORDER BY" in c:
        for part in split_commas(c["ORDER BY"]):
            mm = re.match(r"^(\w+)\s*(ASC|DESC)?$", part.strip(), re.I)
            if not mm or mm.group(1) not in finals:
                return None
            order.append((mm.group(1), (mm.group(2) or "ASC").upper() == "DESC"))
    limit = None
    if "LIMIT" in c:
        if not c["LIMIT"].strip().isdigit():
            return None
        limit = int(c["LIMIT"])
    return Plan(shard_sql, group, aggs, out, order, limit)


def merge(plan: Plan, results) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(rows, columns=cols) for cols, rows in results],
                   ignore_index=True)
    spec = {}
    for a in plan.aggs:
        if a["kind"] == "AVG":
            spec[f"__s{a['i']}"] = "sum"
            spec[f"__c{a['i']}"] = "sum"
        else:
            spec[f"__a{a['i']}"] = {"COUNT": "sum", "SUM": "sum", "MIN": "min", "MAX": "max"}[a["kind"]]
    gcols = [g for g, _ in plan.group]
    if gcols:
        agg = df.groupby(gcols, dropna=False, sort=False).agg(spec).reset_index()
    else:
        agg = pd.DataFrame([df.agg(spec)])
    out = {}
    for kind, idx in plan.out:
        if kind == "g":
            g, name = plan.group[idx]
            out[name] = agg[g].values
        else:
            a = plan.aggs[idx]
            out[a["name"]] = (agg[f"__s{a['i']}"] / agg[f"__c{a['i']}"]).values \
                if a["kind"] == "AVG" else agg[f"__a{a['i']}"].values
    res = pd.DataFrame(out)
    if plan.order:
        res = res.sort_values([n for n, _ in plan.order],
                              ascending=[not d for _, d in plan.order], kind="mergesort")
    if plan.limit is not None:
        res = res.head(plan.limit)
    return res.reset_index(drop=True)


# -------------------------------------------------------------- execution
def _run_sql(path: str, sql: str):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()
    finally:
        con.close()


def _run_shard(args):
    return _run_sql(*args)


class ParallelExecutor:
    """Executes queries serially or shard-parallel with k worker processes."""

    def __init__(self, db_dir: str, n_shards: int = 8):
        self.full = os.path.join(db_dir, "full.db")
        self.shards = [os.path.join(db_dir, f"shard_{s}.db") for s in range(n_shards)]
        self.pools: dict[int, ProcessPoolExecutor] = {}

    def _pool(self, k: int) -> ProcessPoolExecutor:
        if k not in self.pools:
            self.pools[k] = ProcessPoolExecutor(k, mp_context=mp.get_context("fork"))
            list(self.pools[k].map(_noop, range(k)))        # warm up workers
        return self.pools[k]

    def serial(self, sql: str) -> pd.DataFrame:
        cols, rows = _run_sql(self.full, sql)
        return pd.DataFrame(rows, columns=cols)

    def sharded_serial(self, sql: str) -> pd.DataFrame | None:
        """Same shard rewrite, but run shard after shard in this process.
        Separates the benefit of partitioning from the benefit of parallelism."""
        plan = decompose(sql)
        if plan is None:
            return None
        return merge(plan, [_run_sql(p, plan.shard_sql) for p in self.shards])

    SHARD_MIN_SECONDS = 0.20   # measured: partitioning pays off only for heavy queries (>= ~0.15 s real runtime); margin for prediction error

    def execute(self, sql: str, k: int = 1, predicted_serial_s: float | None = None):
        """Returns (DataFrame, info). info['mode'] is one of:
          'parallel'        k>1 worker processes over the shards
          'sharded-serial'  k==1 but the query is heavy: shard queries run one after another
                            in this process (smaller joins/scans -> faster, no process overhead)
          'serial'          plain query on the full database
          'serial-fallback' k>1 requested but the query cannot be decomposed safely
        """
        t0 = time.perf_counter()
        plan = decompose(sql) if (k > 1 or predicted_serial_s is not None) else None
        if k > 1 and plan is not None:
            results = list(self._pool(k).map(_run_shard, [(p, plan.shard_sql) for p in self.shards]))
            df, mode, used = merge(plan, results), "parallel", k
        elif (k <= 1 and plan is not None and predicted_serial_s is not None
              and predicted_serial_s >= self.SHARD_MIN_SECONDS):
            results = [_run_sql(p, plan.shard_sql) for p in self.shards]
            df, mode, used = merge(plan, results), "sharded-serial", 1
        else:
            mode = "serial" if k <= 1 else "serial-fallback"
            df, used = self.serial(sql), 1
        return df, dict(mode=mode, k=used, seconds=time.perf_counter() - t0)

    def close(self):
        for p in self.pools.values():
            p.shutdown()


def _noop(x):
    return x


def same_result(a: pd.DataFrame, b: pd.DataFrame, rtol=1e-6) -> bool:
    if a.shape != b.shape:
        return False
    a, b = a.copy(), b.copy()
    a.columns = b.columns = range(a.shape[1])
    key = list(a.columns)
    a = a.sort_values(key, kind="mergesort").reset_index(drop=True)
    b = b.sort_values(key, kind="mergesort").reset_index(drop=True)
    for c in key:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c].astype(float), b[c].astype(float), rtol=rtol, equal_nan=True):
                return False
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            return False
    return True
