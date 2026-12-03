"""Archive capture (2026-12-03): raw outputs backing §2.2/§5.5 claims that were previously
print-only (SHOW TRACE numbers, filtered-APPROX EXPLAIN plan, select-1 RTT floor).
Instance was just recovered from disk -> plan cache is cold, so the FIRST execution of a
distinct SQL shows the hard-parse sql_compile and the second shows the cache hit.
Writes exp/results/e3_trace_explain.txt; run: ../.venv/Scripts/python.exe -I -X utf8 exp/archive_capture.py
"""
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402
import e3_vector as e3  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e3_trace_explain.txt")
buf = io.StringIO()


def w(s=""):
    buf.write(s + "\n")
    print(s)


c = o.connect()
k = c.cursor()
k.execute("SET SESSION ob_hnsw_ef_search = 64")
k.execute("SET SESSION ob_enable_show_trace = ON")

w("=" * 72)
w("seekdb 1.4.0 archive capture - 2026-12-03 (instance recovered from disk, cache cold)")
w("=" * 72)
k.execute("SELECT VERSION()")
w("SELECT VERSION() -> " + str(k.fetchone()[0]))
w()

# --- 1. hard parse vs cache hit via SHOW TRACE -------------------------------------------
q = e3.QUERIES[0][0]
sql = "SELECT id FROM v_hnsw ORDER BY l2_distance(emb, %s) APPROXIMATE LIMIT 10"
w("--- [1] SHOW TRACE: first-ever execution (hard parse) vs second (plan-cache hit) ---")
w("SQL template: " + sql + "   [128-dim vector literal as parameter]")
for tag in ("first ever (hard parse)", "second run (cache hit)"):
    t0 = time.perf_counter()
    k.execute(sql, (q,))
    k.fetchall()
    wall = (time.perf_counter() - t0) * 1000
    k.execute("SHOW TRACE")
    rows = k.fetchall()
    hits = [r for r in rows if "compile" in str(r).lower() or "execute" in str(r).lower()]
    w(f"[{tag}] client wall {wall:.2f} ms; trace rows of interest:")
    for r in hits:
        w("   " + " | ".join(str(x) for x in r))
w()

# --- 2. EXPLAIN plans: filtered APPROX, plain APPROX, exact --------------------------------
w("--- [2] EXPLAIN plans on v_hnsw (50k x 128d, PK table) ---")
qesc = q
plans = [
    ("APPROXIMATE + WHERE c = k (10% selectivity)",
     f"EXPLAIN SELECT id FROM v_hnsw WHERE c = 3 ORDER BY l2_distance(emb, '{qesc}') APPROXIMATE LIMIT 10"),
    ("APPROXIMATE, no filter",
     f"EXPLAIN SELECT id FROM v_hnsw ORDER BY l2_distance(emb, '{qesc}') APPROXIMATE LIMIT 10"),
    ("exact (no APPROXIMATE), no filter",
     f"EXPLAIN SELECT id FROM v_hnsw ORDER BY l2_distance(emb, '{qesc}') LIMIT 10"),
    ("exact + WHERE c = k",
     f"EXPLAIN SELECT id FROM v_hnsw WHERE c = 3 ORDER BY l2_distance(emb, '{qesc}') LIMIT 10"),
]
for title, esql in plans:
    w(f"### {title}")
    k.execute(esql)
    for r in k.fetchall():
        w("   " + str(r[0]))
    w()

# --- 3. select-1 RTT floor ------------------------------------------------------------------
w("--- [3] SELECT 1 round-trip floor (same connection, 300 iterations) ---")
ts = []
for _ in range(300):
    t0 = time.perf_counter()
    k.execute("SELECT 1")
    k.fetchall()
    ts.append((time.perf_counter() - t0) * 1000)
ts.sort()
w(f"min {ts[0]:.4f} ms | p50 {ts[150]:.4f} ms | p99 {ts[297]:.4f} ms")

c.close()
with open(OUT, "w", encoding="utf-8") as f:
    f.write(buf.getvalue())
print("\nsaved ->", OUT)
