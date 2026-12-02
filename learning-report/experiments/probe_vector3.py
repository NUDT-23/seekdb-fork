"""Probe 3: (a) does a text-protocol PREPARE work and how big is the hard-parse share of a vector query?
(b) per-index counters of the vector index info view."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

rnd = __import__("random").Random(7)
Q = ["[" + ",".join(f"{rnd.gauss(0, 1):.4f}" for _ in range(128)) + "]" for _ in range(400)]
c = o.connect(autocommit=False)


def val(sql):
    k = c.cursor()
    k.execute(sql)
    return k.fetchall() if k.description else ()


k = c.cursor()
print("--- (a) one table, three ways of sending the same shape of query")
SQL = "SELECT id FROM v_hnsw ORDER BY l2_distance(emb, %s) APPROXIMATE LIMIT 10"
val("SET SESSION ob_hnsw_ef_search = 64")
for label, arg in (("first ever (hard parse + plan cache insert)", Q[0]), ("same text again (plan cache hit)", Q[0]),
                   ("new literal (hard parse)", Q[1])):
    t = time.perf_counter()
    k.execute(SQL, (arg,))
    k.fetchall()
    print(f"  {label:<46} {(time.perf_counter() - t) * 1000:7.2f} ms")
lat = []
for i in range(2, 202):
    t = time.perf_counter()
    k.execute(SQL, (Q[i],))
    k.fetchall()
    lat.append(time.perf_counter() - t)
print(f"  200 x new literal, client side: p50 {o.pct(lat, 50) * 1000:.2f} ms  p99 {o.pct(lat, 99) * 1000:.2f} ms")

val("SET SESSION ob_enable_show_trace = ON")
k.execute(SQL, (Q[300],)); k.fetchall()
cur = c.cursor(); cur.execute("SHOW TRACE")
for r in cur.fetchall()[:8]:
    print("   trace:", " | ".join(str(x)[:60] for x in r))

print("--- (b) PREPARE / EXECUTE with a user variable")
try:
    val("PREPARE ps FROM 'SELECT id FROM v_hnsw ORDER BY l2_distance(emb, ?) APPROXIMATE LIMIT 10'")
    lat = []
    for i in range(400):
        t = time.perf_counter()
        k.execute("SET @v = %s", (Q[i],))
        k.execute("EXECUTE ps USING @v")
        k.fetchall()
        lat.append(time.perf_counter() - t)
    print(f"  400 x SET @v + EXECUTE (2 round trips): p50 {o.pct(lat, 50) * 1000:.2f} ms  p99 {o.pct(lat, 99) * 1000:.2f} ms")
    lat = []
    for i in range(400):
        t = time.perf_counter()
        k.execute("EXECUTE ps USING @v")
        k.fetchall()
        lat.append(time.perf_counter() - t)
    print(f"  400 x EXECUTE alone (same vector, 1 round trip): p50 {o.pct(lat, 50) * 1000:.2f} ms  p99 {o.pct(lat, 99) * 1000:.2f} ms")
except Exception as e:  # noqa: BLE001
    print("  PREPARE failed:", e)

print("--- (c) vector index info: columns and counters")
rows = val("SELECT * FROM oceanbase.__all_virtual_vector_index_info")
cur = c.cursor(); cur.execute("SELECT * FROM oceanbase.__all_virtual_vector_index_info")
cols = [d[0] for d in cur.description]
print("  columns:", cols)
for r in rows:
    d = dict(zip(cols, r))
    tail = str(r[-1])
    print("  ", {kk: str(d[kk]) for kk in cols[:-1]}, "| counters:", tail[:90], "| sync:", tail[tail.find("sync_"):tail.find("sync_") + 60])
print("  index names:", val("SELECT index_name, index_type, table_id FROM oceanbase.__all_virtual_table_index WHERE index_type IN (5, 6, 7, 8, 9) OR data_table_id IN (SELECT table_id FROM oceanbase.__all_virtual_table WHERE table_name IN ('v_hnsw', 'v_ivf', 'v_async'))") if True else "")
for name in ("v_flat", "v_hnsw", "v_ivf", "v_async"):
    print("  ", name, val(f"SELECT table_id, index_type FROM oceanbase.__all_virtual_table WHERE table_name = '{name}' AND table_type = 3")[:6])
print("  index tasks:", val("SELECT COUNT(*) FROM oceanbase.DBA_OB_VECTOR_INDEX_TASKS"), val("SELECT COUNT(*) FROM oceanbase.DBA_OB_VECTOR_INDEX_TASK_HISTORY"))
print("  refresh_index estimate:", end=" ")
try:
    print(val("SELECT oceanbase.dbms_vector.index_vector_memory_estimate('v_hnsw', 'emb', 'HNSW', '{\"m\":16}')"))
except Exception as e:  # noqa: BLE001
    print("ERR", e)
c.close()
