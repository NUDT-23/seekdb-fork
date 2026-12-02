"""Async visibility, corrected: (a) sync PK table after 2000 new rows; (b) heap table: are the NEW rows
themselves searchable through the index right after COMMIT?"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402
import e3_vector as e3  # noqa: E402

c = o.connect(autocommit=False)
e3.val(c, "SET SESSION ob_query_timeout = 3600000000")
e3.val(c, "SET SESSION ob_trx_timeout = 3600000000")
e3.val(c, "SET SESSION ob_trx_idle_timeout = 3600000000")
e3.val(c, "SET SESSION ob_hnsw_ef_search = 64")
out = {}

# (a) the sync PK table, correct column order this time
n0 = e3.val(c, "SELECT COUNT(*) FROM v_hnsw")[0][0]
t0 = time.perf_counter()
e3.val(c, "INSERT INTO v_hnsw SELECT id + 1000000, c, emb FROM v_flat WHERE id < 2000")
e3.val(c, "COMMIT")
dt = time.perf_counter() - t0
n1 = e3.val(c, "SELECT COUNT(*) FROM v_hnsw")[0][0]
res = [e3.topk(c, "v_hnsw", q, True) for q, _ in e3.QUERIES[:60]]
truth = [e3.topk(c, "v_flat", q, False) for q, _ in e3.QUERIES[:60]]
r_old = e3.recall(res, truth)
out["sync_pk"] = {"rows": [n0, n1], "insert_s": round(dt, 1), "recall_old_rows": round(r_old, 4)}
print(f"[fix] sync PK table: {n0} -> {n1} rows in {dt:.1f} s; recall of OLD rows via index = {r_old:.4f}")

# (b) heap table: truth over all 52k rows vs the index - do the fresh rows show up?
truth52 = [e3.topk(c, "v_async", q, False) for q, _ in e3.QUERIES[:100]]
t0 = time.perf_counter()
res = [e3.topk(c, "v_async", q, True) for q, _ in e3.QUERIES[:100]]
dt = time.perf_counter() - t0
r_all = e3.recall(res, truth52)
fresh_in_truth = sum(1 for t in truth52 if any(x >= 1000000 for x in t))
fresh_in_idx = sum(1 for r in res if any(x >= 1000000 for x in r))
out["heap_visibility"] = {"recall_all52k": round(r_all, 4), "queries_with_fresh_in_truth": fresh_in_truth,
                          "queries_with_fresh_in_index": fresh_in_idx, "p50_ms": round(o.pct([dt / 100] * 1, 50), 3) if False else round(dt, 2)}
print(f"[fix] heap table (52k rows incl. 2000 fresh): recall vs full-table truth = {r_all:.4f}; "
      f"truth contains fresh ids in {fresh_in_truth}/100 queries, index returns them in {fresh_in_idx}/100")

# counters of all indexes now
out["counters"] = e3.counters(c)
print("[fix] counters:", out["counters"])
c.close()
import json  # noqa: E402
d = json.load(open(os.path.join(e3.HERE, "results", "e3_vector.json"), encoding="utf-8"))
d["async_fixed"] = out
json.dump(d, open(os.path.join(e3.HERE, "results", "e3_vector.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("saved")
