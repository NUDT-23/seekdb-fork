"""E3 - vector search on seekdb: exact scan vs HNSW vs IVF_FLAT, the ef_search / nprobes trade-off,
scalar filtering, concurrency, and the visibility window of an asynchronous index.

Data: 50,000 vectors of 128 dimensions (standard normal, fixed seed), 200 query vectors.
Ground truth = the database's own exact scan (table without a vector index).

Usage: python -I -X utf8 -u e3_vector.py [load|sweep|filter|conc|async|all]
"""
import json
import math
import os
import random
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

DIM, N, NQ, TOPK = 128, 50000, 200, 10
HERE = os.path.dirname(os.path.abspath(__file__))
RES = {}
rnd = random.Random(20261202)


def vstr(v):
    return "[" + ",".join(f"{x:.4f}" for x in v) + "]"


def gvec():
    return [rnd.gauss(0, 1) for _ in range(DIM)]


QUERIES = [(vstr(gvec()), rnd.randrange(10)) for _ in range(NQ)]


def val(c, sql, args=None):
    k = c.cursor()
    k.execute(sql, args)
    return k.fetchall() if k.description else ()


def topk(c, table, q, approx=True, where="", extra=""):
    sql = f"SELECT id FROM {table} {('WHERE ' + where) if where else ''} ORDER BY l2_distance(emb, %s){' APPROXIMATE' if approx else ''} LIMIT {TOPK}{extra}"
    return [r[0] for r in val(c, sql, (q,))]


def recall(results, truth):
    hit = sum(len(set(a) & set(b)) for a, b in zip(results, truth))
    return hit / (len(truth) * TOPK)


def bench(c, table, approx, where_fn=None, n=NQ, warm=20):
    lat, out = [], []
    for i in range(warm):
        topk(c, table, QUERIES[i % NQ][0], approx, *( [where_fn(QUERIES[i % NQ][1])] if where_fn else [] ))
    for i in range(n):
        q, cq = QUERIES[i]
        t = time.perf_counter()
        out.append(topk(c, table, q, approx, *([where_fn(cq)] if where_fn else [])))
        lat.append(time.perf_counter() - t)
    mean = sum(lat) / len(lat)
    return out, {"p50_ms": round(o.pct(lat, 50) * 1000, 3), "p90_ms": round(o.pct(lat, 90) * 1000, 3),
                 "p99_ms": round(o.pct(lat, 99) * 1000, 3), "mean_ms": round(mean * 1000, 3),
                 "qps_1thread": round(1 / mean, 1)}


def index_state(c):
    """Vector memory, open background index tasks and the index parameters (last column of the info view)."""
    st = {}
    try:
        st["vector_memory"] = [tuple(str(x) for x in r) for r in val(c, "SELECT * FROM oceanbase.V$OB_VECTOR_MEMORY")]
        st["open_index_tasks"] = val(c, "SELECT COUNT(*) FROM oceanbase.DBA_OB_VECTOR_INDEX_TASKS")[0][0]
        st["index_info"] = [str(r[-1])[:700] for r in val(c, "SELECT * FROM oceanbase.__all_virtual_vector_index_info")]
    except Exception as e:  # noqa: BLE001
        st["error"] = str(e)
    return st


def load():
    c = o.connect(autocommit=False)
    # building a synchronous vector index over 50k rows takes longer than the default 10 s statement timeout
    val(c, "SET SESSION ob_query_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_idle_timeout = 3600000000")
    val(c, "DROP TABLE IF EXISTS v_flat")
    val(c, "DROP TABLE IF EXISTS v_hnsw")
    val(c, "DROP TABLE IF EXISTS v_ivf")
    val(c, "DROP TABLE IF EXISTS v_async")
    val(c, f"CREATE TABLE v_flat(id BIGINT PRIMARY KEY, c INT, emb VECTOR({DIM}))")
    val(c, f"CREATE TABLE v_hnsw(id BIGINT PRIMARY KEY, c INT, emb VECTOR({DIM}), "
           f"VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=200))")
    val(c, f"CREATE TABLE v_ivf(id BIGINT PRIMARY KEY, c INT, emb VECTOR({DIM}), "
           f"VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=IVF_FLAT, NLIST=128))")
    val(c, f"CREATE TABLE v_async(c INT, id BIGINT, emb VECTOR({DIM}), "
           f"VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=200))")  # heap table -> async
    k = c.cursor()
    t0 = time.perf_counter()
    batch = 1000
    have = 0
    try:
        have = val(c, "SELECT COUNT(*) FROM v_flat")[0][0]
    except Exception:  # noqa: BLE001
        pass
    if have == N:
        print(f"[load] v_flat already holds {have} vectors - reusing them")
        for _ in range(N):          # keep the generator aligned with a from-scratch run
            gvec()
    for start in range(0, N if have != N else 0, batch):
        k.executemany("INSERT INTO v_flat VALUES (%s, %s, %s)",
                      [(i, i % 10, vstr(gvec())) for i in range(start, min(N, start + batch))])
    val(c, "COMMIT")
    t_flat = time.perf_counter() - t0
    n = val(c, "SELECT COUNT(*) FROM v_flat")[0][0]
    print(f"[load] {n} vectors x {DIM} dims into v_flat from the client: {t_flat:.1f} s")
    out = {"rows": n, "dim": DIM, "flat_load_s": round(t_flat, 1)}
    for table in ("v_hnsw", "v_ivf"):
        t0 = time.perf_counter()
        val(c, f"INSERT INTO {table} SELECT * FROM v_flat")
        val(c, "COMMIT")
        dt = time.perf_counter() - t0
        st = index_state(c)
        print(f"[load] INSERT INTO {table} SELECT * FROM v_flat (same {n} vectors): {dt:.1f} s; open index tasks right after: {st['open_index_tasks']}")
        out[table + "_load_s"] = round(dt, 1)
    # ground truth from the database's own exact scan
    t0 = time.perf_counter()
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES]
    dt = time.perf_counter() - t0
    out["gt_s"] = round(dt, 1)
    print(f"[load] ground truth: {NQ} exact scans on v_flat took {dt:.1f} s ({dt / NQ * 1000:.1f} ms each)")
    for sql in ("EXPLAIN SELECT id FROM v_flat ORDER BY l2_distance(emb, '[1,1]') LIMIT 10",
                "EXPLAIN SELECT id FROM v_hnsw ORDER BY l2_distance(emb, '[1,1]') APPROXIMATE LIMIT 10",
                "EXPLAIN SELECT id FROM v_hnsw ORDER BY l2_distance(emb, '[1,1]') LIMIT 10"):
        try:
            rows = val(c, sql)
            lines = [r[3] if len(r) > 3 else r for r in rows]
            print(f"[plan] {' '.join(sql.split()[1:9])}...\n" + "\n".join("    " + str(x)[:150] for x in lines[:14]))
            out.setdefault("plans", []).append({"sql": sql, "rows": [[str(v)[:160] for v in r] for r in rows[:16]]})
        except Exception as e:  # noqa: BLE001
            print("[plan] ERR", sql[:60], e)
    # is the exact scan on the indexed table (no APPROXIMATE) still exact?
    exact_idx = [topk(c, "v_hnsw", q, approx=False) for q, _ in QUERIES[:50]]
    same = sum(1 for a, b in zip(exact_idx, truth[:50]) if a == b)
    print(f"[load] ORDER BY distance WITHOUT 'APPROXIMATE' on the indexed table equals the exact top-{TOPK} in {same}/50 queries")
    out["no_approximate_exact_matches"] = same
    out["state_after_load"] = index_state(c)
    c.close()
    RES["load"] = out
    save()


def sweep():
    c = o.connect()
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES]
    out = {"exact_scan": None, "hnsw": [], "ivf": []}
    res, m = bench(c, "v_flat", approx=False)
    m["recall"] = round(recall(res, truth), 4)
    out["exact_scan"] = m
    print(f"[sweep] exact scan (no index): {m}")
    for ef in (4, 8, 16, 32, 64, 128, 256):
        val(c, f"SET SESSION ob_hnsw_ef_search = {ef}")
        res, m = bench(c, "v_hnsw", approx=True)
        m["ef_search"] = ef
        m["recall"] = round(recall(res, truth), 4)
        out["hnsw"].append(m)
        print(f"[sweep] HNSW  ef_search={ef:>4}: {m}")
    val(c, "SET SESSION ob_hnsw_ef_search = 64")
    for np_ in (1, 2, 4, 8, 16, 32, 64, 128):
        val(c, f"SET SESSION ob_ivf_nprobes = {np_}")
        res, m = bench(c, "v_ivf", approx=True)
        m["nprobes"] = np_
        m["recall"] = round(recall(res, truth), 4)
        out["ivf"].append(m)
        print(f"[sweep] IVF_FLAT nprobes={np_:>4}: {m}")
    c.close()
    RES["sweep"] = out
    save()


def filt():
    c = o.connect()
    where = lambda cq: f"c = {cq}"  # noqa: E731  -> 10% of the rows
    truth = [topk(c, "v_flat", q, approx=False, where=where(cq)) for q, cq in QUERIES]
    out = {}
    res, m = bench(c, "v_flat", approx=False, where_fn=where)
    m["recall"] = round(recall(res, truth), 4)
    out["exact_filtered"] = m
    print(f"[filter] exact scan + WHERE c = k: {m}")
    for ef in (16, 64, 256):
        val(c, f"SET SESSION ob_hnsw_ef_search = {ef}")
        res, m = bench(c, "v_hnsw", approx=True, where_fn=where)
        m.update(ef_search=ef, recall=round(recall(res, truth), 4))
        out[f"hnsw_ef{ef}_filtered"] = m
        print(f"[filter] HNSW ef_search={ef:>3} + WHERE c = k: {m}")
    val(c, "SET SESSION ob_hnsw_ef_search = 64")
    c.close()
    RES["filter"] = out
    save()


def conc():
    out = {}
    for label, table, approx in (("exact_scan", "v_flat", False), ("hnsw_ef64", "v_hnsw", True)):
        for threads in (1, 4, 8):
            per = [0.0] * threads
            counts = [0] * threads

            def work(i):
                c = o.connect()
                lat = []
                for j in range(NQ):
                    t = time.perf_counter()
                    topk(c, table, QUERIES[j][0], approx)
                    lat.append(time.perf_counter() - t)
                per[i] = o.pct(lat, 99) * 1000
                counts[i] = len(lat)
                c.close()

            ths = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
            t0 = time.perf_counter()
            [t.start() for t in ths]
            [t.join() for t in ths]
            dt = time.perf_counter() - t0
            out[f"{label}_t{threads}"] = {"threads": threads, "queries": sum(counts), "seconds": round(dt, 2),
                                           "qps": round(sum(counts) / dt, 1), "p99_ms_per_thread_max": round(max(per), 3)}
            print(f"[conc] {label:<11} threads={threads}: {sum(counts) / dt:8.1f} qps, worst per-thread P99 {max(per):.2f} ms")
    RES["conc"] = out
    save()


def async_():
    """Heap table (no primary key): HNSW is maintained asynchronously -> is fresh data searchable at once?"""
    c = o.connect(autocommit=False)
    val(c, "SET SESSION ob_query_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_timeout = 3600000000")
    val(c, "DROP TABLE IF EXISTS v_async")
    val(c, f"CREATE TABLE v_async(c INT, id BIGINT, emb VECTOR({DIM}), "
           f"VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=200))")
    t0 = time.perf_counter()
    val(c, "INSERT INTO v_async SELECT c, id, emb FROM v_flat")
    val(c, "COMMIT")
    dt = time.perf_counter() - t0
    n = val(c, "SELECT COUNT(*) FROM v_async")[0][0]
    print(f"[async] heap table loaded with {n} vectors in {dt:.1f} s (COMMIT returned)")
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES[:100]]
    timeline = []

    def measure(tag):
        res = [topk(c, "v_async", q, approx=True) for q, _ in QUERIES[:100]]
        r = recall(res, truth)
        st = index_state(c)
        timeline.append({"tag": tag, "recall": round(r, 4), "seconds_since_commit": round(time.perf_counter() - t_commit, 1),
                         "open_index_tasks": st["open_index_tasks"]})
        print(f"[async] {tag:<34} t+{time.perf_counter() - t_commit:5.1f} s: recall@{TOPK} via the index = {r:.3f}, "
              f"open index tasks = {st['open_index_tasks']}, result sizes = {sorted(set(len(x) for x in res))[:6]}")

    t_commit = time.perf_counter()
    measure("right after COMMIT")
    for i in range(6):
        time.sleep(5)
        measure("waiting (no refresh call)")
        if timeline[-1]["open_index_tasks"] == 0 and timeline[-1]["recall"] > 0.99:
            break
    if timeline[-1]["recall"] < 0.99 or timeline[-1]["open_index_tasks"] != 0:
        t0 = time.perf_counter()
        try:
            val(c, "CALL dbms_index_manager.refresh()")
            print(f"[async] CALL dbms_index_manager.refresh() returned after {time.perf_counter() - t0:.2f} s")
        except Exception as e:  # noqa: BLE001
            print("[async] CALL dbms_index_manager.refresh() ->", e)
        measure("after dbms_index_manager.refresh()")
        time.sleep(2)
        measure("2 s after the refresh call")
    # a few fresh rows after the index is built: visible through the index at once?
    small = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES[100:120]]
    val(c, f"INSERT INTO v_async SELECT c, id + 1000000, emb FROM v_flat WHERE id < 2000")
    val(c, "COMMIT")
    got = [topk(c, "v_async", q, approx=True) for q, _ in QUERIES[100:120]]
    after_fresh = recall(got, small)
    print(f"[async] after inserting 2000 more rows (ids +1000000): recall of the OLD rows via the index = {after_fresh:.3f}; "
          f"rows in table = {val(c, 'SELECT COUNT(*) FROM v_async')[0][0]}")
    timeline.append({"tag": "after 2000 new rows", "recall_old_rows": round(after_fresh, 4)})
    # the synchronous index-organized table for comparison
    val(c, "INSERT INTO v_hnsw SELECT c, id + 1000000, emb FROM v_flat WHERE id < 2000")
    val(c, "COMMIT")
    got = [topk(c, "v_hnsw", q, approx=True) for q, _ in QUERIES[:60]]
    r_sync = recall(got, truth[:60])
    sizes = sorted(set(len(x) for x in got))
    print(f"[async] same 2000-row insert into the PRIMARY-KEY table (sync HNSW): recall of old rows = {r_sync:.3f}, result sizes {sizes}")
    timeline.append({"tag": "pk table after 2000 new rows", "recall_old_rows": round(r_sync, 4)})
    c.close()
    RES["async"] = {"load_s": round(dt, 1), "timeline": timeline}
    save()


def counters(c, data_table_id=None):
    """incr_cnt / vbitmap_cnt / snap_cnt of every vector index, keyed by the ids of its own tables."""
    out = {}
    for r in val(c, "SELECT inc_index_table_id, rowkey_vid_table_id, data_table_id, sync_info FROM oceanbase.__all_virtual_vector_index_info"):
        s = str(r[3])
        cnt = {k: int(v) for k, v in re.findall(r"(\w+_cnt)=(\d+)", s)}
        out[str(r[2] if r[2] not in (-1, 0) else r[1])] = cnt
    return out if data_table_id is None else out.get(str(data_table_id), {})


def quick(c, table, approx, truth, n=100, setting=None):
    """recall and P50 latency over the first n queries (a short measurement, used around index events)."""
    if setting:
        val(c, setting)
    lat, res = [], []
    for q, _ in QUERIES[:n]:
        t = time.perf_counter()
        res.append(topk(c, table, q, approx))
        lat.append(time.perf_counter() - t)
    return {"recall": round(recall(res, truth[:n]), 4), "p50_ms": round(o.pct(lat, 50) * 1000, 3),
            "n": n, "counters": counters(c)}


def rebuild():
    """The real mover: dbms_vector.rebuild_index. Watch counters, then re-sweep both indexes."""
    c = o.connect()
    val(c, "SET SESSION ob_query_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_idle_timeout = 3600000000")
    out = {"before": counters(c)}
    print(f"[rebuild] counters before: {out['before']}")
    for table in ("v_hnsw", "v_ivf"):
        t0 = time.perf_counter()
        try:
            val(c, f"CALL dbms_vector.rebuild_index('vi', '{table}')")
            msg = "ok"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
        dt = time.perf_counter() - t0
        out.setdefault("calls", []).append({"table": table, "msg": msg, "s": round(dt, 1)})
        print(f"[rebuild] CALL dbms_vector.rebuild_index('vi', '{table}'): {msg} after {dt:.1f} s")
    deadline = time.perf_counter() + 900
    ids = {"v_hnsw": "503340", "v_ivf": "503354"}
    while time.perf_counter() < deadline:
        cur = counters(c)
        st = {t: cur.get(i, {}) for t, i in ids.items()}
        print(f"[rebuild] t+{time.perf_counter() - (deadline - 900):5.0f} s  {st}")
        if all(v.get("snap_cnt", 0) > 0 or v.get("incr_cnt", -1) == 0 for v in st.values()):
            break
        time.sleep(10)
    out["after"] = counters(c)
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES]
    out["hnsw_after"] = {}
    for ef in (4, 16, 64, 256):
        val(c, f"SET SESSION ob_hnsw_ef_search = {ef}")
        lat, rr = [], []
        for q, _ in QUERIES:
            t = time.perf_counter()
            r = topk(c, "v_hnsw", q, True)
            lat.append(time.perf_counter() - t)
            rr.append(r)
        m = {"ef_search": ef, "p50_ms": round(o.pct(lat, 50) * 1000, 3), "p99_ms": round(o.pct(lat, 99) * 1000, 3),
             "recall": round(recall(rr, truth), 4)}
        out["hnsw_after"][str(ef)] = m
        print(f"[rebuild] HNSW ef_search={ef:>3}: {m}")
    out["ivf_after"] = {}
    for np_ in (1, 8, 128):
        val(c, f"SET SESSION ob_ivf_nprobes = {np_}")
        lat, rr = [], []
        for q, _ in QUERIES:
            t = time.perf_counter()
            r = topk(c, "v_ivf", q, True)
            lat.append(time.perf_counter() - t)
            rr.append(r)
        m = {"nprobes": np_, "p50_ms": round(o.pct(lat, 50) * 1000, 3), "recall": round(recall(rr, truth), 4)}
        out["ivf_after"][str(np_)] = m
        print(f"[rebuild] IVF nprobes={np_:>3}: {m}")
    res, m = bench(c, "v_flat", approx=False)
    out["exact_after"] = m
    print(f"[rebuild] exact scan re-measured: {m}")
    c.close()
    RES["rebuild"] = out
    save()


def manual_refresh():
    """Force the incremental part into the snapshot with dbms_vector.refresh_index, then re-sweep."""
    c = o.connect()
    val(c, "SET SESSION ob_query_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_timeout = 3600000000")
    val(c, "SET SESSION ob_trx_idle_timeout = 3600000000")
    out = {"before": counters(c), "calls": []}
    print(f"[manual] counters before: {out['before']}")
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES]
    for idx, table in (("vi", "v_hnsw"), ("vi", "v_ivf")):
        t0 = time.perf_counter()
        try:
            val(c, f"CALL dbms_vector.refresh_index('{idx}', '{table}')")
            msg = f"returned after {time.perf_counter() - t0:.1f} s"
        except Exception as e:  # noqa: BLE001
            msg = f"after {time.perf_counter() - t0:.1f} s -> {e}"
        print(f"[manual] CALL dbms_vector.refresh_index('{idx}', '{table}'): {msg}")
        out["calls"].append({"table": table, "msg": msg, "s": round(time.perf_counter() - t0, 1)})
        deadline = time.perf_counter() + 600
        while time.perf_counter() < deadline:
            cur = counters(c)
            st = cur.get(str({"v_hnsw": 503340, "v_ivf": 503354}[table]), {})
            if st.get("snap_cnt", 0) > 0 or (st.get("incr_cnt", -1) == 0 and st.get("vbitmap_cnt", -1) == 0):
                break
            time.sleep(2)
        out[f"counters_after_{table}"] = counters(c)
        print(f"[manual] counters after {table}: {out[f'counters_after_{table}']}")
    val(c, "SET SESSION ob_hnsw_ef_search = 64")
    out["hnsw_after"] = {}
    for ef in (4, 16, 64, 256):
        res, m = bench(c, "v_hnsw", approx=True) if False else (None, None)
        val(c, f"SET SESSION ob_hnsw_ef_search = {ef}")
        lat, rr = [], []
        for q, _ in QUERIES:
            t = time.perf_counter()
            r = topk(c, "v_hnsw", q, True)
            lat.append(time.perf_counter() - t)
            rr.append(r)
        m = {"ef_search": ef, "p50_ms": round(o.pct(lat, 50) * 1000, 3), "p99_ms": round(o.pct(lat, 99) * 1000, 3),
             "recall": round(recall(rr, truth), 4), "qps_1thread": round(1 / (sum(lat) / len(lat)), 1)}
        out["hnsw_after"][str(ef)] = m
        print(f"[manual] after refresh, HNSW ef_search={ef:>3}: {m}")
    out["ivf_after"] = {}
    for np_ in (1, 8, 128):
        val(c, f"SET SESSION ob_ivf_nprobes = {np_}")
        lat, rr = [], []
        for q, _ in QUERIES:
            t = time.perf_counter()
            r = topk(c, "v_ivf", q, True)
            lat.append(time.perf_counter() - t)
            rr.append(r)
        m = {"nprobes": np_, "p50_ms": round(o.pct(lat, 50) * 1000, 3), "recall": round(recall(rr, truth), 4)}
        out["ivf_after"][str(np_)] = m
        print(f"[manual] after refresh, IVF nprobes={np_:>3}: {m}")
    res, m = bench(c, "v_flat", approx=False)
    out["exact_after"] = m
    print(f"[manual] exact scan re-measured: {m}")
    c.close()
    RES["manual_refresh"] = out
    save()


def watch(max_s=900.0):
    """Record the first AUTOMATIC refresh of the HNSW index (the <vidx>_refresh scheduler job, every 600 s)."""
    c = o.connect()
    val(c, "SET SESSION ob_query_timeout = 600000000")
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "events": []}
    k = c.cursor()
    k.execute("SELECT object_id, object_name FROM oceanbase.DBA_OBJECTS WHERE object_name IN ('v_hnsw', 'v_ivf', 'v_async') "
              "AND object_type = 'BASE TABLE'")
    ids = {name: oid for oid, name in k.fetchall()}
    out["data_table_ids"] = ids
    k.execute("SELECT JOB_NAME, JOB_ACTION, START_DATE, REPEAT_INTERVAL, RUN_COUNT FROM oceanbase.DBA_SCHEDULER_JOBS WHERE JOB_NAME LIKE '%_refresh' OR JOB_NAME LIKE '%_rebuild'")
    out["scheduler_jobs"] = [[str(x) for x in r] for r in k.fetchall()]
    truth = [topk(c, "v_flat", q, approx=False) for q, _ in QUERIES]
    out["before"] = {"hnsw_ef64": quick(c, "v_hnsw", True, truth, setting="SET SESSION ob_hnsw_ef_search = 64"),
                     "ivf_nprobes8": quick(c, "v_ivf", True, truth, setting="SET SESSION ob_ivf_nprobes = 8")}
    print(f"[watch] started {out['started']}; data table ids {ids}")
    print(f"[watch] before: HNSW ef64 {out['before']['hnsw_ef64']['recall']} recall / {out['before']['hnsw_ef64']['p50_ms']} ms; "
          f"IVF nprobes8 {out['before']['ivf_nprobes8']['recall']} / {out['before']['ivf_nprobes8']['p50_ms']} ms")
    last, t0, after_done = None, time.perf_counter(), False
    while time.perf_counter() - t0 < max_s:
        cur = counters(c)
        stamp = {"t_s": round(time.perf_counter() - t0, 1), "clock": time.strftime("%H:%M:%S")}
        key = {k2: cur.get(str(v)) for k2, v in ids.items()}
        if key != last:
            last = key
            out["events"].append({**stamp, **key})
            print(f"[watch] t+{stamp['t_s']:6.1f} s {stamp['clock']}  {key}")
            k.execute("SELECT JOB_NAME, RUN_COUNT FROM oceanbase.DBA_SCHEDULER_JOBS WHERE JOB_NAME LIKE '%_refresh'")
            print("[watch]   refresh jobs:", k.fetchall())
        hn = cur.get(str(ids.get("v_hnsw")), {})
        if not after_done and hn.get("snap_cnt", 0) >= N and hn.get("incr_cnt", 0) == 0:
            after_done = True
            time.sleep(3)
            val(c, "SET SESSION ob_hnsw_ef_search = 64")
            out["after"] = {"hnsw_ef64": quick(c, "v_hnsw", True, truth, setting="SET SESSION ob_hnsw_ef_search = 64")}
            a = out["after"]["hnsw_ef64"]
            print(f"[watch] after the automatic refresh: HNSW ef64 {a['recall']} recall / {a['p50_ms']} ms  (t+{time.perf_counter() - t0:.1f} s)")
            break
        time.sleep(1)
    out["snapshot_built_within_window"] = after_done
    c.close()
    RES["auto_refresh"] = out
    save()


def save():
    with open(os.path.join(HERE, "results", "e3_vector.json"), "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)


def main():
    parts = [a.lower() for a in sys.argv[1:]] or ["all"]
    path = os.path.join(HERE, "results", "e3_vector.json")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    if os.path.exists(path) and "all" not in parts:
        RES.update(json.load(open(path, encoding="utf-8")))
    with o.KeepAlive():
        o.ensure_db()
        if "all" in parts or "load" in parts:
            load()
        if "all" in parts or "sweep" in parts:
            sweep()
        if "all" in parts or "filter" in parts:
            filt()
        if "all" in parts or "conc" in parts:
            conc()
        if "all" in parts or "async" in parts:
            async_()
        if "watch" in parts:
            watch(float(sys.argv[sys.argv.index("watch") + 1]) if len(sys.argv) > sys.argv.index("watch") + 1 and sys.argv[sys.argv.index("watch") + 1].replace(".", "").isdigit() else 900.0)
        if "manual" in parts:
            manual_refresh()
        if "rebuild" in parts:
            rebuild()
    print("saved results/e3_vector.json")


if __name__ == "__main__":
    main()
