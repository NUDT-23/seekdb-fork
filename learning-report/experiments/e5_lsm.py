"""E5 - LSM observability: memtable write amplification seen through freeze/compaction/plan-cache views,
and the server-side PREPARE path.  Read-mostly; only the prepared-statement microbench writes.

Usage: python -I -X utf8 -u e5_lsm.py [mem|plan|all]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = {}
RND = __import__("random").Random(20261203)


def val(c, sql, args=None):
    k = c.cursor()
    k.execute(sql, args)
    return k.fetchall() if k.description else ()


def snapshot(c):
    st = {"clock": time.strftime("%H:%M:%S")}
    st["freeze"] = [[str(x) for x in r] for r in val(c, "SELECT * FROM oceanbase.DBA_OB_FREEZE_INFO")]
    st["major"] = [[str(x) for x in r] for r in val(c, "SELECT * FROM oceanbase.DBA_OB_MAJOR_COMPACTION")]
    try:
        st["memstore"] = [[str(x) for x in r] for r in val(c, "SELECT * FROM oceanbase.__all_virtual_tablet_memstore_info")]
    except Exception as e:  # noqa: BLE001
        st["memstore"] = str(e)
    try:
        st["sstable_cnt"] = val(c, "SELECT COUNT(*) FROM oceanbase.V$OB_SSTABLES")[0][0]
    except Exception as e:  # noqa: BLE001
        st["sstable_cnt"] = str(e)
    try:
        st["ls_replay"] = [[str(x) for x in r] for r in val(c, "SELECT * FROM oceanbase.V$OB_LOG_STAT")]
    except Exception as e:  # noqa: BLE001
        st["ls_replay"] = str(e)
    return st


def mem():
    c = o.connect()
    out = {"before": snapshot(c)}
    print(f"[e5] freeze info before: {len(out['before']['freeze'])} rows; memstore rows: "
          f"{len(out['before']['memstore']) if isinstance(out['before']['memstore'], list) else out['before']['memstore']}")
    val(c, "DROP TABLE IF EXISTS e5")
    val(c, "CREATE TABLE e5(id BIGINT PRIMARY KEY, s VARCHAR(200))")
    k = c.cursor()
    t0 = time.perf_counter()
    batch = 200
    for start in range(0, 200000, batch):
        k.executemany("INSERT INTO e5 VALUES (%s, %s)",
                      [(i, "x" * 60 + str(i)) for i in range(start, start + batch)])
    val(c, "COMMIT")
    out["insert_200k_s"] = round(time.perf_counter() - t0, 2)
    print(f"[e5] 200,000 rows inserted in {out['insert_200k_s']} s")
    out["mid"] = snapshot(c)
    print(f"[e5] freeze info after insert: {len(out['mid']['freeze'])} rows")
    try:
        t0 = time.perf_counter()
        val(c, "ALTER SYSTEM MAJOR FREEZE")
        for _ in range(300):
            time.sleep(1)
            rows = val(c, "SELECT STATUS FROM oceanbase.DBA_OB_MAJOR_COMPACTION")
            if rows and str(rows[-1][-1]).upper() == "IDLE":
                break
        out["major_freeze_s"] = round(time.perf_counter() - t0, 1)
        out["after"] = snapshot(c)
        print(f"[e5] MAJOR FREEZE finished in {out['major_freeze_s']} s; freeze rows {len(out['after']['freeze'])}")
        try:
            hist = [[str(x) for x in r] for r in val(c, "SELECT * FROM oceanbase.V$OB_TABLET_COMPACTION_HISTORY")]
            out["compaction_history_rows"] = len(hist)
            print(f"[e5] compaction history rows: {len(hist)}")
        except Exception as e:  # noqa: BLE001
            out["compaction_history_rows"] = str(e)
    except Exception as e:  # noqa: BLE001
        out["major_freeze_err"] = str(e)
        print("[e5] MAJOR FREEZE ->", e)
    c.close()
    RES["mem"] = out
    save()


def plan():
    """The same top-10 query, three sending styles: literal text (hard parse), client-side PS, server-side PS."""
    c = o.connect()
    out = {}
    val(c, "DROP TABLE IF EXISTS e5p")
    val(c, "CREATE TABLE e5p(id BIGINT PRIMARY KEY, v INT)")
    k = c.cursor()
    k.executemany("INSERT INTO e5p VALUES (%s, %s)", [(i, i % 7) for i in range(10000)])
    val(c, "COMMIT")
    vec = "[" + ",".join(f"{RND.gauss(0, 1):.4f}" for _ in range(128)) + "]"
    sql = "SELECT COUNT(*) FROM e5p WHERE v = %s"
    for i in range(20):
        k.execute(sql, (i % 7,))
        k.fetchall()
    lat = []
    for i in range(400):
        t = time.perf_counter()
        k.execute(sql, (i % 7,))
        k.fetchall()
        lat.append(time.perf_counter() - t)
    out["client_ps"] = {"p50_ms": round(o.pct(lat, 50) * 1000, 3), "p99_ms": round(o.pct(lat, 99) * 1000, 3)}
    print(f"[e5] client-side prepared (pymysql cursor.execute): {out['client_ps']}")
    # distinct literal texts: every statement is a different SQL string
    lat = []
    for i in range(400):
        t = time.perf_counter()
        k.execute(f"SELECT COUNT(*) FROM e5p WHERE v = {i % 7}")
        k.fetchall()
        lat.append(time.perf_counter() - t)
    out["literal_texts"] = {"p50_ms": round(o.pct(lat, 50) * 1000, 3), "p99_ms": round(o.pct(lat, 99) * 1000, 3)}
    print(f"[e5] distinct literal texts (2 shapes only): {out['literal_texts']}")
    # server-side PREPARE with COM_RESET_CONNECTION-like reuse: SET @v + EXECUTE
    val(c, f"PREPARE ps FROM 'SELECT COUNT(*) FROM e5p WHERE v = ?'")
    lat = []
    for i in range(400):
        t = time.perf_counter()
        k.execute("SET @x = %s", (i % 7,))
        k.execute("EXECUTE ps USING @x")
        k.fetchall()
        lat.append(time.perf_counter() - t)
    out["server_ps_2rtt"] = {"p50_ms": round(o.pct(lat, 50) * 1000, 3), "p99_ms": round(o.pct(lat, 99) * 1000, 3)}
    print(f"[e5] server PREPARE + SET + EXECUTE (2 round trips): {out['server_ps_2rtt']}")
    rows = val(c, "SELECT SQL_ID, QUERY_SQL, HIT_COUNT, EXECUTIONS, AVG_EXE_USEC FROM oceanbase.V$OB_PLAN_CACHE_PLAN_STAT "
                  "WHERE QUERY_SQL LIKE '%e5p%'")
    out["plan_cache_entries"] = [[str(x) for x in r] for r in rows]
    for r in rows:
        print("   plan:", str(r[1])[:60], "| hits", r[2], "execs", r[3], "avg_us", r[4])
    val(c, "DEALLOCATE PREPARE ps")
    c.close()
    RES["plan"] = out
    save()


def save():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "e5_lsm.json"), "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)


def main():
    parts = [a.lower() for a in sys.argv[1:]] or ["all"]
    path = os.path.join(HERE, "results", "e5_lsm.json")
    if os.path.exists(path) and "all" not in parts:
        RES.update(json.load(open(path, encoding="utf-8")))
    with o.KeepAlive():
        o.ensure_db()
        if "all" in parts or "mem" in parts:
            mem()
        if "all" in parts or "plan" in parts:
            plan()
    print("saved results/e5_lsm.json")


if __name__ == "__main__":
    main()
