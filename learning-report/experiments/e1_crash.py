"""E1 - crash recovery: what survives `kill -9`, what does not, and how long a restart takes.

Usage: python -I -X utf8 e1_crash.py
Requires the instance to be up (tools/seekdb_ctl.sh start) on a FRESH data directory.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

BATCH, ROWS, TAGS = 100, 100, "abcdefghijklmnopqrstuvwxyz0123456789"
res = {}


def rows_for(batch, n, start):
    return [(start + i, TAGS[(start + i) % len(TAGS)], batch) for i in range(n)]


def load(conn, n_autocommit_batches, in_one_txn=False):
    """Insert n batches of 100 rows; return (total_seconds, per-batch seconds)."""
    cur = conn.cursor()
    per = []
    t0 = time.perf_counter()
    for b in range(n_autocommit_batches):
        t1 = time.perf_counter()
        cur.executemany("INSERT INTO e1 VALUES (%s,%s,%s)", rows_for(b, BATCH, b * BATCH + 1))
        if not in_one_txn:
            cur.execute("COMMIT")
        per.append(time.perf_counter() - t1)
    if in_one_txn:
        cur.execute("COMMIT")
    return time.perf_counter() - t0, per


def main():
    with o.KeepAlive():
        o.ensure_db()
        conn = o.connect()
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS e1")
        cur.execute("CREATE TABLE e1(id BIGINT PRIMARY KEY, tag VARCHAR(32), batch INT)")

        # --- 1. committed writes: 30 autocommit batches vs the same 30 batches in ONE transaction
        with o.connect(autocommit=False) as c1:
            c1.cursor().execute("SET autocommit = 0")
            tot_auto, per_auto = load(c1, 30, in_one_txn=False)
        n_auto = o.one(cur, "SELECT COUNT(*) FROM e1")
        with o.connect(autocommit=False) as c2:
            cur2 = c2.cursor()
            cur2.execute("SET autocommit = 0")
            # shift ids into a second range: batches 100..129
            t0 = time.perf_counter()
            for b in range(100, 130):
                cur2.executemany("INSERT INTO e1 VALUES (%s,%s,%s)", rows_for(b, BATCH, b * BATCH + 1))
            cur2.execute("COMMIT")
            tot_one = time.perf_counter() - t0
        n_all = o.one(cur, "SELECT COUNT(*) FROM e1")
        print(f"[1] 3000 rows as 30 autocommit commits: {tot_auto*1000:.1f} ms "
              f"({per_auto and sum(per_auto)/len(per_auto)*1000:.2f} ms per 100-row commit)")
        print(f"    3000 rows in ONE transaction (30 batches): {tot_one*1000:.1f} ms")
        print(f"    rows visible: after autocommit part={n_auto}, after both={n_all}")
        res["commit_cost"] = {"autocommit_30_batches_ms": round(tot_auto * 1000, 1),
                              "per_commit_ms": round(sum(per_auto) / len(per_auto) * 1000, 2),
                              "one_txn_ms": round(tot_one * 1000, 1)}

        # --- 2. an open, uncommitted transaction with 500 rows (connection stays open)
        u = o.connect(autocommit=False)
        ucur = u.cursor()
        ucur.execute("BEGIN")
        for b in range(900, 905):
            ucur.executemany("INSERT INTO e1 VALUES (%s,%s,%s)", rows_for(b, BATCH, b * BATCH + 1))
        vis_other = o.one(cur, "SELECT COUNT(*) FROM e1 WHERE batch >= 900")
        vis_self = o.one(ucur, "SELECT COUNT(*) FROM e1 WHERE batch >= 900")
        print(f"[2] uncommitted txn holds 500 rows: other session sees {vis_other}, own session sees {vis_self}")
        res["uncommitted_visible"] = {"other_session": vis_other, "own_session": vis_self}

        # --- 3. kill -9 while that transaction is open, then restart on the SAME data directory
        before = o.one(cur, "SELECT COUNT(*) FROM e1")
        print(f"[3] rows committed before the crash: {before}")
        out = o.ctl("kill9")
        print(f"    {out}")
        t_kill = time.perf_counter()
        out = o.ctl("restart")
        wait = o.wait_port()
        print(f"    restart: {out.splitlines()[-1] if out else ''} | port listening after {wait:.1f} s")
        conn2 = o.connect()
        c = conn2.cursor()
        t0 = time.perf_counter()
        after = o.one(c, "SELECT COUNT(*) FROM e1")
        t_first = time.perf_counter() - t_kill
        n_uncommitted = o.one(c, "SELECT COUNT(*) FROM e1 WHERE batch >= 900")
        bad = o.q(c, "SELECT batch, COUNT(*) AS n FROM e1 GROUP BY batch HAVING n <> 100 ORDER BY 1 LIMIT 5")
        partial = o.q(c, "SELECT COUNT(*) FROM (SELECT batch, COUNT(*) AS n FROM e1 GROUP BY batch) t WHERE n <> 100")
        print(f"    after restart: rows={after} (before={before}), first successful query {t_first:.2f} s after kill")
        print(f"    rows of the uncommitted transaction after restart: {n_uncommitted}")
        print(f"    batches whose row count is not exactly 100: {partial if partial is not None else '?'} {bad}")
        res["crash"] = {"rows_before": before, "rows_after": after, "uncommitted_after": n_uncommitted,
                        "incomplete_batches": partial, "port_after_s": round(wait, 1),
                        "first_query_after_kill_s": round(t_first, 2)}

        # --- 4. do it again: is the restart stable, is the data stable?
        out = o.ctl("kill9")
        t_kill = time.perf_counter()
        o.ctl("restart")
        wait = o.wait_port()
        conn3 = o.connect()
        c3 = conn3.cursor()
        after2 = o.one(c3, "SELECT COUNT(*) FROM e1")
        t_first = time.perf_counter() - t_kill
        print(f"[4] second kill -9 + restart: rows={after2}, port after {wait:.1f} s, first query {t_first:.2f} s after kill")
        res["crash2"] = {"rows_after": after2, "port_after_s": round(wait, 1),
                         "first_query_after_kill_s": round(t_first, 2)}

        # --- 5. graceful stop (SIGTERM) for comparison
        out = o.ctl("stop")
        t0 = time.perf_counter()
        o.ctl("restart")
        wait = o.wait_port()
        conn4 = o.connect()
        after3 = o.one(conn4.cursor(), "SELECT COUNT(*) FROM e1")
        print(f"[5] graceful stop: {out.replace(chr(10), ' / ')} | restart: port after {wait:.1f} s, rows={after3}")
        res["graceful"] = {"stop_output": out.replace("\n", " / "), "port_after_s": round(wait, 1), "rows_after": after3}

        # --- 6. recovery evidence in the redo log / server log
        for name, pat in [("replay", "replay"), ("checkpoint", "clog_checkpoint|checkpoint_scn|do_checkpoint")]:
            lines = o.ctl("grep", pat, 6)
            print(f"[6] last '{name}' log lines:\n{lines}")
            res[name + "_log"] = lines.splitlines()[-6:]
        conn.close()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e1_crash.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved results/e1_crash.json")


if __name__ == "__main__":
    main()
