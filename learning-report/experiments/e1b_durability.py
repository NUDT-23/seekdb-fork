"""E1b - durability of commits and the cost of a commit.

Part A  how expensive one commit is: single-row autocommit, 100-row autocommit, the same rows
        inside one transaction, a bare round trip, and a rows-per-commit sweep (1 .. 10000).
Part B  crash while a loader is committing: is every commit acknowledged to the client still there?
Part C  crash right after a small and after a large write: how long does recovery take?

Note: PyMySQL only folds executemany() into ONE multi-row statement when every element of the
VALUES list is a placeholder, so all inserts below use "(%s, %s, %s)" and no literals.

Usage: python -I -X utf8 e1b_durability.py   (instance up, any data directory)
"""
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

res = {}
PAD = "x" * 90
INS = "INSERT INTO {} VALUES (%s, %s, %s)"


def stats(values):
    return {"n": len(values), "p50_ms": round(o.pct(values, 50) * 1000, 2),
            "p90_ms": round(o.pct(values, 90) * 1000, 2), "p99_ms": round(o.pct(values, 99) * 1000, 2),
            "mean_ms": round(statistics.mean(values) * 1000, 2)}


def part_a():
    conn = o.connect(autocommit=False)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS e1a")
    cur.execute("CREATE TABLE e1a(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
    cur.execute("SET autocommit = 1")
    cur.executemany(INS.format("e1a"), [(0, "w", "")] * 1)
    cur.execute("DELETE FROM e1a WHERE id = 0")

    lat = []
    for i in range(300):
        t = time.perf_counter()
        cur.execute(INS.format("e1a"), (i + 1, "a", ""))
        lat.append(time.perf_counter() - t)
    single = stats(lat)
    print(f"[A1] single-row autocommit INSERT x300: {single}")

    lat = []
    for b in range(100):
        t = time.perf_counter()
        cur.executemany(INS.format("e1a"), [(1000 + b * 100 + i, "b", "") for i in range(100)])
        lat.append(time.perf_counter() - t)
    batch = stats(lat)
    print(f"[A2] 100-row autocommit INSERT x100:  {batch}")

    lat = []
    for _ in range(300):
        t = time.perf_counter()
        cur.execute("SELECT 1")
        cur.fetchall()
        lat.append(time.perf_counter() - t)
    rtt = stats(lat)
    print(f"[A3] bare round trip (SELECT 1) x300: {rtt}")

    cur.execute("SET autocommit = 0")
    cur.execute("BEGIN")
    lat = []
    for b in range(100):
        t = time.perf_counter()
        cur.executemany(INS.format("e1a"), [(20000 + b * 100 + i, "c", "") for i in range(100)])
        lat.append(time.perf_counter() - t)
    t = time.perf_counter()
    cur.execute("COMMIT")
    final_commit = time.perf_counter() - t
    in_txn = stats(lat)
    print(f"[A4] 100-row INSERT inside ONE transaction x100, then a single COMMIT of {final_commit*1000:.2f} ms: {in_txn}")

    sweep = []
    nid = 30000
    for per_commit in (1, 10, 100, 1000, 10000):
        total = 10000
        cur.execute("SET autocommit = 1")
        t0 = time.perf_counter()
        commits = 0
        done = 0
        while done < total:
            n = min(per_commit, total - done)
            cur.executemany(INS.format("e1a"), [(nid + i, "s", "") for i in range(n)])
            nid += n
            commits += 1
            done += n
        dt = time.perf_counter() - t0
        sweep.append({"rows_per_commit": per_commit, "commits": commits, "total_ms": round(dt * 1000, 1),
                      "rows_per_s": int(total / dt)})
        print(f"[A5] 10000 rows with {per_commit:>5} rows per commit ({commits:>5} commits): {dt*1000:8.1f} ms "
              f"-> {total / dt:8.0f} rows/s")
    res["A"] = {"single_row_autocommit": single, "batch100_autocommit": batch, "round_trip": rtt,
                "batch100_in_one_txn": in_txn, "final_commit_ms": round(final_commit * 1000, 2), "sweep": sweep}
    conn.close()


def crash_and_restart(label):
    """kill -9 now, reopen the same data directory, return (seconds to first query, new connection)."""
    o.ctl("kill9")
    t0 = time.perf_counter()
    o.ctl("restart")
    o.wait_port()
    conn = o.connect()
    conn.cursor().execute("SELECT 1")
    dt = time.perf_counter() - t0
    print(f"    {label}: killed, restarted, first query answered {dt:.2f} s after the kill")
    return dt, conn


def part_b():
    conn = o.connect(autocommit=False)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS e1b")
    cur.execute("CREATE TABLE e1b(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
    conn.close()

    rows = []
    base = 0
    for rnd in range(3):
        state = {"next_batch": 0, "acked": 0, "commits": 0}
        lock = threading.Lock()

        def loader():
            c = o.connect(autocommit=True)
            k = c.cursor()
            try:
                while True:
                    b = state["next_batch"]
                    k.executemany(INS.format("e1b"), [(base + b * 100 + i, "d", PAD) for i in range(100)])
                    # the server answered OK for this autocommit statement -> these 100 rows are acknowledged
                    with lock:
                        state["acked"] += 100
                        state["commits"] += 1
                        state["next_batch"] += 1
            except Exception as e:  # noqa: BLE001 - the connection dies with the killed server, which is the point
                state["error"] = type(e).__name__

        th = threading.Thread(target=loader, daemon=True)
        th.start()
        time.sleep(3.0)
        with lock:
            acked, commits = state["acked"], state["commits"]
        t_req = time.perf_counter()
        dt, conn2 = crash_and_restart(f"[B{rnd + 1}]")
        kill_delay = time.perf_counter() - t_req
        th.join(timeout=10)
        acked_final = state["acked"]
        # only this round's id range; the table keeps the rows of the earlier rounds
        db = o.one(conn2.cursor(), "SELECT COUNT(*) FROM e1b WHERE id >= %s", (base,))
        mx = o.one(conn2.cursor(), "SELECT COALESCE(MAX(id), -1) FROM e1b")
        partial = o.one(conn2.cursor(), "SELECT COUNT(*) FROM (SELECT (id - %s) DIV 100 AS b, COUNT(*) AS n FROM e1b WHERE id >= %s GROUP BY (id - %s) DIV 100) t WHERE n <> 100", (base, base, base))
        # durability: every commit the client saw acknowledged is there;
        # atomicity: the DB may hold at most ONE further commit (the statement still in flight when the kill landed)
        durable = db >= acked
        atomic = acked_final <= db <= acked_final + 100
        print(f"    acknowledged when the kill was requested: {acked} rows ({commits} commits) | acknowledged by the end: {acked_final} "
              f"| rows of this round in DB after restart: {db}")
        print(f"    every acknowledged commit survived: {durable} | nothing half-done leaked (acked_final <= db <= acked_final+100): {atomic} "
              f"| batches with != 100 rows: {partial} | loader ended with: {state.get('error')}")
        rows.append({"round": rnd + 1, "acked_at_kill_request": acked, "commits_at_kill_request": commits,
                     "acked_final": acked_final, "db_rows_this_round": db, "durable": durable, "atomic": atomic,
                     "partial_batches": partial, "restart_s": round(dt, 2)})
        base = (mx + 100) // 100 * 100  # start above everything that is (or may be) in the table
        conn2.close()
    res["B"] = rows


def part_c():
    conn = o.connect(autocommit=True)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS e1c")
    cur.execute("CREATE TABLE e1c(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
    conn.close()
    out = {}
    for label, n_batches in (("C1_small", 30), ("C2_large", 3000)):
        conn = o.connect(autocommit=True)
        cur = conn.cursor()
        t0 = time.perf_counter()
        for b in range(n_batches):
            cur.executemany(INS.format("e1c"), [(b * 100 + i, "e", PAD) for i in range(100)])
        t_load = time.perf_counter() - t0
        # kill immediately: nothing has had time to be checkpointed or compacted on purpose
        dt, conn2 = crash_and_restart(f"[{label}] {n_batches * 100} rows loaded in {t_load:.1f} s, then kill -9 at once")
        n = o.one(conn2.cursor(), "SELECT COUNT(*) FROM e1c")
        print(f"    rows after restart: {n} (expected {n_batches * 100})")
        out[label] = {"rows_written": n_batches * 100, "load_s": round(t_load, 2), "rows_after": n, "restart_s": round(dt, 2)}
        conn2.close()
        conn.close()
        if label == "C1_small":
            t0 = time.perf_counter()
            o.ctl("stop")
            stop_s = time.perf_counter() - t0
            o.ctl("fresh")
            o.ctl("start")
            o.wait_port()
            o.ensure_db()
            c = o.connect()
            c.cursor().execute("CREATE TABLE e1c(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
            c.close()
            out[label]["graceful_stop_s"] = round(stop_s, 2)
    res["C"] = out


def main():
    parts = [a.upper() for a in sys.argv[1:]] or ["A", "B", "C"]
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "results", "e1b_durability.json")
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    if os.path.exists(path) and len(parts) < 3:  # rerun of selected parts: keep the others
        res.update(json.load(open(path, encoding="utf-8")))
    with o.KeepAlive():
        o.ensure_db()
        if "A" in parts:
            part_a()
        if "B" in parts:
            part_b()
        if "C" in parts:
            part_c()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved results/e1b_durability.json")


if __name__ == "__main__":
    main()
