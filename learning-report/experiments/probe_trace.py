"""Where does a slow 100-row INSERT spend its time? Uses the session trace (SHOW TRACE)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

conn = o.connect(autocommit=False)
cur = conn.cursor()
cur.execute("SET ob_enable_show_trace = ON")
cur.execute("DROP TABLE IF EXISTS e1z")
cur.execute("CREATE TABLE e1z(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
cur.execute("SET autocommit = 1")


def one(label, sql, args=None):
    cur.execute("SET ob_enable_show_trace = ON")
    t = time.perf_counter()
    if isinstance(args, list):
        cur.executemany(sql, args)
    else:
        cur.execute(sql, args)
    dt = (time.perf_counter() - t) * 1000
    print(f"\n=== {label}: {dt:.1f} ms   {sql[:110]}")
    try:
        cur.execute("SHOW TRACE")
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        print("   columns:", cols)
        # keep the spans that carry the largest elapsed time
        idx = {c: i for i, c in enumerate(cols)}
        def num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0
        key = next((c for c in ("elapsed_time", "ELAPSED_TIME", "elapsedtime") if c in idx), None)
        rows = sorted(rows, key=lambda r: -num(r[idx[key]])) if key else rows
        for r in rows[:12]:
            print("   ", " | ".join(str(v)[:90] for v in r))
        print(f"    ({len(rows)} trace rows)")
    except Exception as e:  # noqa: BLE001
        print("   SHOW TRACE failed:", e)


one("1 row   ", "INSERT INTO e1z VALUES (%s, 'a', '')", (1,))
one("2 rows  ", "INSERT INTO e1z VALUES (%s, 'a', %s)", [(11, ""), (12, "")])
one("100 rows", "INSERT INTO e1z VALUES (%s, 'a', %s)", [(1000 + i, "") for i in range(100)])
one("UPDATE 50 rows in one statement", "UPDATE e1z SET tag = 'u' WHERE id < 50")
cur.execute("BEGIN")
one("100 rows inside BEGIN", "INSERT INTO e1z VALUES (%s, 'a', %s)", [(5000 + i, "") for i in range(100)])
t = time.perf_counter(); cur.execute("COMMIT"); print(f"\n=== COMMIT: {(time.perf_counter() - t) * 1000:.1f} ms")
cur.execute("DELETE FROM e1z")
cur.execute("DROP TABLE e1z")
conn.close()
