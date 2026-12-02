"""Side-channel timing probe (does not touch the experiment's table)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

conn = o.connect(autocommit=False)
cur = conn.cursor()
cur.execute("DROP TABLE IF EXISTS e1z")
cur.execute("CREATE TABLE e1z(id BIGINT PRIMARY KEY, tag VARCHAR(32), pad VARCHAR(128))")
cur.execute("SET autocommit = 1")
PAD = "x" * 90


def timed(label, sql, args, n=5):
    lat = []
    for i in range(n):
        t = time.perf_counter()
        cur.executemany(sql, args(i))
        lat.append((time.perf_counter() - t) * 1000)
    print(f"{label}: " + " ".join(f"{x:.1f}" for x in lat) + " ms")


timed("1 row, no pad      ", "INSERT INTO e1z VALUES (%s, 'a', '')", lambda i: [(i * 1 + 1,)])
timed("100 rows, no pad    ", "INSERT INTO e1z VALUES (%s, 'a', '')", lambda i: [(1000 + i * 100 + j,) for j in range(100)])
timed("1 row, pad          ", "INSERT INTO e1z VALUES (%s, 'a', %s)", lambda i: [(2000 + i + 1, PAD)])
timed("100 rows, pad       ", "INSERT INTO e1z VALUES (%s, 'a', %s)", lambda i: [(3000 + i * 100 + j, PAD) for j in range(100)])
cur.execute("SELECT 1")
t = time.perf_counter()
for _ in range(50):
    cur.execute("SELECT 1"); cur.fetchall()
print(f"round trip: {(time.perf_counter() - t) / 50 * 1000:.2f} ms")
for sql in ("SELECT COUNT(*) AS trx FROM oceanbase.V$OB_TRANSACTION_SCHEDULERS",
            "SELECT COUNT(*) AS locks FROM oceanbase.V$OB_LOCKS",
            "SELECT id, user, command, time, state, LEFT(info, 90) AS info FROM oceanbase.V$OB_PROCESSLIST ORDER BY time DESC LIMIT 8"):
    try:
        cur.execute(sql)
        print(sql.split("FROM")[-1].strip(), "->", cur.fetchall())
    except Exception as e:  # noqa: BLE001
        print(sql, "-> ERR", e)
cur.execute("DELETE FROM e1z")
cur.execute("DROP TABLE e1z")
conn.close()
