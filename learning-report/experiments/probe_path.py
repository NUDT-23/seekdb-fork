"""Is the slowness in the request path, the response path, or the write itself?"""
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


def t(label, sql, n=3):
    best = []
    for i in range(n):
        text = sql(i) if callable(sql) else sql
        t0 = time.perf_counter()
        cur.execute(text)
        r = cur.fetchall() if cur.description else ()
        best.append((time.perf_counter() - t0) * 1000)
    print(f"{label:<58} request={len(text):>7} B  " + "  ".join(f"{x:8.2f}" for x in best) + " ms")


t("SELECT 1", "SELECT 1", 10)
for kb in (1, 4, 16, 64, 256):
    t(f"SELECT with a {kb} KB comment (big request, tiny result)", "SELECT /* " + "a" * (kb * 1024) + " */ 1")
cur.executemany("INSERT INTO e1z VALUES (%s, 's', %s)", [(i, "p" * 100) for i in range(20000)])
cur.execute("COMMIT") if False else None
t("SELECT 200 rows (~24 KB result)", "SELECT * FROM e1z WHERE id < 200")
t("SELECT 2000 rows (~240 KB result)", "SELECT * FROM e1z WHERE id < 2000")
t("SELECT 20000 rows (~2.4 MB result)", "SELECT id, pad FROM e1z WHERE id < 20000")
t("COUNT(*) over 20000 rows", "SELECT COUNT(*) FROM e1z", 5)
base = 1000000
t("INSERT 1 row (literal)", lambda i: f"INSERT INTO e1z VALUES ({base + i}, 's', '')", 3)
for n in (10, 50, 100):
    vals = ",".join(f"({base + n * 10 + i}, 's', '')" for i in range(n))
    t(f"INSERT {n} rows as one literal statement (autocommit)", lambda i, vals=vals, n=n: f"INSERT INTO e1z VALUES {vals.replace('(', '(').replace(str(base + n * 10), str(base + n * 10 + i * 1000), 1)}", 2)
t("INSERT 100 rows via INSERT ... SELECT (tiny request)", lambda i: f"INSERT INTO e1z SELECT id + {3000000 + i * 100000}, tag, pad FROM e1z WHERE id < 100", 3)
t("DELETE the 100 rows just inserted", "DELETE FROM e1z WHERE id >= 3000000", 1)
cur.execute("DROP TABLE e1z")
conn.close()
