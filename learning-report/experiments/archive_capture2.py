"""Archive capture 2 (2026-12-03): select-1 server-side trace, vector index scheduler
parameters (duty_time default), PALF flush stat if the view exists.
Appends to exp/results/e3_trace_explain.txt."""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e3_trace_explain.txt")
buf = io.StringIO()


def w(s=""):
    buf.write(s + "\n")
    print(s)


c = o.connect()
k = c.cursor()
k.execute("SET SESSION ob_enable_show_trace = ON")

w()
w("--- [4] SELECT 1 server-side trace (what 'select1_avg_ms' measures) ---")
k.execute("SELECT 1")
k.fetchall()
k.execute("SHOW TRACE")
for r in k.fetchall():
    w("   " + " | ".join(str(x) for x in r))

w()
w("--- [5] vector index scheduler parameters (duty_time default etc.) ---")
for sql in (
    "SHOW PARAMETERS LIKE 'vector_index_optimize_duty_time'",
    "SHOW PARAMETERS LIKE 'ob_hnsw_ef_search'",
):
    w("### " + sql)
    try:
        k.execute(sql)
        for r in k.fetchall():
            w("   " + " | ".join(str(x) for x in r))
    except Exception as e:
        w("   ERR " + str(e))

w()
w("--- [6] PALF flush stat view (if present) ---")
try:
    k.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '%LOG_STAT%'")
    names = [r[0] for r in k.fetchall()]
    w("   candidate views: " + repr(names))
    for n in names[:2]:
        try:
            k.execute(f"SELECT * FROM oceanbase.`{n}` LIMIT 3")
            cols = [d[0] for d in k.description]
            keep = [i for i, cn in enumerate(cols) if "flush" in cn.lower() or "submit" in cn.lower()]
            if keep:
                w(f"   === {n}: flush/submit columns ===")
                for row in k.fetchall():
                    w("      " + " | ".join(f"{cols[i]}={row[i]}" for i in keep))
        except Exception as e:
            w(f"   {n} ERR {e}")
except Exception as e:
    w("   ERR " + str(e))

c.close()
with open(OUT, "a", encoding="utf-8") as f:
    f.write(buf.getvalue())
print("\nappended ->", OUT)
