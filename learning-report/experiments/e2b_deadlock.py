"""E2b - how long does it take until a real deadlock is reported? (repeats the T4 scenario)

Usage: python -I -X utf8 e2b_deadlock.py [rounds]
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: BLE402  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def val(c, sql):
    k = c.cursor()
    k.execute(sql)
    return k.fetchall()


def attempt(c, sql):
    t = time.perf_counter()
    try:
        val(c, sql)
        return None, time.perf_counter() - t
    except Exception as e:  # noqa: BLE001
        return f"[{e.args[0] if e.args else '?'}] {e.args[1] if len(e.args) > 1 else e}", time.perf_counter() - t


def new():
    c = o.connect(autocommit=False)
    val(c, "SET SESSION ob_query_timeout = 120000000")      # 120 s: the default 10 s statement timeout would mask the deadlock
    val(c, "SET SESSION ob_trx_lock_timeout = 115000000")
    return c


def main():
    out = []
    with o.KeepAlive():
        o.ensure_db()
        c = o.connect()
        val(c, "CREATE TABLE IF NOT EXISTS e2 (id BIGINT PRIMARY KEY, v INT)")
        for r in range(1, 5):
            try:
                val(c, f"INSERT INTO e2 VALUES ({r}, 0)")
            except Exception:  # noqa: BLE001
                pass
        val(c, "UPDATE e2 SET v = 0 WHERE id IN (4, 5)")
        for rnd in range(N):
            a, b = new(), new()
            val(a, "BEGIN")
            val(b, "BEGIN")
            val(a, "UPDATE e2 SET v = v + 1 WHERE id = 4")
            val(b, "UPDATE e2 SET v = v + 1 WHERE id = 5")
            box = {}

            def a_wants():
                box["a_err"], box["a_wait"] = attempt(a, "UPDATE e2 SET v = v + 1 WHERE id = 5")

            th = threading.Thread(target=a_wants)
            th.start()
            time.sleep(0.5)
            t_cycle = time.perf_counter()
            b_err, b_wait = attempt(b, "UPDATE e2 SET v = v + 1 WHERE id = 4")
            th.join(timeout=130)
            print(f"round {rnd + 1}: B (closes the cycle at t=0.5 s) waited {b_wait:.2f} s -> {b_err}; "
                  f"A waited {box['a_wait']:.2f} s -> {box['a_err']}")
            out.append({"round": rnd + 1, "b_wait_s": round(b_wait, 2), "b_error": b_err,
                        "a_wait_s": round(box["a_wait"], 2), "a_error": box["a_err"]})
            try:
                a.rollback()
            except Exception:  # noqa: BLE001
                pass
            try:
                b.rollback()
            except Exception:  # noqa: BLE001
                pass
            a.close()
            b.close()
        k = c.cursor()
        k.execute("SELECT * FROM oceanbase.DBA_OB_DEADLOCK_EVENT_HISTORY ORDER BY CREATE_TIME DESC")
        cols = [d[0] for d in k.description]
        rows = k.fetchall()
        print(f"DBA_OB_DEADLOCK_EVENT_HISTORY: {len(rows)} rows; columns {cols}")
        for r in rows[:6]:
            d = dict(zip(cols, r))
            print("   ", {key: str(d[key])[:60] for key in ("EVENT_ID", "DETECTOR_ID", "REPORT_TIME", "CYCLE_SIZE", "ROLE",
                                                           "CREATE_TIME", "START_DELAY_US", "MODULE", "VISITOR", "OBJECT",
                                                           "EXTRA_NAME1", "EXTRA_VALUE1", "EXTRA_NAME2", "EXTRA_VALUE2")})
        out.append({"history_cols": cols, "history_rows": [[str(v) for v in r] for r in rows[:6]]})
        c.close()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results", "e2b_deadlock.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
