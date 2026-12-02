"""E2 - transactions and concurrency on seekdb: isolation levels, snapshot vs current reads,
row-lock waits, lock timeout, deadlock, and what happens when two sessions write the same row.

Usage: python -I -X utf8 e2_txn.py   (instance up)
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

res = {}


def new(iso=None):
    c = o.connect(autocommit=False)
    if iso:
        c.cursor().execute(f"SET SESSION TRANSACTION ISOLATION LEVEL {iso}")
    return c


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


def dump(c, title, sql, max_rows=6):
    print(f"    -- {title}")
    try:
        k = c.cursor()
        k.execute(sql)
        cols = [d[0] for d in k.description]
        rows = k.fetchall()
        named = {c.lower() for c in (
            "trans_id", "trx_id", "session_id", "type", "id1", "id2", "id3", "lmode", "request", "ctime", "block",
            "tablet_id", "rowkey", "expired_time", "time_after_recv", "report_time", "cycle_size", "role", "victim",
            "event_id", "detector_id", "module", "visitor", "object", "extra_name1", "extra_value1", "extra_name2",
            "extra_value2", "extra_name3", "extra_value3", "priority", "priority_level", "create_time")}
        keep = [i for i, col in enumerate(cols) if i < 12 or col.lower() in named]
        print("       columns:", cols)
        for r in rows[:max_rows]:
            print("       ", " | ".join(f"{cols[i]}={str(r[i])[:46]}" for i in keep))
        print(f"       ({len(rows)} rows)")
        return {"cols": cols, "rows": [[str(v) for v in r] for r in rows[:max_rows]], "n": len(rows)}
    except Exception as e:  # noqa: BLE001
        print("       ERR", e)
        return {"error": str(e)}


def t0():
    print("[T0] isolation levels a session can ask for (the hyphenated spellings READ-COMMITTED etc. are a syntax error here)")
    out = []
    for iso in ("READ UNCOMMITTED", "READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"):
        c = o.connect()
        err, _ = attempt(c, f"SET SESSION TRANSACTION ISOLATION LEVEL {iso}")
        got = val(c, "SELECT @@transaction_isolation")[0][0]
        print(f"    {iso:<17} -> {'OK' if not err else err}, @@transaction_isolation = {got}")
        out.append({"requested": iso, "error": err, "effective": got})
        c.close()
    c = o.connect()
    print(f"    server default: @@global.transaction_isolation = {val(c, 'SELECT @@global.transaction_isolation')[0][0]}")
    res["T0"] = out


def t1():
    print("[T1] snapshot read vs current read for all four levels: A opens a transaction and reads row 1, then B updates and commits row 1")
    out = []
    for iso in ("READ UNCOMMITTED", "READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"):
        c = o.connect()
        val(c, "UPDATE e2 SET v = 0 WHERE id = 1")
        a = new(iso)
        val(a, "BEGIN")
        v0 = val(a, "SELECT v FROM e2 WHERE id = 1")[0][0]
        b = o.connect()
        val(b, "UPDATE e2 SET v = v + 1 WHERE id = 1")
        v_plain = val(a, "SELECT v FROM e2 WHERE id = 1")[0][0]
        err, _ = attempt(a, "SELECT v FROM e2 WHERE id = 1 FOR UPDATE")
        v_lock = val(a, "SELECT v FROM e2 WHERE id = 1 FOR UPDATE")[0][0] if err is None else err
        print(f"    {iso:<15}: A first read={v0}; after B committed +1 -> A plain SELECT sees {v_plain}; "
              f"A 'SELECT ... FOR UPDATE' sees {v_lock}")
        out.append({"isolation": iso, "first_read": v0, "plain_read_after_b_commit": v_plain, "locking_read": v_lock})
        a.commit(); a.close(); b.close(); c.close()
    res["T1"] = out


def t2():
    print("[T2] two writers on one row: A updates row 2 and holds the transaction, B updates the same row")
    c = o.connect()
    val(c, "UPDATE e2 SET v = 0 WHERE id = 2")
    a = new()
    val(a, "BEGIN")
    val(a, "UPDATE e2 SET v = v + 1 WHERE id = 2")
    seen = {}
    b = o.connect()          # a third connection only to look at the lock table
    box = {}

    def worker():
        bb = new()
        val(bb, "BEGIN")
        err, wait = attempt(bb, "UPDATE e2 SET v = v + 10 WHERE id = 2")
        box.update(err=err, wait=wait)
        bb.commit()
        bb.close()

    th = threading.Thread(target=worker)
    th.start()
    time.sleep(1.0)
    seen["V$OB_LOCKS"] = dump(b, "oceanbase.V$OB_LOCKS while B is waiting", "SELECT * FROM oceanbase.V$OB_LOCKS")
    seen["INNODB_TRX"] = dump(b, "information_schema.INNODB_TRX", "SELECT * FROM information_schema.INNODB_TRX")
    seen["trans_lock_stat"] = dump(b, "oceanbase.__all_virtual_trans_lock_stat",
                                   "SELECT * FROM oceanbase.__all_virtual_trans_lock_stat")
    v_third = val(b, "SELECT v FROM e2 WHERE id = 2")[0][0]
    time.sleep(1.0)
    a.commit()
    th.join(timeout=30)
    v_after = val(b, "SELECT v FROM e2 WHERE id = 2")[0][0]
    print(f"    B's UPDATE blocked for {box['wait']:.2f} s (A released the lock at ~2.0 s), error={box['err']}; "
          f"third session read v={v_third} while A was uncommitted; after both committed v={v_after}")
    res["T2"] = {"b_wait_s": round(box["wait"], 2), "b_error": box["err"], "third_session_saw": v_third, "final": v_after,
                 "locks_while_waiting": seen}
    a.close(); b.close(); c.close()


def t3():
    print("[T3] lock wait timeout: A holds row 3, B waits with ob_trx_lock_timeout = 1 s")
    c = o.connect()
    val(c, "UPDATE e2 SET v = 0 WHERE id = 3")
    a = new()
    val(a, "BEGIN")
    val(a, "UPDATE e2 SET v = v + 1 WHERE id = 3")
    bb = new()
    val(bb, "SET SESSION ob_trx_lock_timeout = 1000000")
    val(bb, "BEGIN")
    err, wait = attempt(bb, "UPDATE e2 SET v = v + 10 WHERE id = 3")
    v_a = val(a, "SELECT v FROM e2 WHERE id = 3 FOR UPDATE")[0][0]
    a.rollback()
    v_b = val(bb, "SELECT v FROM e2 WHERE id = 3")[0][0]
    print(f"    B got after {wait:.2f} s: {err}")
    print(f"    after B's error: A still holds its uncommitted value {v_a} (read by A itself); A rolled back -> B sees {v_b}")
    res["T3"] = {"wait_s": round(wait, 2), "error": err, "a_value_before_rollback": v_a, "after_rollback": v_b}
    bb.close(); a.close(); c.close()


def t4():
    print("[T4] deadlock: A holds row 4, B holds row 5, then A wants row 5 and B wants row 4")
    c = o.connect()
    val(c, "UPDATE e2 SET v = 0 WHERE id IN (4, 5)")
    dump(c, "_lcl_op_interval (deadlock / lock-wait check period)", "SHOW PARAMETERS LIKE '_lcl_op_interval'")
    a, b = new(), new()
    val(a, "BEGIN"); val(b, "BEGIN")
    val(a, "UPDATE e2 SET v = v + 1 WHERE id = 4")
    val(b, "UPDATE e2 SET v = v + 1 WHERE id = 5")
    box = {}

    def a_wants():
        box["a_err"], box["a_wait"] = attempt(a, "UPDATE e2 SET v = v + 1 WHERE id = 5")

    th = threading.Thread(target=a_wants)
    th.start()
    time.sleep(0.5)
    t0 = time.perf_counter()
    b_err, b_wait = attempt(b, "UPDATE e2 SET v = v + 1 WHERE id = 4")
    th.join(timeout=30)
    print(f"    B (the second waiter, closes the cycle): waited {b_wait:.2f} s -> {b_err}")
    print(f"    A (was waiting on B): waited {box['a_wait']:.2f} s -> {box['a_err']}")
    hist = dump(c, "oceanbase.DBA_OB_DEADLOCK_EVENT_HISTORY (newest first)",
                "SELECT * FROM oceanbase.DBA_OB_DEADLOCK_EVENT_HISTORY ORDER BY 1 DESC", max_rows=1)
    a.rollback(); b.rollback()
    v4, v5 = val(c, "SELECT v FROM e2 WHERE id = 4")[0][0], val(c, "SELECT v FROM e2 WHERE id = 5")[0][0]
    print(f"    both rolled back -> v(4)={v4}, v(5)={v5}")
    res["T4"] = {"b_wait_s": round(b_wait, 2), "b_error": b_err, "a_wait_s": round(box["a_wait"], 2), "a_error": box["a_err"],
                 "history": hist}
    a.close(); b.close(); c.close()


def t5():
    print("[T5] two sessions update the same row after A has read it (read-then-write)")
    out = []
    c = o.connect()
    for iso in ("READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"):
        val(c, "UPDATE e2 SET v = 0 WHERE id = 6")
        a = new(iso)
        val(a, "BEGIN")
        v0 = val(a, "SELECT v FROM e2 WHERE id = 6")[0][0]
        b = o.connect()
        val(b, "UPDATE e2 SET v = 100 WHERE id = 6")
        err, _ = attempt(a, "UPDATE e2 SET v = v + 1 WHERE id = 6")
        a.commit()
        v = val(c, "SELECT v FROM e2 WHERE id = 6")[0][0]
        print(f"    {iso:<15}: A read {v0}; B set v=100 and committed; A's 'v = v + 1' -> {err or 'no error'}; final v={v}")
        out.append({"isolation": iso, "a_read": v0, "a_update": err or "ok", "final": v})
        a.close(); b.close()
    # same, but A reads with FOR UPDATE first: B then has to wait for A
    val(c, "UPDATE e2 SET v = 0 WHERE id = 7")
    a = new("REPEATABLE READ")
    val(a, "BEGIN")
    v_lock = val(a, "SELECT v FROM e2 WHERE id = 7 FOR UPDATE")[0][0]
    box = {}
    b = o.connect()

    def worker():
        box["err"], box["wait"] = attempt(b, "UPDATE e2 SET v = 100 WHERE id = 7")

    th = threading.Thread(target=worker)
    th.start()
    time.sleep(1.0)
    val(a, "UPDATE e2 SET v = v + 1 WHERE id = 7")
    v_own = val(a, "SELECT v FROM e2 WHERE id = 7")[0][0]
    a.commit()
    th.join(timeout=30)
    v = val(c, "SELECT v FROM e2 WHERE id = 7")[0][0]
    print(f"    RR + FOR UPDATE: A locked row 7 (read {v_lock}); B's UPDATE waited {box['wait']:.2f} s (error={box['err']}); "
          f"A's own later read saw {v_own}; A committed, then B applied 100 -> final v={v}")
    out.append({"isolation": "REPEATABLE READ + FOR UPDATE", "b_wait_s": round(box["wait"], 2), "b_error": box["err"],
                "a_own_read": v_own, "final": v})
    res["T5"] = out
    a.close(); b.close(); c.close()


def t6():
    print("[T6] statement rollback vs transaction rollback")
    c = o.connect()
    val(c, "DROP TABLE IF EXISTS e2b")
    val(c, "CREATE TABLE e2b(id BIGINT PRIMARY KEY, v INT)")
    val(c, "INSERT INTO e2b VALUES (1, 1)")
    a = new()
    val(a, "BEGIN")
    err1, _ = attempt(a, "INSERT INTO e2b VALUES (1, 99)")
    val(a, "INSERT INTO e2b VALUES (2, 2)")
    a.commit()
    n = val(c, "SELECT COUNT(*) FROM e2b")[0][0]
    print(f"    BEGIN; duplicate-key insert -> {err1}; INSERT (2,2) -> ok; COMMIT -> table has {n} rows "
          f"(a failed statement is rolled back alone, the transaction goes on)")
    val(a, "BEGIN")
    val(a, "INSERT INTO e2b VALUES (3, 3)")
    a.rollback()
    n = val(c, "SELECT COUNT(*) FROM e2b")[0][0]
    print(f"    BEGIN; INSERT (3,3); ROLLBACK -> table has {n} rows")
    res["T6"] = {"dup_key_error": err1, "rows_after_commit": n}
    a.close(); c.close()


def main():
    with o.KeepAlive():
        o.ensure_db()
        c = o.connect()
        val(c, "DROP TABLE IF EXISTS e2")
        val(c, "CREATE TABLE e2(id BIGINT PRIMARY KEY, v INT)")
        c.cursor().executemany("INSERT INTO e2 VALUES (%s, %s)", [(i, 0) for i in range(1, 9)])
        c.close()
        for step in (t0, t1, t2, t3, t4, t5, t6):
            try:
                step()
            except Exception as e:  # noqa: BLE001
                print(f"    step {step.__name__} aborted: {e!r}")
                res[step.__name__ + "_aborted"] = repr(e)
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    with open(os.path.join(here, "results", "e2_txn.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print("saved results/e2_txn.json")


if __name__ == "__main__":
    main()
