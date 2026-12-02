"""Probe 4: where do the rows of each vector index live (incremental part vs snapshot), and what do the
vector_index_* parameters say they do?  Read-only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

c = o.connect()
k = c.cursor()


def run(label, sql, width=400, limit=40):
    try:
        k.execute(sql)
        rows = k.fetchall() if k.description else ()
        print(f"== {label}: {len(rows)} rows")
        for r in rows[:limit]:
            print("   ", " | ".join(str(x)[:width] for x in r))
        return rows
    except Exception as e:  # noqa: BLE001
        print(f"!! {label}: {e}")
        return ()


run("tables in ob_exp", "SELECT TABLE_NAME, TABLE_TYPE FROM information_schema.tables WHERE table_schema='ob_exp'")
rows = run("vector index info (ids)", "SELECT rowkey_vid_table_id, vid_rowkey_table_id, inc_index_table_id, vbitmap_table_id, "
            "snapshot_index_table_id, data_table_id, data_tablet_id FROM oceanbase.__all_virtual_vector_index_info")
for r in rows:
    if r[5] in (503340, 503354) or r[0] == 503349:
        k.execute("SELECT sync_info FROM oceanbase.__all_virtual_vector_index_info WHERE data_table_id = %s OR rowkey_vid_table_id = %s", (r[5], r[0]))
        for (s,) in k.fetchall():
            s = str(s)
            print(f"-- rowkey_vid={r[0]} data_table={r[5]} sync_info ({len(s)} chars):")
            print("   ", s[:1800].replace(";}", ";}\n    "))
run("vector memory", "SELECT * FROM oceanbase.V$OB_VECTOR_MEMORY")
run("index tasks", "SELECT * FROM oceanbase.DBA_OB_VECTOR_INDEX_TASKS", 120)
run("index task history", "SELECT * FROM oceanbase.DBA_OB_VECTOR_INDEX_TASK_HISTORY", 120)
run("freeze info", "SELECT * FROM oceanbase.DBA_OB_FREEZE_INFO", 80, 6)
run("major compaction", "SELECT * FROM oceanbase.DBA_OB_MAJOR_COMPACTION", 80)
run("tablet sizes (vector tables)", "SELECT SVR_IP, TABLE_ID, TABLE_TYPE, LS_ID, TABLET_ID, DATA_SIZE, REQUIRED_SIZE, "
    "REFERENCE_COUNT FROM oceanbase.__all_virtual_tablet_compaction_info WHERE tablet_id BETWEEN 203339 AND 203356", 60, 30)
run("vector parameters", "SELECT name, value, data_type, editable, cluster, tenant, info FROM oceanbase.V$OB_PARAMETERS "
    "WHERE name LIKE 'vector%' OR name LIKE '%hnsw%' OR name LIKE '%ivf%'", 900)
run("plan cache stat for vector queries", "SELECT SQL_ID, PLAN_TYPE, HIT_COUNT, EXECUTIONS_COUNT, AVG_PROCESS_TIME, "
    "SQL_TEXT FROM oceanbase.V$OB_PLAN_CACHE_PLAN_STAT WHERE SQL_TEXT LIKE '%v_hnsw%' AND SQL_TEXT NOT LIKE '%PLAN_CACHE%'", 110, 8)
c.close()
