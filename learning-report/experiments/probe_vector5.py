"""Probe 5: column names + parameter descriptions for the vector index (read-only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

c = o.connect()
k = c.cursor()


def run(label, sql, width=400, limit=40, show_cols=True):
    try:
        k.execute(sql)
        rows = k.fetchall() if k.description else ()
        print(f"== {label}: {len(rows)} rows")
        if show_cols and k.description:
            print("    cols:", [d[0] for d in k.description])
        for r in rows[:limit]:
            print("   ", " | ".join(str(x)[:width] for x in r))
        return rows
    except Exception as e:  # noqa: BLE001
        print(f"!! {label}: {e}")
        return ()


run("param columns", "SELECT * FROM oceanbase.V$OB_PARAMETERS LIMIT 1", 60, 1)
run("vector parameters", "SELECT * FROM oceanbase.V$OB_PARAMETERS WHERE name IN "
    "('vector_index_memory_saving_mode', 'vector_index_optimize_duty_time', 'vector_memory_limit', 'vector_index_builder_thread_num', "
    "'vector_index_async_task_thread_num', 'vector_index_task_trigger_size', 'vector_index_task_trigger_interval', "
    "'vector_index_prefer_vecter_memstore_type', 'vector_index_memory_chunk_size')", 1100)
run("all vector% parameter names", "SELECT name FROM oceanbase.V$OB_PARAMETERS WHERE name LIKE '%vector%' OR name LIKE '%hnsw%' OR name LIKE '%ivf%'", 80, 80)
run("plan cache stat cols", "SELECT * FROM oceanbase.V$OB_PLAN_CACHE_PLAN_STAT LIMIT 1", 50, 1)
run("tablet compaction info cols", "SELECT * FROM oceanbase.__all_virtual_tablet_compaction_info LIMIT 1", 40, 1)
run("refresh procedure head", "SELECT * FROM oceanbase.__all_virtual_package WHERE package_name IN ('DBMS_INDEX_MANAGER', 'DBMS_VECTOR', 'DBMS_HYBRID_SEARCH')", 60, 10)
run("procedures", "SELECT * FROM oceanbase.__all_virtual_sys_package_cache WHERE package_name LIKE 'DBMS_VECTOR%' OR package_name LIKE 'DBMS_INDEX%'", 80, 40)
c.close()
