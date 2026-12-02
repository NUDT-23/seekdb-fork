"""Probe 2: which HNSW parameters does this build accept, and where does SYNC_MODE go?"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obcli as o  # noqa: E402

c = o.connect()
k = c.cursor()


def run(label, sql):
    try:
        k.execute(sql)
        rows = k.fetchall() if k.description else ()
        print(f"OK   {label}" + (f": {rows[:3]}" if rows else ""))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {label}: [{e.args[0] if e.args else '?'}] {str(e.args[1] if len(e.args) > 1 else e)[:200]}")
        return False


run("tmp table", "DROP TABLE IF EXISTS vt")
ok_m = []
for m in (2, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 256):
    if run(f"M={m}", f"CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M={m}, EF_CONSTRUCTION=100))"):
        ok_m.append(m)
        run("  drop", "DROP TABLE vt")
print("accepted M:", ok_m)
ok_ef = []
for ef in (1, 8, 16, 32, 64, 100, 200, 500, 1000, 4000):
    if run(f"EF_CONSTRUCTION={ef}", f"CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION={ef}))"):
        ok_ef.append(ef)
        run("  drop", "DROP TABLE vt")
print("accepted EF_CONSTRUCTION:", ok_ef)
run("EF_SEARCH in WITH", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=100, EF_SEARCH=64))")
run("show create", "SHOW CREATE TABLE vt")
run("drop", "DROP TABLE vt")
run("SYNC_MODE=ASYNC", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=100, SYNC_MODE=ASYNC))")
run("  insert", "INSERT INTO vt VALUES (1, '[1,1,1,1]'), (2, '[2,2,2,2]')")
run("  index info", "SELECT SUBSTRING(other_info, LOCATE('sync_mode', other_info), 60) FROM oceanbase.__all_virtual_vector_index_info")
run("drop", "DROP TABLE vt")
run("SYNC_MODE=IMMEDIATE", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=100, SYNC_MODE=IMMEDIATE))")
run("drop", "DROP TABLE vt")
run("heap table (no primary key) + HNSW", "CREATE TABLE vt(emb VECTOR(4), c INT, VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=16, EF_CONSTRUCTION=100))")
run("  insert", "INSERT INTO vt VALUES ('[1,1,1,1]', 1), ('[2,2,2,2]', 2)")
run("  index info", "SELECT SUBSTRING(other_info, LOCATE('sync_mode', other_info), 40) FROM oceanbase.__all_virtual_vector_index_info")
run("  approx", "SELECT * FROM vt ORDER BY l2_distance(emb, '[1,1,1,1]') APPROXIMATE LIMIT 1")
run("drop", "DROP TABLE vt")
run("HNSW_SQ", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW_SQ, M=16, EF_CONSTRUCTION=100))")
run("drop", "DROP TABLE vt")
run("HNSW_BQ", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW_BQ, M=16, EF_CONSTRUCTION=100))")
run("drop", "DROP TABLE vt")
run("IVF_PQ", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=IVF_PQ, NLIST=4))")
run("drop", "DROP TABLE vt")
run("IVF_FLAT NLIST values", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=IVF_FLAT, NLIST=4))")
run("drop", "DROP TABLE vt")
run("DISTANCE=INNER_PRODUCT", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=INNER_PRODUCT, TYPE=HNSW, M=16, EF_CONSTRUCTION=100))")
run("drop", "DROP TABLE vt")
run("DISTANCE=COSINE", "CREATE TABLE vt(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=COSINE, TYPE=HNSW, M=16, EF_CONSTRUCTION=100))")
run("drop", "DROP TABLE vt")
run("variables", "SHOW VARIABLES LIKE 'ob_hnsw%'")
run("variables nprobes", "SHOW VARIABLES LIKE 'ob_ivf%'")
run("parameters vector", "SHOW PARAMETERS LIKE 'vector%'")
c.close()
