"""Probe the vector SQL surface of this seekdb build on a tiny table (no measurements)."""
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
        print(f"OK   {label}: {rows[:4]}{' ...' if len(rows) > 4 else ''}")
        return rows
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {label}: [{e.args[0] if e.args else '?'}] {str(e.args[1] if len(e.args) > 1 else e)[:230]}")
        return None


run("drop", "DROP TABLE IF EXISTS vp")
run("vector column + functions", "CREATE TABLE vp(id BIGINT PRIMARY KEY, c INT, emb VECTOR(4))")
run("insert", "INSERT INTO vp VALUES (1, 1, '[0.1, 0.2, 0.3, 0.4]'), (2, 2, '[0.9, 0.8, 0.7, 0.6]'), (3, 1, '[0.15, 0.25, 0.35, 0.45]')")
run("exact l2", "SELECT id, l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vp ORDER BY d LIMIT 2")
run("cosine", "SELECT id, cosine_distance(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vp ORDER BY d LIMIT 2")
run("inner_product", "SELECT id, inner_product(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vp ORDER BY d DESC LIMIT 2")
run("negative_inner_product", "SELECT id, negative_inner_product(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vp ORDER BY d LIMIT 2")
run("cosine at 0 distance (same vector)", "SELECT id, cosine_distance(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vp WHERE id = 1")
run("dim mismatch", "SELECT id FROM vp WHERE l2_distance(emb, '[0.1, 0.2, 0.3]') < 1")
run("bad vector text", "SELECT id FROM vp WHERE l2_distance(emb, 'hello') < 1")
run("hnsw ddl (in create table)", "CREATE TABLE vph(id BIGINT PRIMARY KEY, c INT, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=4, EF_CONSTRUCTION=20))")
run("insert into indexed", "INSERT INTO vph SELECT * FROM vp")
run("approximate", "SELECT id FROM vph ORDER BY l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') APPROXIMATE LIMIT 2")
run("approximate with distance", "SELECT id, l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vph ORDER BY d APPROXIMATE LIMIT 2")
run("without approximate on indexed table", "SELECT id, l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') AS d FROM vph ORDER BY d LIMIT 2")
run("filtered approximate", "SELECT id FROM vph WHERE c = 2 ORDER BY l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') APPROXIMATE LIMIT 2")
run("set ef_search", "SET SESSION ob_hnsw_ef_search = 10")
run("ivf ddl", "CREATE TABLE vpi(id BIGINT PRIMARY KEY, c INT, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=IVF_FLAT, NLIST=2))")
run("insert into ivf", "INSERT INTO vpi SELECT * FROM vp")
run("approximate ivf", "SELECT id FROM vpi ORDER BY l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') APPROXIMATE LIMIT 2")
run("hnsw_sq ddl", "CREATE TABLE vps(id BIGINT PRIMARY KEY, c INT, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW_SQ, M=4, EF_CONSTRUCTION=20))")
run("vector vars", "SHOW VARIABLES LIKE '%nprobe%'")
run("vector vars 2", "SHOW VARIABLES LIKE 'ob_%index%'")
run("cosine index ddl", "CREATE TABLE vpc(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=COSINE, TYPE=HNSW, M=4, EF_CONSTRUCTION=20))")
run("inner product index ddl", "CREATE TABLE vpi2(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=INNER_PRODUCT, TYPE=HNSW, M=4, EF_CONSTRUCTION=20))")
run("async/sync option guess", "CREATE TABLE vpa(id BIGINT PRIMARY KEY, emb VECTOR(4), VECTOR INDEX vi (emb) WITH (DISTANCE=L2, TYPE=HNSW, M=4, EF_CONSTRUCTION=20, INDEX_SYNC_MODE=ASYNC))")
run("show create table", "SHOW CREATE TABLE vph")
run("index in show index", "SELECT index_name, index_type, uniqueness FROM information_schema.statistics WHERE table_schema='ob_exp' AND table_name='vph'")
run("vector index info", "SELECT * FROM oceanbase.__all_virtual_vector_index_info")
run("vector index tasks", "SELECT * FROM oceanbase.DBA_OB_VECTOR_INDEX_TASKS")
run("vector index task history", "SELECT * FROM oceanbase.DBA_OB_VECTOR_INDEX_TASK_HISTORY")
run("vector memory", "SELECT * FROM oceanbase.V$OB_VECTOR_MEMORY")
run("explain approximate", "EXPLAIN SELECT id FROM vph ORDER BY l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') APPROXIMATE LIMIT 2")
run("explain exact", "EXPLAIN SELECT id FROM vph ORDER BY l2_distance(emb, '[0.1, 0.2, 0.3, 0.4]') LIMIT 2")
for t in ("vpa", "vpi2", "vpc", "vps", "vpi", "vph", "vp"):
    run("drop " + t, f"DROP TABLE IF EXISTS {t}")
c.close()
