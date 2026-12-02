"""Shared helpers for the seekdb experiments (run on Windows with the project venv)."""
import socket
import subprocess
import time

import pymysql

HOME = "/opt/seekdb-run"
PORT = 2881
MEM = "2G"
CTL = "/mnt/c/Data/projects/ob-competition-2026/finals/tools/seekdb_ctl.sh"
DISTRO = "Ubuntu24.04"
WSL = ["wsl.exe", "-d", DISTRO, "-u", "root", "--"]


def ctl(cmd, *args, timeout=200):
    """Run one command of tools/seekdb_ctl.sh inside WSL and return its output text."""
    p = subprocess.run(WSL + ["bash", CTL, HOME, str(PORT), MEM, cmd] + [str(a) for a in args],
                       capture_output=True, timeout=timeout)
    return (p.stdout + p.stderr).decode("utf-8", "replace").replace("\r", "").strip()


class KeepAlive:
    """Hold a wsl.exe session open: without one, WSL powers the whole distro off ~30 s later."""

    def __enter__(self):
        self.p = subprocess.Popen(WSL + ["sleep", "5400"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, *exc):
        self.p.kill()
        self.p.wait()


DB = "ob_exp"


def connect(autocommit=True, **kw):
    kw.setdefault("database", DB)
    return pymysql.connect(host="127.0.0.1", port=PORT, user="root", password="", charset="utf8mb4",
                           autocommit=autocommit, connect_timeout=10, read_timeout=900,
                           write_timeout=900, cursorclass=pymysql.cursors.Cursor, **kw)


def ensure_db():
    """Create the experiment database if it is missing (the instance starts empty)."""
    conn = connect(database=None)
    conn.cursor().execute(f"CREATE DATABASE IF NOT EXISTS {DB}")
    conn.close()


def port_open():
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=2):
            return True
    except OSError:
        return False


def wait_port(limit=180):
    """Return seconds until the SQL port accepts TCP connections, or None on timeout."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < limit:
        if port_open():
            return time.perf_counter() - t0
        time.sleep(0.5)
    return None


def q(cur, sql, args=None):
    cur.execute(sql, args)
    return cur.fetchall() if cur.description else ()


def one(cur, sql, args=None):
    r = q(cur, sql, args)
    return r[0][0] if r else None


def try_sql(cur, sql):
    """Run a statement that is expected to fail sometimes; return (rows, error_text)."""
    try:
        cur.execute(sql)
        return (cur.fetchall() if cur.description else ()), None
    except Exception as e:  # noqa: BLE001
        return None, f"[{e.args[0] if e.args else '?'}] {e.args[1] if len(e.args) > 1 else e}"


def start_fresh():
    out = ctl("fresh") + " | " + ctl("start")
    return out, wait_port()


def pct(values, p):
    """Nearest-rank percentile of a list of numbers."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(-(-p * len(s) // 100)) - 1))
    return s[k]
