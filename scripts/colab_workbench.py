"""Permanent Google Colab CPU workbench CLI for radiomics-resampling."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / ".colab_session.json"
DEFAULT_BUNDLE_PATH = REPO_ROOT / ".colab_bundle.tar.xz"
DEFAULT_SESSION = "radiomics_dev"
REMOTE_REPO_DIR = "/content/radiomics-resampling"
REMOTE_TAR_PATH = "/content/radiomics_resampling.tar.xz"
REMOTE_PYTHON_BIN_FILE = "/content/python_bin.txt"

_INCLUDED_ROOT_FILES = (".gitignore", "LICENSE", "pyproject.toml", "README.md")
_INCLUDED_TOP_DIRS = ("configs", "scripts", "src", "tests")
_EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "ENV",
    ".git",
    "build",
    "dist",
    "sandbox_runs",
    "engineering_runs",
    "data",
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _strip_remainder_dashdash(extra: Sequence[str]) -> List[str]:
    items = list(extra)
    if items and items[0] == "--":
        items = items[1:]
    return items


def build_colab_cmd(
    config_path: Path,
    subcommand: str,
    *args: str,
    session: Optional[str] = None,
) -> List[str]:
    """Construct an isolated `colab` CLI invocation scoped by `--config`."""
    cmd = ["colab", "--config", str(config_path), subcommand]
    if session:
        cmd.extend(["-s", session])
    cmd.extend(args)
    return cmd


def _run_colab(
    cmd: Sequence[str], *, check: bool = True, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        list(cmd),
        text=True,
        capture_output=capture,
        check=False,
    )
    if check and res.returncode != 0:
        detail = ""
        if capture:
            detail = f"\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}{detail}")
    return res


def _exec_remote_python(
    config_path: Path,
    session: str,
    script_body: str,
    *,
    timeout: int = 300,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix="colab_wb_") as tmpdir:
        script_path = Path(tmpdir) / "remote_task.py"
        script_path.write_text(script_body, encoding="utf-8", newline="\n")
        cmd = build_colab_cmd(
            config_path,
            "exec",
            "--timeout",
            str(timeout),
            "-f",
            str(script_path),
            session=session,
        )
        return _run_colab(cmd, check=True, capture=capture)


def build_repo_tarball(repo_root: Path, dest_tar: Path) -> Tuple[int, int, str]:
    """Package clean repository files into `.tar.xz` after verifying LF-only `.sbatch`."""
    root = repo_root.resolve()
    files: List[Tuple[Path, str]] = []

    for root_file in _INCLUDED_ROOT_FILES:
        candidate = root / root_file
        if candidate.is_file():
            files.append((candidate, root_file))

    for top_dir in _INCLUDED_TOP_DIRS:
        base = root / top_dir
        if not base.is_dir():
            continue
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            rel_posix = rel.as_posix()
            if any(part in _EXCLUDED_DIR_NAMES or part.endswith(".egg-info") or part.startswith("smoke_runs") for part in rel.parts):
                continue
            if item.suffix in {".pyc", ".pyo"}:
                continue
            if rel_posix.startswith("slurm_") and item.suffix in {".out", ".err"}:
                continue
            if item.suffix == ".sbatch":
                raw = item.read_bytes()
                if b"\r" in raw:
                    raise ValueError(f"CRLF line endings detected in Slurm script: {item}")
            files.append((item, rel_posix))

    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar, mode="w:xz") as tf:
        for src_path, arcname in sorted(files, key=lambda pair: pair[1]):
            tf.add(src_path, arcname=arcname)

    archive_bytes = dest_tar.read_bytes()
    sha256 = hashlib.sha256(archive_bytes).hexdigest()
    return len(files), len(archive_bytes), sha256


def _extract_remote_tar_script(
    *,
    expected_bytes: int,
    expected_sha256: str,
    reinstall_deps: bool,
    with_radmlbench: bool,
) -> str:
    return f"""import hashlib, json, shutil, stat, subprocess, sys, tarfile
from pathlib import Path

TAR_PATH = Path({REMOTE_TAR_PATH!r})
REPO_ROOT = Path({REMOTE_REPO_DIR!r})
EXPECTED_BYTES = {expected_bytes}
EXPECTED_SHA = {expected_sha256!r}
REINSTALL_DEPS = {bool(reinstall_deps)!r}
WITH_RADMLBENCH = {bool(with_radmlbench)!r}

raw = TAR_PATH.read_bytes()
actual_sha = hashlib.sha256(raw).hexdigest()
assert len(raw) == EXPECTED_BYTES, f"Size mismatch: {{len(raw)}} != {{EXPECTED_BYTES}}"
assert actual_sha == EXPECTED_SHA, f"SHA-256 mismatch: {{actual_sha}} != {{EXPECTED_SHA}}"
print(f"Verified tarball: {{len(raw)}} bytes, sha256={{actual_sha}}")

if REPO_ROOT.exists():
    shutil.rmtree(REPO_ROOT)
REPO_ROOT.mkdir(parents=True, exist_ok=True)

with tarfile.open(TAR_PATH, mode="r:xz") as tf:
    tf.extractall(REPO_ROOT, filter="data")

for sb in sorted((REPO_ROOT / "configs" / "slurm").glob("*.sbatch")):
    assert b"\\r" not in sb.read_bytes(), f"CRLF in {{sb}}"
    sb.chmod(sb.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
for py in sorted((REPO_ROOT / "scripts").glob("*.py")):
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

file_count = sum(1 for p in REPO_ROOT.rglob("*") if p.is_file())
print(f"Extracted {{file_count}} files into {{REPO_ROOT}}")

python_bin = sys.executable
Path({REMOTE_PYTHON_BIN_FILE!r}).write_text(python_bin, encoding="utf-8")

need_full = REINSTALL_DEPS
try:
    import radiomics_resampling, sklearn, statsmodels, xgboost, imblearn  # noqa: F401
except Exception:
    need_full = True

if need_full:
    pkgs = ["-e", f"{{REPO_ROOT}}[dev,statistics,models]"]
    if WITH_RADMLBENCH:
        pkgs.append("radmlbench>=1.1.0")
    res = subprocess.run([python_bin, "-m", "pip", "install", "-q", *pkgs], text=True, capture_output=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"pip install failed ({{res.returncode}})")
else:
    res = subprocess.run(
        [python_bin, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(REPO_ROOT)],
        text=True, capture_output=True,
    )
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"fast editable install failed ({{res.returncode}})")
    if WITH_RADMLBENCH:
        chk = subprocess.run([python_bin, "-c", "import radMLBench"], capture_output=True, text=True)
        if chk.returncode != 0:
            res2 = subprocess.run([python_bin, "-m", "pip", "install", "-q", "radmlbench>=1.1.0"], text=True, capture_output=True)
            if res2.returncode != 0:
                print(res2.stdout)
                print(res2.stderr)
                raise RuntimeError(f"radmlbench install failed ({{res2.returncode}})")

check_code = '''
import json, sys
import radiomics_resampling, pytest, sklearn, statsmodels, yaml, pandas, numpy, scipy, xgboost, imblearn
info = {{
    "python": sys.version.split()[0],
    "radiomics_resampling": getattr(radiomics_resampling, "__file__", "ok"),
    "sklearn": sklearn.__version__,
    "statsmodels": statsmodels.__version__,
    "xgboost": xgboost.__version__,
    "imblearn": imblearn.__version__,
    "pytest": pytest.__version__,
}}
try:
    import radMLBench
    info["radMLBench"] = getattr(radMLBench, "__file__", "installed")
except Exception as exc:
    info["radMLBench"] = f"NOT_INSTALLED: {{exc}}"
print("ENV_IMPORT_CHECK:", json.dumps(info, sort_keys=True))
'''
chk_res = subprocess.run([python_bin, "-c", check_code], text=True, capture_output=True)
print(chk_res.stdout.strip())
if chk_res.returncode != 0:
    print(chk_res.stderr.strip())
    raise RuntimeError(f"ENV_IMPORT_CHECK failed ({{chk_res.returncode}})")
"""


def _setup_slurm_script() -> str:
    return """import glob, os, pwd, shutil, socket, subprocess, time
from pathlib import Path

os.environ["DEBIAN_FRONTEND"] = "noninteractive"

def run(cmd, check=True, input_text=None):
    res = subprocess.run(cmd, input=input_text, text=True, capture_output=True, check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\\nSTDOUT:\\n{res.stdout}\\nSTDERR:\\n{res.stderr}")
    return res

if not all(shutil.which(b) for b in ("slurmctld", "slurmdbd", "munged", "sinfo")):
    print("Installing slurm-wlm slurmdbd mariadb-server munge...")
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "slurm-wlm", "slurmdbd", "mariadb-server", "munge"])

host = socket.gethostname()
cpus = os.cpu_count() or 0
mem_kb = 0
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith("MemTotal:"):
        mem_kb = int(line.split()[1])
        break
real_mem = int((mem_kb // 1024) * 0.85)
slurmd_c = run(["slurmd", "-C"], check=False).stdout.strip().splitlines()
hw_line = f"NodeName={host} CPUs={cpus} RealMemory={real_mem} State=UNKNOWN"
if slurmd_c and slurmd_c[0].startswith("NodeName="):
    tokens = [t for t in slurmd_c[0].split() if not t.startswith("RealMemory=") and not t.startswith("NodeName=")]
    hw_line = f"NodeName={host} {' '.join(tokens)} RealMemory={real_mem} State=UNKNOWN"

for proc in ("slurmd", "slurmctld", "slurmdbd", "munged"):
    run(["pkill", "-x", proc], check=False)
time.sleep(1)

Path("/run/mysqld").mkdir(parents=True, exist_ok=True)
mysql_pw = pwd.getpwnam("mysql")
os.chown("/run/mysqld", mysql_pw.pw_uid, mysql_pw.pw_gid)
db_client = "mariadb" if shutil.which("mariadb") else "mysql"
if run([db_client, "-e", "SELECT 1"], check=False).returncode != 0:
    if run(["service", "mariadb", "start"], check=False).returncode != 0:
        if run(["service", "mysql", "start"], check=False).returncode != 0:
            run(["/usr/sbin/mariadbd", "--user=mysql", "--daemonize"])
for _ in range(25):
    if run([db_client, "-e", "SELECT 1"], check=False).returncode == 0:
        break
    time.sleep(1)
else:
    raise RuntimeError("MariaDB failed to start within 25s")

run([db_client], input_text=\"\"\"
CREATE DATABASE IF NOT EXISTS slurm_acct_db;
CREATE USER IF NOT EXISTS 'slurm'@'localhost' IDENTIFIED BY 'slurm_smoke_pw';
ALTER USER 'slurm'@'localhost' IDENTIFIED BY 'slurm_smoke_pw';
GRANT ALL PRIVILEGES ON slurm_acct_db.* TO 'slurm'@'localhost';
FLUSH PRIVILEGES;
\"\"\")

munge_pw = pwd.getpwnam("munge")
for d, mode in (("/etc/munge", 0o700), ("/var/log/munge", 0o700), ("/var/lib/munge", 0o700), ("/run/munge", 0o755)):
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    os.chown(p, munge_pw.pw_uid, munge_pw.pw_gid)
    os.chmod(p, mode)
munge_key = Path("/etc/munge/munge.key")
if not munge_key.exists():
    munge_key.write_bytes(os.urandom(1024))
os.chown(munge_key, munge_pw.pw_uid, munge_pw.pw_gid)
os.chmod(munge_key, 0o400)
run(["su", "-s", "/bin/bash", "munge", "-c", "/usr/sbin/munged --force"])
time.sleep(1)
run(["unmunge"], input_text=run(["munge", "-n"]).stdout)

slurm_pw = pwd.getpwnam("slurm")
for d in ("/etc/slurm", "/var/spool/slurmctld", "/var/spool/slurmd", "/var/log/slurm", "/run/slurm"):
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    os.chown(p, slurm_pw.pw_uid, slurm_pw.pw_gid)

slurmdbd_conf = \"\"\"AuthType=auth/munge
DbdHost=localhost
DbdPort=6819
SlurmUser=slurm
PidFile=/run/slurm/slurmdbd.pid
LogFile=/var/log/slurm/slurmdbd.log
DebugLevel=info
StorageType=accounting_storage/mysql
StorageHost=localhost
StoragePort=3306
StorageUser=slurm
StoragePass=slurm_smoke_pw
StorageLoc=slurm_acct_db
\"\"\"
slurm_conf = f\"\"\"ClusterName=colab_smoke
SlurmctldHost={host}
SlurmctldPort=6817
SlurmdPort=6818
SlurmUser=slurm
AuthType=auth/munge
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU_Memory
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=localhost
AccountingStoragePort=6819
JobAcctGatherType=jobacct_gather/linux
JobAcctGatherFrequency=1
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldPidFile=/run/slurm/slurmctld.pid
SlurmdPidFile=/run/slurm/slurmd.pid
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
SlurmctldDebug=info
SlurmdDebug=info
ReturnToService=2
{hw_line}
PartitionName=debug Nodes={host} Default=YES MaxTime=INFINITE State=UP
\"\"\"
cgroup_conf = \"\"\"CgroupPlugin=cgroup/v1
ConstrainCores=no
ConstrainRAMSpace=no
ConstrainSwapSpace=no
ConstrainDevices=no
\"\"\"

def write_cfg(cfg_dir: Path):
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.chown(cfg_dir, slurm_pw.pw_uid, slurm_pw.pw_gid)
    for fname, body, mode in (
        ("slurmdbd.conf", slurmdbd_conf, 0o600),
        ("slurm.conf", slurm_conf, 0o644),
        ("cgroup.conf", cgroup_conf, 0o644),
    ):
        fp = cfg_dir / fname
        fp.write_text(body, encoding="utf-8")
        os.chown(fp, slurm_pw.pw_uid, slurm_pw.pw_gid)
        os.chmod(fp, mode)

write_cfg(Path("/etc/slurm"))
if Path("/etc/slurm-llnl").exists():
    write_cfg(Path("/etc/slurm-llnl"))

try:
    run(["/usr/sbin/slurmdbd"])
    for _ in range(25):
        if run(["sacctmgr", "-i", "show", "cluster"], check=False).returncode == 0:
            break
        time.sleep(1)
    else:
        raise RuntimeError("slurmdbd failed to become responsive")
    add_c = run(["sacctmgr", "-i", "add", "cluster", "colab_smoke"], check=False)
    if add_c.returncode != 0 and "already exists" not in (add_c.stdout + add_c.stderr).lower():
        raise RuntimeError(f"sacctmgr add cluster failed: {add_c.stderr}")
    run(["/usr/sbin/slurmctld"])
    time.sleep(2)
    run(["/usr/sbin/slurmd"])
    time.sleep(2)
    sinfo_out = ""
    for _ in range(20):
        res_si = run(["sinfo", "--noheader", "--format=%P|%a|%l|%D|%t"], check=False)
        sinfo_out = res_si.stdout.strip()
        if res_si.returncode == 0 and "|up|" in sinfo_out and "|idle" in sinfo_out:
            break
        run(["scontrol", "update", f"NodeName={host}", "State=RESUME"], check=False)
        time.sleep(1)
    assert "|up|" in sinfo_out and "|idle" in sinfo_out, f"Node not ready/idle: {sinfo_out}"
    print("sinfo:", sinfo_out)
    python_bin = Path("/content/python_bin.txt").read_text().strip()
    probe = run([
        python_bin, "-c",
        "import json; from radiomics_resampling.validation.slurm import probe_scheduler; "
        "ev = probe_scheduler(timeout_seconds=10); print(json.dumps(ev, sort_keys=True)); "
        "assert ev['is_healthy'] is True"
    ])
    print("PROBE_SCHEDULER:", probe.stdout.strip())
    print("SRUN_SANITY:", run(["srun", "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=2G", "hostname"]).stdout.strip())
except Exception:
    print("CGROUP_PLUGINS:", sorted(glob.glob("/usr/lib/*/slurm*/*cgroup*")))
    for lf in ("/var/log/slurm/slurmdbd.log", "/var/log/slurm/slurmctld.log", "/var/log/slurm/slurmd.log"):
        lp = Path(lf)
        if lp.exists():
            print(f"=== {lf} ===")
            print("\\n".join(lp.read_text(errors="replace").splitlines()[-40:]))
    raise
"""


def pull_remote_path(
    config_path: Path, session: str, remote_path: str, local_path: Path, *, timeout: int = 300
) -> None:
    """Download a remote file or directory cleanly to `local_path`."""
    probe_code = f"""import json, shutil, tarfile
from pathlib import Path
rp = Path({remote_path!r})
assert rp.exists(), f"Remote path does not exist: {{rp}}"
if rp.is_file():
    print("PULL_META:" + json.dumps({{"kind": "file", "path": str(rp)}}))
else:
    archive = Path("/tmp/colab_wb_pull.tar.gz")
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as tf:
        for item in sorted(rp.rglob("*")):
            if item.is_file():
                tf.add(item, arcname=item.relative_to(rp).as_posix())
    print("PULL_META:" + json.dumps({{"kind": "dir", "path": str(archive)}}))
"""
    res = _exec_remote_python(config_path, session, probe_code, timeout=timeout, capture=True)
    meta_line = [ln for ln in res.stdout.splitlines() if ln.startswith("PULL_META:")]
    if not meta_line:
        raise RuntimeError(f"Unexpected remote pull response:\n{res.stdout}\n{res.stderr}")
    meta = json.loads(meta_line[-1].split("PULL_META:", 1)[1])

    if meta["kind"] == "file":
        local_path.parent.mkdir(parents=True, exist_ok=True)
        _run_colab(build_colab_cmd(config_path, "download", meta["path"], str(local_path), session=session))
        return

    with tempfile.TemporaryDirectory(prefix="colab_pull_") as tmpdir:
        local_tar = Path(tmpdir) / "pull.tar.gz"
        _run_colab(build_colab_cmd(config_path, "download", meta["path"], str(local_tar), session=session))
        local_path.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(local_path, filter="data")


def cmd_sync(args: argparse.Namespace) -> int:
    safe_sess = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(args.session))
    bundle_path = REPO_ROOT / f".colab_bundle_{safe_sess}.tar.xz"
    try:
        count, nbytes, sha256 = build_repo_tarball(REPO_ROOT, bundle_path)
        print(f"Built local bundle ({count} files, {nbytes} bytes, sha256={sha256})")
        _run_colab(
            build_colab_cmd(
                args.config_path,
                "upload",
                str(bundle_path),
                REMOTE_TAR_PATH,
                session=args.session,
            )
        )
    finally:
        bundle_path.unlink(missing_ok=True)
    script = _extract_remote_tar_script(
        expected_bytes=nbytes,
        expected_sha256=sha256,
        reinstall_deps=getattr(args, "reinstall_deps", False),
        with_radmlbench=getattr(args, "with_radmlbench", False),
    )
    _exec_remote_python(args.config_path, args.session, script, timeout=args.timeout)
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    status_res = _run_colab(build_colab_cmd(args.config_path, "status"), check=False, capture=True)
    already_exists = any(
        args.session in line and "READY" in line for line in status_res.stdout.splitlines()
    )
    if already_exists:
        print(f"Session '{args.session}' already READY; reusing existing Colab runtime.")
    else:
        new_args: List[str] = []
        if args.high_mem:
            new_args.append("--high-mem")
        _run_colab(build_colab_cmd(args.config_path, "new", *new_args, session=args.session))

    sync_ns = argparse.Namespace(
        config_path=args.config_path,
        session=args.session,
        reinstall_deps=True,
        with_radmlbench=args.with_radmlbench,
        timeout=args.timeout,
    )
    cmd_sync(sync_ns)
    if args.with_slurm:
        _exec_remote_python(args.config_path, args.session, _setup_slurm_script(), timeout=args.timeout)
    return 0


def cmd_setup_slurm(args: argparse.Namespace) -> int:
    _exec_remote_python(args.config_path, args.session, _setup_slurm_script(), timeout=args.timeout)
    return 0


def _streaming_subproc_script(cmd_expr: str, *, err_label: str) -> str:
    return f"""import os, subprocess, sys
from pathlib import Path
py = Path({REMOTE_PYTHON_BIN_FILE!r}).read_text().strip() if Path({REMOTE_PYTHON_BIN_FILE!r}).exists() else sys.executable
cmd = {cmd_expr}
print("Running:", " ".join(cmd), flush=True)
env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(cmd, cwd={REMOTE_REPO_DIR!r}, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"{err_label} failed with {{rc}}")
"""


def cmd_run_sim(args: argparse.Namespace) -> int:
    if args.sync:
        cmd_sync(
            argparse.Namespace(
                config_path=args.config_path,
                session=args.session,
                reinstall_deps=False,
                with_radmlbench=False,
                timeout=300,
            )
        )
    ts = _timestamp()
    remote_out = f"/content/workbench_out/pre_freeze_sim_{ts}"
    local_out = Path(args.local_out) if args.local_out else (REPO_ROOT / "sandbox_runs" / "pre_freeze_simulation" / ts)
    extra = _strip_remainder_dashdash(args.extra)
    remote_script = _streaming_subproc_script(
        f'[py, "scripts/run_pre_freeze_simulation.py", "--output-dir", {remote_out!r}, *{extra!r}]',
        err_label="run_pre_freeze_simulation",
    )
    _exec_remote_python(args.config_path, args.session, remote_script, timeout=args.timeout)
    pull_remote_path(args.config_path, args.session, remote_out, local_out)
    print(f"Pulled simulation outputs to: {local_out}")
    return 0


def cmd_run_benchmark(args: argparse.Namespace) -> int:
    if args.sync:
        cmd_sync(
            argparse.Namespace(
                config_path=args.config_path,
                session=args.session,
                reinstall_deps=False,
                with_radmlbench=bool(args.with_radmlbench),
                timeout=300,
            )
        )
    ts = _timestamp()
    remote_out = f"/content/workbench_out/benchmark_{ts}"
    local_out = (
        Path(args.local_out)
        if args.local_out
        else (REPO_ROOT / "sandbox_runs" / f"colab_benchmark_{ts}")
    )
    extra = _strip_remainder_dashdash(args.extra)
    remote_script = _streaming_subproc_script(
        f'[py, "scripts/run_benchmark.py", "--output-dir", {remote_out!r}, *{extra!r}]',
        err_label="run_benchmark",
    )
    _exec_remote_python(args.config_path, args.session, remote_script, timeout=args.timeout)
    pull_remote_path(args.config_path, args.session, remote_out, local_out)
    print(f"Pulled benchmark outputs to: {local_out}")
    return 0


def cmd_run_pilot(args: argparse.Namespace) -> int:
    if args.sync:
        cmd_sync(
            argparse.Namespace(
                config_path=args.config_path,
                session=args.session,
                reinstall_deps=False,
                with_radmlbench=True,
                timeout=300,
            )
        )
    extra = _strip_remainder_dashdash(args.extra)
    dataset = "Fusco2022"
    for idx, tok in enumerate(extra):
        if tok == "--dataset" and idx + 1 < len(extra):
            dataset = extra[idx + 1]
            break
    ts = _timestamp()
    remote_out = f"/content/workbench_out/pilot_{dataset}_{ts}"
    local_out = Path(args.local_out) if args.local_out else (REPO_ROOT / "engineering_runs" / f"{dataset}_{ts}")

    if not args.with_slurm:
        remote_script = _streaming_subproc_script(
            f'[py, "scripts/run_pilot_engineering.py", "--output-dir", {remote_out!r}, *{extra!r}]',
            err_label="run_pilot_engineering",
        )
    else:
        extra_str = shlex.join(extra)
        remote_script = f"""import os, subprocess, sys, time
from pathlib import Path
py = Path({REMOTE_PYTHON_BIN_FILE!r}).read_text().strip() if Path({REMOTE_PYTHON_BIN_FILE!r}).exists() else sys.executable
env = dict(os.environ)
env["PROJECT_ROOT"] = {REMOTE_REPO_DIR!r}
env["PYTHON_BIN"] = py
env["DATASET_ID"] = {dataset!r}
env["OUTPUT_DIR"] = {remote_out!r}
env["EXTRA_PILOT_ARGS"] = {extra_str!r}
sub = subprocess.run(["sbatch", "--parsable", "--export=ALL", "configs/slurm/pilot_engineering.sbatch"], cwd={REMOTE_REPO_DIR!r}, env=env, text=True, capture_output=True, check=True)
job_id = sub.stdout.strip().split(";")[0].strip()
print(f"Submitted pilot sbatch job_id={{job_id}}", flush=True)
while True:
    sq = subprocess.run(["squeue", "-h", "-j", job_id], text=True, capture_output=True)
    if not sq.stdout.strip():
        break
    time.sleep(2)
sa_out = ""
for _ in range(25):
    sa = subprocess.run(["sacct", "--noheader", "--parsable2", "-j", job_id, "--format=JobIDRaw,State,ExitCode"], text=True, capture_output=True)
    sa_out = sa.stdout.strip()
    if any(ln.split("|")[0] == job_id and "COMPLETED" in ln for ln in sa_out.splitlines()):
        break
    time.sleep(1)
print("sacct:\\n" + sa_out)
for ext in ("out", "err"):
    fp = Path({REMOTE_REPO_DIR!r}) / f"slurm_pilot_{{job_id}}.{{ext}}"
    if fp.exists():
        print(f"=== {{fp}} ===\\n" + fp.read_text(errors="replace"))
chk = subprocess.run([py, "-c", "import sys; from radiomics_resampling.validation.slurm import validate_sacct_completion; print(validate_sacct_completion(sys.argv[1], sys.argv[2]))", job_id, sa_out], cwd={REMOTE_REPO_DIR!r}, text=True, capture_output=True)
if chk.returncode != 0:
    print(chk.stderr)
    raise RuntimeError("Pilot sbatch job did not complete cleanly")
"""
    _exec_remote_python(args.config_path, args.session, remote_script, timeout=args.timeout)
    pull_remote_path(args.config_path, args.session, remote_out, local_out)
    print(f"Pulled pilot engineering outputs to: {local_out}")
    return 0


def cmd_run_smoke(args: argparse.Namespace) -> int:
    if args.sync:
        cmd_sync(
            argparse.Namespace(
                config_path=args.config_path,
                session=args.session,
                reinstall_deps=False,
                with_radmlbench=False,
                timeout=300,
            )
        )
    ts = _timestamp()
    remote_out = f"/content/workbench_out/smoke_{ts}"
    local_out = Path(args.local_out) if args.local_out else (REPO_ROOT / "sandbox_runs" / "smoke" / ts)

    if not args.with_slurm:
        remote_script = _streaming_subproc_script(
            f'[py, "scripts/run_smoke_test.py", "--config", "configs/confirmatory_experiment.yaml", "--output-root", {remote_out!r}, "--verify-methodology", "--allow-non-slurm"]',
            err_label="run_smoke_test",
        )
    else:
        remote_script = f"""import json, os, subprocess, sys, time
from pathlib import Path
py = Path({REMOTE_PYTHON_BIN_FILE!r}).read_text().strip() if Path({REMOTE_PYTHON_BIN_FILE!r}).exists() else sys.executable
env = dict(os.environ)
env["PROJECT_ROOT"] = {REMOTE_REPO_DIR!r}
env["PYTHON_BIN"] = py
env["OUTPUT_ROOT"] = {remote_out!r}
env["VERIFY_METHODOLOGY"] = "1"
sub = subprocess.run(["sbatch", "--parsable", "--export=ALL", "configs/slurm/smoke_test.sbatch"], cwd={REMOTE_REPO_DIR!r}, env=env, text=True, capture_output=True, check=True)
job_id = sub.stdout.strip().split(";")[0].strip()
print(f"Submitted smoke sbatch job_id={{job_id}}", flush=True)
while True:
    sq = subprocess.run(["squeue", "-h", "-j", job_id], text=True, capture_output=True)
    if not sq.stdout.strip():
        break
    time.sleep(2)
sa_out = ""
for _ in range(25):
    sa = subprocess.run(["sacct", "--noheader", "--parsable2", "-j", job_id, "--format=JobIDRaw,State,ExitCode"], text=True, capture_output=True)
    sa_out = sa.stdout.strip()
    if any(ln.split("|")[0] == job_id and "COMPLETED" in ln for ln in sa_out.splitlines()):
        break
    time.sleep(1)
val = subprocess.run([
    py, "-c",
    "import json, sys; from radiomics_resampling.validation.slurm import probe_scheduler, validate_sacct_completion, validate_smoke_artifacts; "
    "p=probe_scheduler(10); s=validate_sacct_completion(sys.argv[1], sys.argv[2]); a=validate_smoke_artifacts(sys.argv[3], expected_job_id=sys.argv[1]); "
    "assert p['is_healthy']; print(json.dumps({{'probe': p, 'sacct': s, 'artifacts': a}}, indent=2, sort_keys=True))",
    job_id, sa_out, {remote_out!r}
], cwd={REMOTE_REPO_DIR!r}, text=True, capture_output=True)
print(val.stdout)
if val.returncode != 0:
    print(val.stderr)
    raise RuntimeError("Slurm smoke validation failed")
diag_dir = Path({remote_out!r}) / "diagnostics"
diag_dir.mkdir(parents=True, exist_ok=True)
(diag_dir / "slurm_validation.json").write_text(val.stdout, encoding="utf-8")
"""
    _exec_remote_python(args.config_path, args.session, remote_script, timeout=args.timeout)
    pull_remote_path(args.config_path, args.session, remote_out, local_out)
    print(f"Pulled smoke outputs to: {local_out}")
    return 0


def cmd_run_pytest(args: argparse.Namespace) -> int:
    if args.sync:
        cmd_sync(
            argparse.Namespace(
                config_path=args.config_path,
                session=args.session,
                reinstall_deps=False,
                with_radmlbench=False,
                timeout=300,
            )
        )
    extra = _strip_remainder_dashdash(args.extra) or ["-v"]
    remote_script = _streaming_subproc_script(
        f'[py, "-m", "pytest", *{extra!r}]',
        err_label="pytest on Colab",
    )
    _exec_remote_python(args.config_path, args.session, remote_script, timeout=args.timeout)
    return 0


def cmd_restart_kernel(args: argparse.Namespace) -> int:
    _run_colab(build_colab_cmd(args.config_path, "restart-kernel", session=args.session))
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    pull_remote_path(args.config_path, args.session, args.remote_path, Path(args.local_path), timeout=args.timeout)
    print(f"Downloaded {args.remote_path} -> {args.local_path}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    _run_colab(build_colab_cmd(args.config_path, "status"))
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    _run_colab(build_colab_cmd(args.config_path, "stop", session=args.session))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Permanent isolated Google Colab CPU workbench for radiomics-resampling."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Isolated colab CLI config JSON path (default: .colab_session.json).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Start or reuse Colab CPU session and install environment.")
    p_up.add_argument("--session", default=DEFAULT_SESSION)
    p_up.add_argument("--high-mem", action="store_true")
    p_up.add_argument("--with-slurm", action="store_true")
    p_up.add_argument("--with-radmlbench", action="store_true")
    p_up.add_argument("--timeout", type=int, default=300)
    p_up.set_defaults(func=cmd_up)

    p_sync = sub.add_parser("sync", help="Repackage local repo, upload tarball, and sync editable install.")
    p_sync.add_argument("--session", default=DEFAULT_SESSION)
    p_sync.add_argument("--reinstall-deps", action="store_true")
    p_sync.add_argument("--with-radmlbench", action="store_true")
    p_sync.add_argument("--timeout", type=int, default=300)
    p_sync.set_defaults(func=cmd_sync)

    p_slurm = sub.add_parser("setup-slurm", help="Install and start single-node Slurm 23.11 on Colab.")
    p_slurm.add_argument("--session", default=DEFAULT_SESSION)
    p_slurm.add_argument("--timeout", type=int, default=300)
    p_slurm.set_defaults(func=cmd_setup_slurm)

    p_sim = sub.add_parser("run-sim", help="Run pre-freeze simulation on Colab and pull outputs locally.")
    p_sim.add_argument("--session", default=DEFAULT_SESSION)
    p_sim.add_argument("--sync", action="store_true")
    p_sim.add_argument("--local-out", default=None)
    p_sim.add_argument("--timeout", type=int, default=600)
    p_sim.add_argument("extra", nargs=argparse.REMAINDER)
    p_sim.set_defaults(func=cmd_run_sim)

    p_bench = sub.add_parser("run-benchmark", help="Run paired benchmark (run_benchmark.py) on Colab and pull outputs.")
    p_bench.add_argument("--session", default=DEFAULT_SESSION)
    p_bench.add_argument("--sync", action="store_true")
    p_bench.add_argument("--with-radmlbench", action="store_true")
    p_bench.add_argument("--local-out", default=None)
    p_bench.add_argument("--timeout", type=int, default=1800)
    p_bench.add_argument("extra", nargs=argparse.REMAINDER)
    p_bench.set_defaults(func=cmd_run_benchmark)

    p_pilot = sub.add_parser("run-pilot", help="Run isolated pilot engineering benchmark on Colab and pull outputs.")
    p_pilot.add_argument("--session", default=DEFAULT_SESSION)
    p_pilot.add_argument("--sync", action="store_true")
    p_pilot.add_argument("--with-slurm", action="store_true")
    p_pilot.add_argument("--local-out", default=None)
    p_pilot.add_argument("--timeout", type=int, default=900)
    p_pilot.add_argument("extra", nargs=argparse.REMAINDER)
    p_pilot.set_defaults(func=cmd_run_pilot)

    p_smoke = sub.add_parser("run-smoke", help="Run smoke test + methodology checks on Colab.")
    p_smoke.add_argument("--session", default=DEFAULT_SESSION)
    p_smoke.add_argument("--sync", action="store_true")
    p_smoke.add_argument("--with-slurm", action="store_true")
    p_smoke.add_argument("--local-out", default=None)
    p_smoke.add_argument("--timeout", type=int, default=600)
    p_smoke.set_defaults(func=cmd_run_smoke)

    p_pt = sub.add_parser("run-pytest", help="Run pytest suite inside Colab Linux environment.")
    p_pt.add_argument("--session", default=DEFAULT_SESSION)
    p_pt.add_argument("--sync", action="store_true")
    p_pt.add_argument("--timeout", type=int, default=600)
    p_pt.add_argument("extra", nargs=argparse.REMAINDER)
    p_pt.set_defaults(func=cmd_run_pytest)

    p_pull = sub.add_parser("pull", help="Download remote file or directory from Colab session.")
    p_pull.add_argument("--session", default=DEFAULT_SESSION)
    p_pull.add_argument("--timeout", type=int, default=300)
    p_pull.add_argument("remote_path")
    p_pull.add_argument("local_path")
    p_pull.set_defaults(func=cmd_pull)

    p_status = sub.add_parser("status", help="Show active project-isolated Colab sessions.")
    p_status.add_argument("--session", default=DEFAULT_SESSION)
    p_status.set_defaults(func=cmd_status)

    p_rk = sub.add_parser("restart-kernel", help="Restart the remote Jupyter kernel cleanly.")
    p_rk.add_argument("--session", default=DEFAULT_SESSION)
    p_rk.set_defaults(func=cmd_restart_kernel)

    p_stop = sub.add_parser("stop", help="Stop only the project-isolated Colab session.")
    p_stop.add_argument("--session", default=DEFAULT_SESSION)
    p_stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
