"""Read-only Windows GPU & peer PID gate writing inside survface_btnet_campaign_20261225_v1."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .policy import CAMPAIGN_SUPPORT_DIR

PEERS = [36972, 42112]


def check_peer(out_name: str, *, min_free_mib: int = 6144) -> dict:
    CAMPAIGN_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    smi = subprocess.run(
        [
            "nvidia-smi.exe",
            "--query-gpu=name,driver_version,compute_cap,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    parts = [x.strip() for x in smi.split(",")]
    name, driver, cap, free_mib, util_pct, temp_c = parts
    apps = subprocess.run(
        ["nvidia-smi.exe", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    compute_pids = []
    python_compute = []
    for line in apps.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, pname = [x.strip() for x in line.split(",", 1)]
        pid_i = int(pid_s)
        compute_pids.append((pid_i, pname))
        if "python" in pname.lower():
            python_compute.append((pid_i, pname))
    listed = any(pid in PEERS for pid, _ in compute_pids)
    ok = (
        name == "NVIDIA GeForce GTX 1080 Ti"
        and driver == "582.78"
        and cap == "6.1"
        and int(free_mib) >= min_free_mib
        and int(util_pct) < 40
        and int(temp_c) < 80
        and not listed
        and not python_compute
    )
    rec = {
        "kst": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="milliseconds"),
        "peers": PEERS,
        "listed": listed,
        "python_compute": python_compute,
        "device": [name, driver, cap, free_mib, util_pct, temp_c],
        "min_free_mib": min_free_mib,
        "ok": ok,
    }
    target = CAMPAIGN_SUPPORT_DIR / out_name
    with target.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(
        f"peer {out_name} ok={ok} free_mib={free_mib} util={util_pct} "
        f"temp={temp_c} listed={listed} python_compute={len(python_compute)} sha={digest}",
        flush=True,
    )
    if not ok:
        raise SystemExit(1)
    return rec


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m research.btnet_campaign.peer_gate <out_filename>")
    check_peer(sys.argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
