"""Worker-process caps: MAC_MAX_PROCS on macOS, else the CPU quota (a Linux cgroup's cpu.max, which os.cpu_count()
does not reflect in a container)."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

MAC_MAX_PROCS = 6


def cpu_quota(cgroup: Path = Path("/sys/fs/cgroup")) -> float:
    """The CPUs this process may use: the cgroup v2 / v1 quota if set, else the CPUs it may run on."""
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()[:2]
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        try:
            quota = int((cgroup / "cpu" / "cpu.cfs_quota_us").read_text())
            if quota > 0:
                return quota / int((cgroup / "cpu" / "cpu.cfs_period_us").read_text())
        except (OSError, ValueError):
            pass
    if hasattr(os, "sched_getaffinity"):
        return float(len(os.sched_getaffinity(0)))
    return float(os.cpu_count() or 1)


def max_procs() -> int:
    """The default cap of worker processes: MAC_MAX_PROCS on macOS, else the CPU quota rounded down (at least 1)."""
    if sys.platform == "darwin":
        return MAC_MAX_PROCS
    return max(1, math.floor(cpu_quota()))


def check_procs(procs: int, cap: int | None = None) -> None:
    """SystemExit unless 1 <= procs <= cap (default max_procs())."""
    cap = max_procs() if cap is None else cap
    if not 1 <= procs <= cap:
        raise SystemExit(f"--procs must be 1..{cap} (the cap: --max-procs; macOS: {MAC_MAX_PROCS}, else the CPU "
                         f"quota {cpu_quota():g})")
