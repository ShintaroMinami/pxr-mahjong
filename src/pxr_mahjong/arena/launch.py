"""Run a match (arena.match) as parallel chunk processes; options other than launch's own go to each chunk.

    python -m pxr_mahjong.arena.launch --agent pxr:<weights> --opponent suzume --walls 1000 --procs 4 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from pxr_mahjong.arena.combine import combine_dirs
from pxr_mahjong.arena.match import add_match_args, check_fresh
from pxr_mahjong.arena.summary import running, running_text
from pxr_mahjong.util.config import args_config, parse_args
from pxr_mahjong.util.mp import check_procs
from pxr_mahjong.util.progress import log_line

LAUNCH_ONLY = ("walls", "offset", "out", "procs", "chunk", "every", "max_procs")   # not passed on as they are


def chunks(walls: int, offset: int, procs: int, chunk: int = 0) -> list[tuple[int, int]]:
    """(offset, walls) per chunk: `chunk` walls each, else `procs` near-equal chunks."""
    if chunk:
        return [(o, min(chunk, offset + walls - o)) for o in range(offset, offset + walls, chunk)]
    sizes = [walls // procs + (k < walls % procs) for k in range(procs)]
    offs = [offset + sum(sizes[:k]) for k in range(procs)]
    return [(o, n) for o, n in zip(offs, sizes) if n]


def forward(ap: argparse.ArgumentParser, args: argparse.Namespace, skip: tuple[str, ...] = LAUNCH_ONLY) -> list[str]:
    """The parsed options as command-line arguments, except `skip` and those left at None."""
    out = []
    for act in ap._actions:
        if act.dest in skip or act.dest in ("help", "config") or not act.option_strings:
            continue
        v, opt = getattr(args, act.dest), next(o for o in act.option_strings if o.startswith("--"))
        if act.nargs == 0:                                      # store_true / store_false
            out += [opt] if v == act.const else []
        elif v is None:
            continue
        elif isinstance(v, (list, tuple)):
            out += [opt, *map(str, v)]
        else:
            out.append(f"{opt}={v}")                            # "=" keeps a negative number a value
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_match_args(ap, launch=True)
    ap.add_argument("--procs", type=int, default=1, help="chunks (processes) when --chunk is 0")
    ap.add_argument("--chunk", type=int, default=0, help="walls per chunk (0: --procs near-equal chunks)")
    ap.add_argument("--every", type=float, default=120.0, help="seconds between the combined running results")
    ap.add_argument("--max-procs", type=int, default=None,
                    help="the cap of the processes (default: 6 on macOS, else the CPU quota, util.mp.max_procs)")
    a = parse_args(ap, argv)
    out = Path(a.out)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out / 'summary.json'} exists: move the run away first")
    parts = chunks(a.walls, a.offset, a.procs, a.chunk)
    check_procs(len(parts), a.max_procs)
    dirs = [out / f"chunk{k}" for k in range(len(parts))]
    for c in dirs:
        check_fresh(c)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        log_line(msg, out / "launch.log")
    extra = forward(ap, a)
    log(f"[launch] {len(parts)} processes x {a.threads or 'default'} threads, walls {a.offset} .. "
        f"{a.offset + a.walls - 1} in chunks {[n for _, n in parts]}, A {a.agent} vs B {a.opponent} ({a.lineup}), "
        f"flight {a.flight}" + (f"; config {args_config(a)}" if args_config(a) else ""))
    log(f"[launch] each chunk: {' '.join(extra)}")
    procs = []
    for c, (o, n) in zip(dirs, parts):
        c.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "pxr_mahjong.arena.match", "--walls", str(n), "--offset", str(o),
               "--out", str(c), *extra]
        with open(c / "stderr.log", "w") as err:
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err))
    log(f"[launch] pids {[p.pid for p in procs]}; progress in {out}/chunk*/run.log")

    def partial(c: Path) -> dict | None:
        try:
            return json.loads((c / "partial.json").read_text())
        except (OSError, json.JSONDecodeError):          # not written yet
            return None

    def now() -> str:
        partials = [p for p in map(partial, dirs) if p is not None]
        return f"{running_text(running(partials) if partials else None)} (chunks reporting {len(partials)}/{len(dirs)})"
    t0 = last = time.time()
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(2)
            failed = [k for k, p in enumerate(procs) if p.poll() not in (None, 0)]
            if failed:                                    # fail fast
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                log(f"[launch] chunks {failed} failed: the others terminated (see their stderr.log and run.log)")
                raise SystemExit(f"chunks {failed} failed (see {out}/chunk<k>/stderr.log)")
            if time.time() - last >= a.every:
                last = time.time()
                log(f"[running] {now()}; elapsed {(last - t0) / 60:.1f} min")
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        log("[launch] interrupted: the chunks terminated")
        raise
    bad = [k for k, p in enumerate(procs) if p.returncode != 0]
    if bad:
        log(f"[launch] chunks {bad} failed (see their stderr.log and run.log)")
        raise SystemExit(f"chunks {bad} failed (see {out}/chunk<k>/stderr.log)")
    log(f"[done] {(time.time() - t0) / 60:.1f} min; {now()}")
    combine_dirs(dirs, out, out / "launch.log")


if __name__ == "__main__":
    main()
