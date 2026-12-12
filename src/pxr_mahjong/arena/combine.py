"""Combine match chunks (arena.match outputs over disjoint walls of one run) into one summary.json.

    python -m pxr_mahjong.arena.combine --out <dir> [<chunk dir> ...]      # default: <dir>/chunk*/
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pxr_mahjong.arena.summary import combine, report_lines
from pxr_mahjong.util.config import parse_args
from pxr_mahjong.util.progress import log_line


def chunk_dirs(out: Path) -> list[Path]:
    """<out>/chunk<k>/ in the order of k; SystemExit if one has no summary.json."""
    found = sorted((p for p in out.glob("chunk*") if re.fullmatch(r"chunk\d+", p.name)), key=lambda p: int(p.name[5:]))
    missing = [p.name for p in found if not (p / "summary.json").exists()]
    if missing:
        raise SystemExit(f"{out}: {missing} have no summary.json (failed or still running); name the chunks to "
                         "combine explicitly")
    return found


def combine_dirs(chunks: list[Path], out: Path, log_path: Path | None = None) -> dict:
    """Combine the chunks' summary.json into <out>/summary.json, log it and return it."""
    dst = out / "summary.json"
    if dst.exists():
        raise SystemExit(f"{dst} exists: move it away first")
    if not chunks:
        raise SystemExit(f"no chunks to combine in {out}")
    S = [json.loads((Path(c) / "summary.json").read_text()) for c in chunks]
    try:
        s = {"chunks": [str(c) for c in chunks], **combine(S)}
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(s, indent=1, default=float))
    lp = log_path or out / "combine.log"
    log_line(f"[combine] {len(chunks)} chunks, {s['walls']} walls, {s['games']} games", lp)
    for line in report_lines(s):
        log_line(line, lp)
    log_line(f"[save] {dst}", lp)
    return s


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the run's folder (summary.json goes here)")
    ap.add_argument("chunks", nargs="*", help="the chunk folders (default: <out>/chunk*)")
    a = parse_args(ap, argv)
    out = Path(a.out)
    combine_dirs([Path(c) for c in a.chunks] or chunk_dirs(out), out)


if __name__ == "__main__":
    main()
