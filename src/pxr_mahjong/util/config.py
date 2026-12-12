"""Run settings from a TOML file (--config) with command-line overrides; the file's keys are the options' dest names."""
from __future__ import annotations

import argparse
import tomllib
from collections.abc import Sequence
from pathlib import Path

_SOURCE = "_config_path"


def parse_args(ap: argparse.ArgumentParser, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse argv with an added --config TOML file: the command line wins over the file, the file over defaults."""
    ap.add_argument("--config", type=Path, default=None,
                    help="a TOML file of option values (the options' dest names); the command line overrides it")
    first = argparse.ArgumentParser(add_help=False)          # --config first: required options may be in it
    first.add_argument("--config", type=Path, default=None)
    pre, _ = first.parse_known_args(argv)
    if pre.config is not None:
        cfg = tomllib.loads(pre.config.read_text())
        actions = {a.dest: a for a in ap._actions if a.dest not in ("help", "config")}
        unknown = sorted(set(cfg) - set(actions))
        if unknown:
            ap.error(f"{pre.config}: unknown keys {unknown} (options: {sorted(actions)})")
        for k in cfg:
            actions[k].required = False
        ap.set_defaults(**cfg)
    args = ap.parse_args(argv)
    for k in (cfg if pre.config is not None else ()):         # argparse checks choices on the command line only
        choices, v = actions[k].choices, getattr(args, k)
        if choices is not None and any(x not in choices for x in (v if isinstance(v, list) else [v])):
            ap.error(f"{pre.config}: {k} = {v!r} is not one of {list(choices)}")
    del args.config
    if pre.config is not None:
        setattr(args, _SOURCE, str(pre.config))
    return args


def args_config(args: argparse.Namespace) -> str | None:
    """The TOML file parse_args read for these arguments, or None."""
    return getattr(args, _SOURCE, None)
