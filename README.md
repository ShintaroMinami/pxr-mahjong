# pxr-mahjong

A riichi mahjong agent (4 players, Tenhou rules) whose policy network uses **PxR attention**: attention between
the players and the river.

## The model

- **River cells.** Each discard appends a cell with one latent part per player's point of view, written once.
- **Player states.** Each seat has a GRU state that reads the river cells by attention at every event, with
  learned relation biases (tile relations, who discarded, riichi and calls).
- **Decision.** A self-attention over the hand tokens, a global token and the read-out of every seat
  (4 x (34 kind tokens + 1 seat token)); heads score the discards, riichi, calls and passing.
- **Computed inputs.** Shanten, waits, wait points and a hand-value DP
  ([yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena)'s `run_sp`) enter the hand tokens.
- **Symmetry.** Tiles enter only as suit-agnostic classes and pairwise relations.

## Install

Python >= 3.12, [uv](https://docs.astral.sh/uv/) and a Rust toolchain. `uv sync` builds the extension in
`native/pxr_rs`; uv is required, as two dependencies come from the workspace and a git tag.

```sh
uv sync
uv run pytest
```

After changing the Rust code: `uv sync --reinstall-package pxr-rs`.

## Weights

Weights are not part of the repository. A checkpoint is a `.pt` file holding its model config. Pass its path
as `pxr:<path>`, or register it in `params/models.json` (name, file under `models/` or `PXR_MODELS`, size, md5)
and pass `pxr:<name>`.

## Play

A match on yamawake's standard split walls (each wall in every seat rotation, the same walls for both sides):

```sh
uv run python -m pxr_mahjong.arena.match --agent pxr:<checkpoint> --opponent rulebot --walls 10 --out work/try
```

- The opponent is any yamawake player spec, or `ext:<file.py>:<Class>`.
- `arena.launch` splits a match over processes; `arena.combine` merges the chunks.
- Environment: `PXR_DEVICE` (cpu, mps, cuda), `PXR_AMP` (fp32, bf16), `PXR_THREADS`, `PXR_SAMPLE=1` (sample
  instead of argmax) with `PXR_SEED`, `PXR_ROOT` (base of relative data paths).

## Layout

| Path | Content |
|---|---|
| `src/pxr_mahjong/game/` | tiles, melds, rules, actions, kyoku replay |
| `src/pxr_mahjong/features/` | a decision's inputs: event rows, hand slots, wait points, DP columns |
| `src/pxr_mahjong/model/` | `layers`, `schedule`, `reader` (P x River), `policy`, `config` |
| `src/pxr_mahjong/play/` | `PxrPlayer` (a yamawake player), external players |
| `src/pxr_mahjong/arena/` | matches and their summaries |
| `src/pxr_mahjong/util/`, `paths.py` | helpers, weight and data paths |
| `native/pxr_rs/` | Rust extension: rules, shanten, analytic features |
| `params/models.json` | the weights' manifest |
| `tests/` | pytest |

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Model weights are released under
CC BY-NC 4.0 ([LICENSE-WEIGHTS](LICENSE-WEIGHTS)).
