# pxr-mahjong

pxr-mahjong is a riichi mahjong agent based on PxR (player × river) attention.
The model maintains a separate state for each player and updates it by attending to
past discards from that player's perspective. The policy uses these states and the
agent's hand to score legal actions.

## Installation

You'll need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and Rust 1.88 or later.

From the repository root, run the following command to install the dependencies
and build the Rust extension.

```sh
uv sync
```

## Model weights

The weights will be published on this repository's GitHub Releases page.
Put the downloaded `.pt` file in `models/`. Wherever a checkpoint is asked for, pass either
its name from `params/models.json` (the file's md5 is checked) or the path to a `.pt` file.
Relative paths are resolved from the repository root (or from `PXR_ROOT` if set).
Below, `<weights>` stands for such a name or path.

## Play

This example uses [RiichiEnv](https://github.com/smly/RiichiEnv) to play one
hanchan under Tenhou rules against three random opponents.

```python
from riichienv import GameRule, RiichiEnv
from riichienv.agents import RandomAgent

from pxr_mahjong import PxrPlayer

env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
players = [PxrPlayer(ckpt="<weights>")] + [RandomAgent() for _ in range(3)]

obs = env.reset()
while not env.done():
    actions = {i: players[i].act(o) for i, o in obs.items()}
    obs = env.step(actions)

print(env.scores(), env.ranks())
```

Use one `PxrPlayer` instance per table with `act()`. For multiple tables,
`act_batch()` accepts a list of yamawake `Decision` objects.

To play against `rulebot` from the command line, use
[yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena)'s standard
split walls. By default (2v2) each wall is played from both seatings, so 10 walls make
20 hanchan; `--lineup 1v3` plays each wall in all four seat rotations.

```sh
uv run python -m pxr_mahjong.arena.match --agent pxr:<weights> --opponent rulebot --walls 10 --out work/try
```

Set `PXR_DEVICE` to `cpu`, `mps`, or `cuda` to select the inference device (default: `cpu`).

## Fast path

`pxr_mahjong.arena.duel` plays two policies against each other (2v2, the same walls
from both seatings) on batched Rust engines and the GPU:

```sh
uv run python -m pxr_mahjong.arena.duel --a <weights> --b <other weights> --walls 1000 --save work/duels/a.npz
```

It runs the policies on hand-written CUDA kernels, which need:

- Linux and an NVIDIA GPU of the Ampere generation or newer (compute capability 8.0+)
- a CUDA toolkit (`nvcc`) that matches the driver: 12.x, and 12.8 or later for RTX 50 (Blackwell) GPUs.
  `nvcc` is looked up on the `PATH` and under `/usr/local/cuda*`; set `PXR_NVCC` to use another one.

The first use builds the kernels with `nvcc` into `~/.cache/pxr-mahjong/cuda`
(about 40 s in our test). Without the kernels, the duel prints a warning and falls back
to plain PyTorch. `PxrPlayer` and `arena.match` always run on plain PyTorch.

Once the kernels are built, the duel starts in seconds. For long evaluations add `--compile`
(torch.compile between the kernels): play was about 36% faster, measured on an RTX 4000 Ada,
but the first run compiles for about 3 minutes and later runs take about 20 s to start.

## License

The code is licensed under the [MIT License](LICENSE).
The model weights are licensed under [CC BY-NC 4.0](LICENSE-WEIGHTS).
