# pxr-mahjong

pxr-mahjong is a riichi mahjong agent based on PxR (player × river) attention.
The model maintains a separate state for each player and updates it by attending to
past discards from that player's perspective. The policy uses these states and the
agent's hand to score legal actions.

## Install

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

You need Python 3.12 or later. The link is a page that lists the files of this repository's GitHub releases, which
also carry its game engine, [yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena); neither package is
on PyPI. There are wheels for Linux (x86_64, aarch64) and macOS (Apple silicon) with Python 3.12 and 3.13. Elsewhere,
pip builds the packages from source, which needs a Rust toolchain (1.88 or later).

## Play your bot against pxr

Write your bot as a class with `act_batch`, and pass it to yamawake's `run_match` together with pxr:

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # your choice: one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100)
print(r.table())   # each side's average rank and points, with standard errors
```

`pxr.load()` gives pxr with the published weights (downloaded the first time), on a GPU if there is one.

- **Decisions:** `act_batch` receives the decisions of every game waiting on your bot at once, so a model can batch
  them. It returns one action for each, in the same order, chosen from `d.obs.legal_actions()`. A decision `d` has
  `d.obs`, a riichienv [`Observation`](https://github.com/smly/RiichiEnv#observation) (`legal_actions()`, `hand`,
  `discards`, `scores`, ...), `d.seat`, and `d.kyoku_events`, the kyoku's mjai events so far.
- **mjai bots:** if your bot answers in mjai, `d.obs.select_action_from_mjai(reply)` turns its reply (a dict or a JSON
  string) into the action.
- **Name:** the results show your bot's class name; for another name, add `describe()` returning
  `{"kind": ..., "name": ...}`.
- **Seating:** `"2v2"` seats your bot and pxr alternately; `"1v3"` puts your bot against three pxr.
- **Walls:** by default the games use yamawake's standard walls, split per seat and played from both seatings, so both
  sides get the same draws, and runs on the same walls can be compared. In 2v2, 100 walls make 200 hanchan. For
  ordinary random walls, see yamawake's
  [arena settings](https://github.com/ShintaroMinami/yamawake-mahjong-arena#arena-settings).

## Use pxr in your own game environment

pxr decides from its seat's riichienv [`Observation`](https://github.com/smly/RiichiEnv#observation), as
[RiichiEnv](https://github.com/smly/RiichiEnv) gives it:

```python
from riichienv import GameRule, RiichiEnv
from riichienv.agents import RandomAgent

import pxr_mahjong as pxr

env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
players = [pxr.load()] + [RandomAgent() for _ in range(3)]   # your bot in place of RandomAgent

obs = env.reset()
while not env.done():
    obs = env.step({seat: players[seat].act(o) for seat, o in obs.items()})
print(env.scores(), env.ranks())
```

- **Moves:** `act(obs)` returns one of `obs.legal_actions()`. `act_mjai(obs)` returns the same move in mjai form
  (`{"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": false}`, ...), for an environment that speaks mjai.
- **Observations from elsewhere:** an environment that sends the observation as base64 can pass
  `riichienv.Observation.deserialize_from_base64(text)`.
- **One player per table:** the player follows the kyoku of each seat it plays from the observations it gets, so give
  it every decision of those seats, in order. It may play several seats of one table, and one hanchan after another.

## Model weights

The weights are published on this repository's GitHub Releases page. `pxr.load()` takes them by default; to name
weights (`<weights>` below), pass a registered name (`pxr.models()` lists them) or the path to a `.pt` file.
A registered name is downloaded the first time into `~/.cache/pxr-mahjong/models`
(`$XDG_CACHE_HOME/pxr-mahjong/models` if set; set `PXR_MODELS` to use another folder), and its md5 is checked.
Relative paths are resolved from the current directory (from `PXR_ROOT` if set).

## The pxr player's settings

`pxr.load("<weights>", device="cpu")` takes these settings; each one left unset falls back to its environment
variable (`PXR_DEVICE`, `PXR_SAMPLE`, ...):

| Setting | Meaning |
|---|---|
| `device` | `cuda`, `mps` or `cpu`. Default: a CUDA GPU, else Apple's MPS, else the CPU (with a warning) |
| `sample` | sample each action by the policy's probabilities instead of playing the likeliest one |
| `seed` | the sampling's seed (default 0) |
| `threads` | torch's CPU threads |
| `fast` | run the policy in half precision on a GPU (the same policy up to rounding) |
| `amp` | `bf16` or `fp32` (default: `fp32` on the CPU, `bf16` elsewhere) |

## From the command line

Installing pxr-mahjong makes pxr a yamawake player, `pxr[:<weights>][:KEY=VALUE...]`, with the settings above as
KEY. It plays against yamawake's own players (`rulebot`, `suzume`, ...):

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10
```

`pxr:sample=1` samples the actions; `pxr:<weights>:device=cpu` names the weights and the device. In Python,
`yamawake.build_agent("pxr")` gives the same player.

## pxr against pxr on a GPU

`duel` plays two policies against each other (2v2, the same walls from both seatings) on batched Rust engines
and the GPU, and returns A's mean rank, points and score with their standard errors:

```python
pxr.duel("<weights>", "<other weights>", walls=1000)
```

The same from the command line (it also saves the per-wall results):

```sh
python -m pxr_mahjong.arena.duel --a <weights> --b <other weights> --walls 1000 --save work/duels/a.npz
```

It runs the policies on hand-written CUDA kernels, which need:

- Linux and an NVIDIA GPU of the Ampere generation or newer (compute capability 8.0+)
- a CUDA toolkit (`nvcc`) that matches the driver: 12.x, and 12.8 or later for RTX 50 (Blackwell) GPUs.
  `nvcc` is looked up on the `PATH` and under `/usr/local/cuda*`; set `PXR_NVCC` to use another one.

The first use builds the kernels with `nvcc` into `~/.cache/pxr-mahjong/cuda`
(about 40 s in our test). Without the kernels, the duel prints a warning and falls back
to plain PyTorch. The players of `load` always run on plain PyTorch.

Once the kernels are built, the duel starts in seconds. For long evaluations add `--compile` (`compile=True`;
torch.compile between the kernels): play was about 36% faster, measured on an RTX 4000 Ada,
but the first run compiles for about 3 minutes and later runs take about 20 s to start.

## Development

Clone the repository and run `uv sync` in it ([uv](https://docs.astral.sh/uv/)); `uv run pytest` runs the tests.

## License

The code is licensed under the [MIT License](LICENSE).
The model weights are licensed under [CC BY-NC 4.0](LICENSE-WEIGHTS).
