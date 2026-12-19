# pxr-mahjong

pxr-mahjong is a riichi mahjong agent based on PxR (player × river) attention.
The model maintains a separate state for each player and updates it by attending to
past discards from that player's perspective. The policy uses these states and the
agent's hand to score legal actions.

## Install

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

Python 3.12 or later. There are wheels for Linux (x86_64, aarch64) and macOS (Apple silicon); elsewhere pip builds
from source, which needs a Rust toolchain (1.88 or later).

## Play your bot against pxr

Write your bot as a class with `act_batch`, and play it against pxr with
[yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena)'s `run_match`:

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # your choice: one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100)
print(r.table())   # each side's average rank and points, with standard errors
```

- `act_batch` gets the decisions of every game waiting on your bot at once, so a model can batch them, and returns one
  action from `d.obs.legal_actions()` for each. `d.obs` is a riichienv
  [`Observation`](https://github.com/smly/RiichiEnv#observation); `d.kyoku_events` holds the kyoku's mjai events.
- A bot that answers in mjai can return `d.obs.select_action_from_mjai(reply)`.
- `"2v2"` seats your bot and pxr alternately; `"1v3"` puts your bot against three pxr. 100 walls make 200 hanchan in
  2v2, on the same walls in every run.

## Use pxr in your own game environment

pxr also plays from riichienv `Observation`s, for example in a [RiichiEnv](https://github.com/smly/RiichiEnv) loop:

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

- `act(obs)` returns one of `obs.legal_actions()`; `act_mjai(obs)` returns the same move in mjai form.
- Use one pxr player per table, and give it every decision of its seats, in order.

## Weights and settings

`pxr.load()` loads the published weights, downloaded the first time into `~/.cache/pxr-mahjong/models`. To use
other weights, pass a registered name (`pxr.models()`) or the path to a `.pt` file: `pxr.load("<weights>")`.

| Setting | Meaning |
|---|---|
| `device` | `cuda`, `mps` or `cpu`. Default: a GPU if there is one, else the CPU |
| `sample` | sample each action by the policy's probabilities instead of playing the likeliest one |
| `seed` | the sampling's seed |

## From the command line

Installing pxr-mahjong makes pxr a yamawake player, `pxr[:<weights>][:KEY=VALUE...]` with the settings above as KEY:

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10
```

## pxr against pxr on a GPU

`duel` plays two policies against each other in 2v2 on batched engines and the GPU, and returns A's mean rank and
points with their standard errors:

```python
pxr.duel("<weights>", "<other weights>", walls=1000)
```

It needs Linux, an NVIDIA GPU of the Ampere generation or newer, and a CUDA toolkit (`nvcc`; 12.x, 12.8 or later for
RTX 50 GPUs). The first run builds its CUDA kernels (about 40 s); without them it falls back to plain PyTorch.

## Development

Clone the repository and run `uv sync`; `uv run pytest` runs the tests.

## License

The code is licensed under the [MIT License](LICENSE).
The model weights are licensed under [CC BY-NC 4.0](LICENSE-WEIGHTS).
