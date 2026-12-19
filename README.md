# pxr-mahjong

**English** | [日本語](README.ja.md)

pxr-mahjong is a riichi mahjong agent built on PxR (player × river), an attention architecture designed for
mahjong. It was trained on game logs from RiichiLab and then improved with self-play reinforcement learning. It is
optimized for computation with CUDA, so a GPU is recommended, but it also runs on a CPU.

The model was trained under these rules:

| Base rules | Players | Game | Red fives |
|---|---|---|---|
| Tenhou's | 4 | hanchan | yes |

## Install

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

Python 3.12 or later. There are wheels for Linux (x86_64, aarch64) and macOS (Apple silicon); elsewhere pip builds
from source, which needs a Rust toolchain (1.88 or later).

## Use pxr in your own game environment

pxr's inputs and outputs follow [RiichiEnv](https://github.com/smly/RiichiEnv): given a riichienv
[`Observation`](https://github.com/smly/RiichiEnv#observation), it returns one of `obs.legal_actions()` as a riichienv
`Action`. In a RiichiEnv loop:

```python
from riichienv import GameRule, RiichiEnv
from riichienv.agents import RandomAgent

import pxr_mahjong as pxr

players = [pxr.load()] + [RandomAgent() for _ in range(3)]   # your bot in place of RandomAgent
for seed in range(20):                                         # 20 hanchan; seed: the walls
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=seed)
    obs = env.reset()
    while not env.done():
        obs = env.step({seat: players[seat].act(o) for seat, o in obs.items()})
    print(env.ranks())
```

- `act_mjai(obs)` returns the same move in mjai form.
- Use one pxr player per table, and give it every decision of its seats, in order.

## Play your bot against pxr

Write your bot as a class with `act_batch`, and play it against pxr with
[yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena)'s `run_match`:

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # pick one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100, wall_seed=777)
print(r.table())   # each side's average rank and points, with standard errors
```

- `act_batch` gets the decisions of every game waiting on your bot at once, so a model can batch them, and returns one
  action from `d.obs.legal_actions()` for each. `d.obs` is a riichienv
  [`Observation`](https://github.com/smly/RiichiEnv#observation); `d.kyoku_events` holds the kyoku's mjai events.
- A bot that answers in mjai can return `d.obs.select_action_from_mjai(reply)`.
- `"2v2"` seats your bot and pxr alternately; `"1v3"` puts your bot against three pxr. In 2v2, 100 walls make 200
  hanchan.
- `wall_seed` picks the walls: the same seed gives the same walls. Without it, every run plays yamawake's standard
  walls, numbered from `wall_base=0`; no seed gives these walls (not even `wall_seed=0`).

## Weights and settings

`pxr.load()` loads the published weights, downloaded the first time into `~/.cache/pxr-mahjong/models`. To use
other weights, pass a registered name (`pxr.models()`) or the path to a `.pt` file: `pxr.load("<weights>")`. The
settings below are keyword arguments, as in `pxr.load(device="cpu")`.

| Setting | Meaning |
|---|---|
| `device` | `cuda`, `mps` or `cpu`. Default: a GPU if there is one, else the CPU |
| `sample` | `"deterministic"` (default): play the action with the highest probability; `"stochastic"`: draw each action by the policy's probabilities |
| `seed` | the seed of the `"stochastic"` draws (not of the walls) |
| `threads` | CPU threads (default: chosen from the number of decisions at hand and the CPUs available) |

## From the command line

Installing pxr-mahjong makes pxr a yamawake player, `pxr[:<weights>][:KEY=VALUE...]` with the settings above as KEY:

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10 --wall-seed 777
```

## License

The code is licensed under the [MIT License](LICENSE).
The model weights are licensed under [CC BY-NC 4.0](LICENSE-WEIGHTS).

## Acknowledgments

Thanks to smly, the operator of [RiichiLab](https://riichi.dev), and to the developers of the AI players
taking part in it.
