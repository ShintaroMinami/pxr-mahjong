# pxr-mahjong

[English](README.md) | **日本語**

pxr-mahjong は、PxR（player × river）attention による立直麻雀のエージェントです。モデルはプレイヤーごとに状態を持ち、そのプレイヤーの打牌から更新します。その状態と自分の手牌から、合法手を評価します。

## インストール

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

Python 3.12 以上が必要です。Linux（x86_64、aarch64）と macOS（Apple silicon）には wheel があります。それ以外の環境では pip がソースからビルドするので、Rust のツールチェーン（1.88 以上）が必要です。

## 自作のボットと pxr を対局させる

ボットを `act_batch` を持つクラスとして書き、pxr と一緒に [yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena) の `run_match` に渡します。

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # pick one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100)
print(r.table())   # each side's average rank and points, with standard errors
```

- `act_batch` には、ボットの手番を待っているすべての対局の判断がまとめて渡されるので、モデルはまとめて計算できます。判断ごとに `d.obs.legal_actions()` から 1 つ選んで返します。`d.obs` は riichienv の [`Observation`](https://github.com/smly/RiichiEnv#observation)、`d.kyoku_events` はその局の mjai のイベントです。
- mjai で答えるボットは、`d.obs.select_action_from_mjai(reply)` を返せば済みます。
- `"2v2"` は自作のボットと pxr を交互に座らせ、`"1v3"` は自作のボット 1 人を pxr 3 人と対局させます。2v2 では 100 牌山で 200 半荘になり、どの実行でも同じ牌山を使います。

## 自分の対局環境で pxr を使う

pxr は riichienv の `Observation` を渡して直接呼ぶこともできます。たとえば [RiichiEnv](https://github.com/smly/RiichiEnv) の対局ループでは次のようになります。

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

- `act(obs)` は `obs.legal_actions()` の 1 つを返します。`act_mjai(obs)` は同じ手を mjai の形で返します。
- pxr のプレイヤーは 1 卓に 1 つ使い、受け持つ席の判断をすべて順に渡してください。

## 重みと設定

`pxr.load()` は公開している重みを読み込みます（初回に `~/.cache/pxr-mahjong/models` へダウンロードします）。別の重みを使うときは、登録名（`pxr.models()`）か `.pt` ファイルのパスを渡します: `pxr.load("<weights>")`。

| 設定 | 意味 |
|---|---|
| `device` | `cuda`、`mps`、`cpu`。既定では GPU があれば GPU、無ければ CPU |
| `sample` | 最も確率の高い手を選ぶ代わりに、方策の確率に従って手をサンプルする |
| `seed` | サンプルのシード |

## コマンドラインから

pxr-mahjong を入れると、pxr を yamawake のプレイヤー `pxr[:<weights>][:KEY=VALUE...]` として選べます。KEY には上の設定を使います。

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10
```

## GPU での pxr 同士の対局

`duel` は 2 つの方策を 2v2 で対局させ（GPU で多数の対局を同時に進めます）、A の平均順位と平均ポイントを標準誤差つきで返します。

```python
pxr.duel("<weights>", "<other weights>", walls=1000)
```

CUDA カーネルには、Linux、Ampere 世代以降の NVIDIA の GPU、CUDA ツールキット（`nvcc`。12.x、RTX 50 系では 12.8 以上）が必要です。初回にカーネルをビルドします（40 秒ほど）。カーネルが使えないときは素の PyTorch で動きます。

## 開発

リポジトリを clone して `uv sync` を実行します。テストは `uv run pytest` です。

## ライセンス

コードは [MIT License](LICENSE)、モデルの重みは [CC BY-NC 4.0](LICENSE-WEIGHTS) です。
