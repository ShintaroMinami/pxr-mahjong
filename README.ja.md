# pxr-mahjong

[English](README.md) | **日本語**

pxr-mahjong は立直麻雀のエージェントで、麻雀用の新しい attention のアーキテクチャ PxR（player × river）を使います。モデルはプレイヤーごとに状態を持ち、その状態をそのプレイヤーの打牌から更新します。これらの状態と自分の手牌から、合法手を評価します。

## インストール

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

Python 3.12 以上が必要です。Linux（x86_64、aarch64）と macOS（Apple silicon）には wheel があります。それ以外の環境では pip がソースからビルドするので、Rust のツールチェーン（1.88 以上）が必要です。

## 自作のボットと pxr を対局させる

`act_batch` を持つクラスとしてボットを書き、pxr と一緒に [yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena) の `run_match` に渡します。

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # pick one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100, wall_seed=7)
print(r.table())   # each side's average rank and points, with standard errors
```

- `act_batch` には、ボットの手番を待っているすべての対局の判断が一度に渡されるので、モデルはそれらをまとめて計算できます。`act_batch` は判断ごとに `d.obs.legal_actions()` から 1 つを選んで返します。`d.obs` は riichienv の [`Observation`](https://github.com/smly/RiichiEnv#observation)、`d.kyoku_events` はその局の mjai のイベントです。
- mjai で答えるボットは `d.obs.select_action_from_mjai(reply)` を返せば済みます。
- `"2v2"` は自作のボットと pxr を交互に座らせ、`"1v3"` は自作のボット 1 人を pxr 3 人と対局させます。2v2 では 100 牌山で 200 半荘になります。
- `wall_seed` で牌山を選べます。同じ seed なら同じ牌山になります。`wall_seed` を指定しなければ、毎回 yamawake の標準の牌山を使います。

## 自分の対局環境で pxr を使う

riichienv の `Observation` を渡して、pxr を直接呼ぶこともできます。たとえば [RiichiEnv](https://github.com/smly/RiichiEnv) の対局ループでは次のようになります。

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

- `act(obs)` は `obs.legal_actions()` の 1 つを返します。`act_mjai(obs)` は同じ手を mjai の形で返します。
- pxr のプレイヤーは 1 卓に 1 つ使い、受け持つ席の判断をすべて順に渡してください。

## 重みと設定

`pxr.load()` は公開している重みを読み込みます。初回は読み込む前に `~/.cache/pxr-mahjong/models` へダウンロードします。別の重みを使うときは、登録名か `.pt` ファイルのパスを `pxr.load("<weights>")` のように渡します。登録名は `pxr.models()` で一覧できます。下の設定は `pxr.load(device="cpu")` のようにキーワード引数で渡します。

| 設定 | 意味 |
|---|---|
| `device` | `cuda`、`mps`、`cpu`。既定では GPU があれば GPU、無ければ CPU |
| `sample` | 最も確率の高い手を選ぶ代わりに、方策の確率に従って手をサンプルする |
| `seed` | `sample` の抽選に使う seed（牌山の seed ではない） |
| `threads` | CPU のスレッド数。既定では、一度に計算する判断の数と使える CPU から決める |

## コマンドラインで使う

pxr-mahjong を入れると、pxr を yamawake のプレイヤー `pxr[:<weights>][:KEY=VALUE...]` として選べます。KEY には上の設定の名前を使います。

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10 --wall-seed 7
```

## ライセンス

コードは [MIT License](LICENSE)、モデルの重みは [CC BY-NC 4.0](LICENSE-WEIGHTS) です。
