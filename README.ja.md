# pxr-mahjong

[English](README.md) | **日本語**

pxr-mahjong は麻雀用に設計された PxR (player x river) attention を使った立直麻雀のエージェントです。RiichiLab の牌譜で学習した後、自己対戦での強化学習によって性能を向上させています。CUDA での計算に最適化されているため GPU の使える環境を推奨しますが、CPU でも動作します。

モデルは次のルールで学習しています。

| 基本ルール | 人数 | 対局 | 赤ドラ |
|---|---|---|---|
| 天鳳ルール | 4 人 | 半荘戦 | あり |

## インストール

```sh
pip install pxr-mahjong -f https://shintarominami.github.io/pxr-mahjong
```

Python 3.12 以上が必要です。Linux（x86_64、aarch64）と macOS（Apple silicon）には wheel が用意されています。それ以外の環境では pip がソースからビルドするので、 Rust のツールチェーン（1.88 以上）が必要です。

## 自分の対局環境で pxr を使う

pxr の入出力は [RiichiEnv](https://github.com/smly/RiichiEnv) に準拠しています。riichienv の [`Observation`](https://github.com/smly/RiichiEnv#observation) を渡すと、`obs.legal_actions()` の 1 つを riichienv の `Action` として返します。RiichiEnv の対局ループでは次のようになります。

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

- `act_mjai(obs)` は同じ手を mjai の形で返します。
- pxr のプレイヤーは 1 卓に 1 つ使い、受け持つ席の判断をすべて順に渡してください。

## 自作のボットと pxr を対局させる

`act_batch` を持つクラスとしてボットを書き、pxr と一緒に [yamawake](https://github.com/ShintaroMinami/yamawake-mahjong-arena) の `run_match` に渡します。

```python
import pxr_mahjong as pxr
from yamawake import lineup, run_match

class MyBot:
    def act_batch(self, decisions):
        return [d.obs.legal_actions()[0] for d in decisions]   # pick one legal action per decision

r = run_match(lineup(MyBot(), pxr.load(), "2v2"), walls=100, wall_seed=777)
print(r.table())   # each side's average rank and points, with standard errors
```

- `act_batch` には、ボットの手番を待っているすべての対局の判断が一度に渡されるので、モデルはそれらをまとめて計算できます。`act_batch` は判断ごとに `d.obs.legal_actions()` から 1 つを選んで返します。`d.obs` は riichienv の [`Observation`](https://github.com/smly/RiichiEnv#observation)、`d.kyoku_events` はその局の mjai のイベントです。
- mjai で答えるボットは `d.obs.select_action_from_mjai(reply)` を返せば済みます。
- `"2v2"` は自作のボットと pxr を交互に座らせ、`"1v3"` は自作のボット 1 人を pxr 3 人と対局させます。2v2 では 100 牌山で 200 半荘になります。
- `wall_seed` で牌山を選べます。同じ seed なら同じ牌山になります。`wall_seed` を指定しなければ、毎回 yamawake の標準の牌山を使います。標準の牌山は `wall_base=0` から番号順に作る牌山で、どの seed でも（`wall_seed=0` でも）同じ牌山にはなりません。

## モデルと設定

`pxr.load()` は公開しているモデルウェイトを読み込みます。初回は読み込む前に `~/.cache/pxr-mahjong/models` へダウンロードします。別のモデルウェイトを使うときは、登録名か `.pt` ファイルのパスを `pxr.load("<weights>")` のように渡します。登録名は `pxr.models()` で一覧できます。下の設定は `pxr.load(device="cpu")` のようにキーワード引数で渡します。

| 設定 | 意味 |
|---|---|
| `device` | `cuda`、`mps`、`cpu`。既定では GPU があれば GPU、無ければ CPU |
| `sample` | `"deterministic"`（既定）では確率の最も高い手を選び、`"stochastic"` では方策の確率に従って手を選ぶ |
| `seed` | `"stochastic"` の抽選に使う seed（牌山の seed ではない） |
| `threads` | CPU のスレッド数。既定では、一度に計算する判断の数と使える CPU から決める |

## コマンドラインで使う

pxr-mahjong を入れると、pxr を yamawake のプレイヤー `pxr[:<weights>][:KEY=VALUE...]` として選べます。KEY には上の設定の名前を使います。

```sh
yamawake-arena --mode 2v2 --players pxr rulebot --walls 10 --wall-seed 777
```

## ライセンス

コードは [MIT License](LICENSE)、モデルウェイトは [CC BY-NC 4.0](LICENSE-WEIGHTS) です。

## 謝辞

[RiichiLab](https://riichi.dev) の運営者の smly さんと、RiichiLab に参加している AI プレイヤーの開発者の方々に感謝します。
