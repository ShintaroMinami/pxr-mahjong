"""The policy as an observation-lane arena player (greedy, or sampled with PXR_SAMPLE=1), configured by its arguments,
else by PXR_CKPT, PXR_DEVICE, PXR_AMP, PXR_THREADS and PXR_SEED; the reader's event loop is carried over between
decisions.  PXR_FAST=1: the policy through model.fast (fp16 on a GPU, float32 on the CPU; the same policy up to
rounding).
"""
from __future__ import annotations

import os
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from pxr_mahjong.features import batch as D
from pxr_mahjong.features import decision as I
from pxr_mahjong.features.events import TYPES, event_row, start_ctx
from pxr_mahjong.game.actions import RIICHI0, discard_of, env_actions, index_of, riichi_discards_obs
from pxr_mahjong.game.rules import RIICHI
from pxr_mahjong.game.tiles import SLOT_KINDS, kind_red
from pxr_mahjong.model import schedule

if TYPE_CHECKING:
    import torch
    from yamawake.context import Decision

CALLS = ("chi", "pon", "daiminkan", "ankan")
NEWS = 192                  # carried steps per kyoku row (its public events and the start)
EVICT = 500                 # decision batches without a game before its carried state is dropped


class _View:
    """A seat's view of its game's current kyoku, updated with the events since its last decision."""

    def __init__(self, seat: int, start: dict) -> None:
        self.start, self.ctx = start, np.array(start_ctx(start), np.int64)
        self.ev = np.zeros((128, 9), np.int64)
        self.ev[0], self.m = (D.START, start["oya"], -1, 0, 0, -1, -1, -1, -1), 1
        self.vis, self.melds, self.draws, self.reach = np.zeros(34, np.int64), np.zeros(4, np.int64), 0, set()
        self.seat, self.since = seat, np.zeros(34, np.int64)    # others' discards since the seat's last one
        self.vis[self.ctx[-1]] += 1
        self.track = I.SeatTracker(seat)
        self.track.feed(start)
        self.n, self.last, self.tick = 1, start, 0

    def follows(self, evs: list[dict]) -> bool:
        """Whether evs continue the events absorbed so far."""
        n = self.n
        return (evs[0] is self.start or evs[0] == self.start) and len(evs) >= n and (
            evs[n - 1] is self.last or evs[n - 1] == self.last)

    def absorb(self, evs: list[dict]) -> None:
        """Absorb the events not seen yet."""
        for e in evs[self.n:]:
            self.track.feed(e)
            t = e["type"]
            if t == "tsumo":
                self.draws += 1
                continue
            if t not in TYPES:
                continue
            row = event_row(e)
            a, k = row[1], row[2]
            if t == "reach":
                self.reach.add(a)
            if t == "dahai":
                if a == self.seat:
                    self.since[:] = 0
                else:
                    self.since[k] += 1
            if self.m == len(self.ev):
                self.ev = np.concatenate([self.ev, np.zeros_like(self.ev)])
            self.ev[self.m] = row
            self.m += 1
            if t == "dahai" or t == "kakan" or t == "dora":
                self.vis[k] += 1
            if t in CALLS:
                for p in e["consumed"]:
                    self.vis[kind_red(p)[0]] += 1
                self.melds[a] += 1
        self.n, self.last = len(evs), evs[-1]

    def known(self, evs: list, reaction: bool) -> dict:
        """decision.prepare's `known` from the tracked counts."""
        since = self.since.copy()
        last = evs[-1]
        if reaction and last["type"] == "dahai" and last.get("actor") != self.seat:   # the target is not counted
            since[kind_red(last["pai"])[0]] -= 1
        return {"start": self.start, "reach": self.reach, "draws": self.draws, "since_own": since > 0}


def _to_device(arrs: dict, dev: torch.device) -> dict:
    """numpy arrays to tensors on dev, one copy per dtype; other values pass through."""
    import torch
    groups: dict = {}
    out = {k: v for k, v in arrs.items() if not isinstance(v, np.ndarray)}
    for k, v in arrs.items():
        if isinstance(v, np.ndarray):
            v = np.ascontiguousarray(v)
            groups.setdefault(v.dtype.str, []).append((k, v))
    for kv in groups.values():
        buf = torch.from_numpy(np.concatenate([v.ravel() for _, v in kv])).to(dev)
        for (k, v), t in zip(kv, buf.split([v.size for _, v in kv])):
            out[k] = t.view(v.shape)
    return out


def _env_flag(value: bool | None, var: str) -> bool:
    return os.environ.get(var, "0") == "1" if value is None else bool(value)


def default_device() -> str:
    """The torch device of a player given none: a CUDA GPU, else Apple's MPS, else the CPU, saying so."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    warnings.warn("pxr: no GPU (CUDA or MPS) found, so the player runs on the CPU", stacklevel=2)
    return "cpu"


class PxrPlayer:
    """A checkpoint's policy as an observation-lane player.

    Args:
        name: The player's name in the logs.
        ckpt: A registered model's name or a checkpoint's path (None: PXR_CKPT).
        device: The torch device (None: PXR_DEVICE, else `default_device()`: a GPU if there is one, else the CPU).
        fast: Run the policy through model.fast (None: PXR_FAST=1).
        sample: Sample the actions by the policy's probabilities instead of the likeliest one (None: PXR_SAMPLE=1).
        seed: The sampling's seed (None: PXR_SEED, else 0).
        threads: torch's CPU threads, 0 leaving them as they are (None: PXR_THREADS, else 0).
        amp: "bf16" or "fp32" (None: PXR_AMP, else fp32 on the CPU and bf16 elsewhere); with fast, fp32 on the CPU and
            fp16 elsewhere.
    """

    lane = "observation"

    def __init__(self, name: str = "pxr", ckpt: str | Path | None = None, *, device: str | None = None,
                 fast: bool | None = None, sample: bool | None = None, seed: int | None = None,
                 threads: int | None = None, amp: str | None = None) -> None:
        import torch

        from pxr_mahjong.model.policy import Policy
        from pxr_mahjong.paths import checkpoint
        self.ckpt = ckpt or os.environ["PXR_CKPT"]
        self.device = device or os.environ.get("PXR_DEVICE") or default_device()
        self.path = checkpoint(self.ckpt)
        ck = torch.load(self.path, map_location=self.device, weights_only=False)
        self.m = Policy(**ck["config"]).to(self.device).eval()
        self.m.load_state_dict(ck["model"])
        self.m.pad_to = 1                    # eager: no padding of the read-out's decisions
        self.name, self.step = name, int(ck.get("step", -1))
        self.pending: dict = {}              # (game, seat) -> discard slot after a riichi declaration
        self.counters: Counter = Counter()
        self.sample = _env_flag(sample, "PXR_SAMPLE")
        self.gen = torch.Generator().manual_seed(int(os.environ.get("PXR_SEED", "0")) if seed is None else seed)
        self.amp = amp or os.environ.get("PXR_AMP", "fp32" if self.device == "cpu" else "bf16")
        # run: model.runner's Runner, made with the first slots
        self.fast, self.run = _env_flag(fast, "PXR_FAST"), None
        if self.fast:
            self.amp = "fp32" if self.device == "cpu" else "fp16"
        threads = int(os.environ.get("PXR_THREADS", "0")) if threads is None else threads
        if threads:
            torch.set_num_threads(threads)
        self.views: dict = {}                # (game, seat) -> _View of its current kyoku
        self.kc: dict = {}                   # game -> its carried kyoku row: kid, t (events stepped), ev, slot, tick
        self.pool: dict = {}                 # carried loop states by slot (device): P, K, V, news
        self.npool: dict = {}                # carried bookkeeping by slot (numpy)
        self.free: list = []
        self.tick = 0
        self.trackers: dict = {}             # seat -> yamawake SeatTracker (act's own event history)

    def describe(self) -> dict:
        """The player's settings for the logs."""
        return {"kind": "pxr", "name": self.name, "ckpt": str(self.ckpt), "path": str(self.path), "step": self.step,
                "device": self.device, "amp": self.amp, "fast": self.fast, "sample": self.sample}

    def stats(self) -> dict:
        """The player's counters."""
        return {"name": self.name, "counters": dict(self.counters)}

    def _view(self, d: Decision) -> tuple[list, _View]:
        """The decision's events and its seat's view absorbed up to them."""
        evs = I.events_of(d.kyoku_events)
        key = (d.game, d.seat)
        v = self.views.get(key)
        if v is None or not v.follows(evs):
            v = self.views[key] = _View(d.seat, evs[0])
        v.absorb(evs)
        v.tick = self.tick
        return evs, v

    def _features(self, todo: list) -> dict:
        """The CPU batch of these decisions, one kyoku row per (game, kyoku), with its order and keys."""
        pre, rows, items, inds = [], [], [], []
        for _, d, mask in todo:
            evs, v = self._view(d)
            reaction = bool(mask[110])
            p = I.prepare(d.seat, evs, d.obs, mask, dp=True, track=v.track, known=v.known(evs, reaction))
            inds.append([int(t) // 4 for t in d.obs.dora_indicators])
            last = evs[-1]
            dk = (D.DKIND["kan"] if last["type"] in ("kakan", "ankan") else D.DKIND["discard"]) if reaction else \
                (D.DKIND["call"] if last["type"] in ("chi", "pon") else D.DKIND["draw"])
            drawn = int(SLOT_KINDS[np.flatnonzero(p.f["drawn"])[0]]) if p.f["drawn"].any() else -1
            others = [(d.seat + j) % 4 for j in (1, 2, 3)]
            rows.append({"rt": v.m - 1, "ro": d.seat, "own": np.asarray(p.sv.hand, np.int64), "vis": v.vis.clip(0, 4),
                         "live": 70 - v.draws, "drawn": drawn, "dkind": dk, "label": 0, "legal": mask,
                         "riichi_self": d.seat in v.reach, "melds": v.melds[others],
                         "hand": np.zeros((3, 34), np.int64), "riichi": np.zeros(3, bool), "ten": np.zeros(3, bool),
                         "waits": np.zeros((3, 34), bool), "shan": np.zeros(3, np.int64),
                         "pay": np.full((3, 34), -1, np.int64)})          # reader targets, unused here
            st = v.start
            key = (d.game, (st["bakaze"], st["kyoku"], st["honba"], st["kyotaku"], tuple(st["scores"])))
            items.append({"ctx": v.ctx, "ev": v.ev[:v.m], "key": key})
            pre.append(p)
        _, tr, _ = D.finish_decisions(pre, rows, inds, self.m.spec)
        groups: dict = {}
        for m, it in enumerate(items):
            groups.setdefault(it["key"], []).append(m)
        order, kitems = [], []
        for key, ms in groups.items():
            local = {m: j for j, m in enumerate(ms)}
            kitems.append({"ctx": items[ms[0]]["ctx"], "ev": items[ms[0]]["ev"], "dec": [rows[m] for m in ms],
                           "trans": [(local[mm], r, s, rws, eff) for mm, r, s, rws, eff, _ in tr if mm in local]})
            if any(len(items[m]["ev"]) != len(kitems[-1]["ev"]) for m in ms):
                raise ValueError(f"decisions of one kyoku see different events: {key}")
            order += ms
        bt = D.collate(kitems, self.m.spec)
        for k in ("own", "vis", "drawn", "live", "dkind", "melds", "hand", "shan", "pay", "rt", "ro", "rb"):
            bt[k] = bt[k].astype(np.int64)
        return {"arr": bt, "_order": order, "_keys": list(groups), "_ev": [it["ev"] for it in kitems]}

    def _slot(self) -> int:
        """A free slot of the carried-state pools (grown by doubling)."""
        if not self.free:
            import torch
            rd, S = self.m.rd, len(self.npool.get("n", ()))
            S2 = max(256, 2 * S)
            cell = torch.bfloat16 if self.amp == "bf16" else torch.float32      # as the loop's cache under autocast
            shapes = {"P": ((4, rd.dp), torch.float32), "K": ((schedule.NMAX, 4, rd.H, rd.dh), cell),
                      "V": ((schedule.NMAX, 4, rd.H, rd.dh), cell), "news": ((NEWS, 4, rd.dl), cell)}
            if self.fast:
                from pxr_mahjong.model.fast import FastPolicy
                from pxr_mahjong.model.runner import Runner
                shapes = {}
                f = FastPolicy(self.m, torch.float32 if self.amp == "fp32" else torch.float16, slots=S2)
                if S:
                    f.take_slots(self.run.f)
                self.run = Runner(f, rows=256, events=1024, trans=1024, mb=16, emb=32, compiled=False)
            for k, (sh, dt) in shapes.items():
                new = torch.zeros((S2, *sh), device=self.device, dtype=dt)
                if S:
                    new[:S] = self.pool[k]
                self.pool[k] = new
            init = schedule.schedule_init_np(np.zeros((S2 - S, 10), np.int64))
            self.npool = {k: np.concatenate([self.npool[k], v]) if S else v for k, v in init.items()}
            self.free = list(range(S2 - 1, S - 1, -1))
            self.counters["pool_slots"] = S2
        return self.free.pop()

    def _carry_cpu(self, x: dict) -> None:
        """Assign the kyoku rows' slots and step their bookkeeping over the new events (numpy, into x["arr"])."""
        self.tick += 1
        keys, evs, arr = x["_keys"], x["_ev"], x["arr"]
        U = len(keys)
        lens = np.array([len(e) for e in evs], np.int64)
        if lens.max() > NEWS:
            raise ValueError(f"a kyoku of {lens.max()} public events > NEWS {NEWS}")
        t0, slots, fresh = np.zeros(U, np.int64), np.zeros(U, np.int64), []
        for u, (g, kid) in enumerate(keys):
            st = self.kc.get(g)
            if st is None:
                st = self.kc[g] = {"slot": self._slot(), "t": 0}
                fresh.append(u)
            elif st["kid"] != kid or st["t"] > lens[u] or not np.array_equal(st["ev"], evs[u][:st["t"]]):
                st["t"] = 0
                fresh.append(u)
            st.update(kid=kid, tick=self.tick)
            t0[u], slots[u] = st["t"], st["slot"]
        if fresh:
            init = schedule.schedule_init_np(arr["ctx"][fresh])
            for k, v in init.items():
                self.npool[k][slots[fresh]] = v
        L = int((lens - t0).max())
        sch = {k: v[slots] for k, v in self.npool.items()}
        if L:
            win = np.zeros((U, L, 9), np.int64)
            win[:, :, 1:] = -1
            win[:, :, 3:5] = 0
            for u in range(U):
                win[u, :lens[u] - t0[u]] = evs[u][t0[u]:]
            out = schedule.schedule_run_np(sch, win, t0)
            for k, v in sch.items():
                self.npool[k][slots] = v
            arr.update({"w_" + k: v for k, v in out.items()}, c_win=win,
                       c_tstep=t0[None, :, None] + np.arange(L)[:, None, None], c_t0=t0, c_len=lens - t0)
        for u, (g, _) in enumerate(keys):
            self.kc[g].update(t=int(lens[u]), ev=evs[u])
        arr.update({"n_" + k: sch[k] for k in schedule.CELL_KEYS + schedule.NOW_KEYS}, c_slots=slots,
                   c_fresh=np.array(fresh, np.int64))
        x["_L"] = L
        for g in [g for g, st in self.kc.items() if self.tick - st["tick"] > EVICT]:
            self.free.append(self.kc.pop(g)["slot"])                # games no longer playing
        for k in [k for k, v in self.views.items() if self.tick - v.tick > EVICT]:
            del self.views[k]
        self.counters["carry_steps"] += L
        self.counters["carry_rows"] += U

    def _carry(self, x: dict) -> tuple:
        """read_part's `pre`: the rows' loop states from their slots, stepped over the new events and stored back."""
        import torch
        rd, pool, idx = self.m.rd, self.pool, x["c_slots"]
        if len(x["c_fresh"]):
            fi = idx[x["c_fresh"]]
            pool["P"][fi] = rd.start(x["ctx"][x["c_fresh"]]).float()
            for k in ("K", "V", "news"):
                pool[k][fi] = 0
        now = {k: x["n_" + k] for k in schedule.CELL_KEYS + schedule.NOW_KEYS}
        P, K, V, news = (pool[k][idx] for k in ("P", "K", "V", "news"))
        L = x["_L"]
        if L:
            sc = {k[2:]: v for k, v in x.items() if k.startswith("w_")}
            sc.update({k: now[k] for k in schedule.CELL_KEYS}, tstep=x["c_tstep"])
            xx = rd.prep_fn(x["ctx"], x["c_win"], sc)
            steps = [xx[f] for f in rd.STEP_INPUTS]                         # (L, U, ...): row u at step t0[u] + i
            ar = torch.arange(len(idx), device=idx.device)
            for i in range(L):
                P, K, V, new = rd.core(P, K, V, *[s[i] for s in steps])     # padding steps change nothing
                tt = (x["c_t0"] + i).clamp(max=NEWS - 1)
                news[ar, tt] = torch.where((i < x["c_len"])[:, None, None], new.to(news.dtype), news[ar, tt])
            pool["P"][idx], pool["K"][idx], pool["V"][idx], pool["news"][idx] = P.float(), K, V, news
        return now, P, rd.cells(now, news.transpose(0, 1))

    def act(self, obs):
        """One action for a riichienv Observation, as in RiichiEnv's step loop."""
        from yamawake.context import SeatTracker, decision_of
        tr = self.trackers.setdefault(obs.player_id, SeatTracker())
        tr.feed(obs.new_events())
        return self.act_batch([decision_of(0, obs.player_id, obs, tr)])[0]

    def act_mjai(self, obs) -> dict:
        """`act`'s move in mjai form, for an environment that speaks mjai: the seat as `actor`, and `tsumogiri` on a
        discard."""
        import json
        action = self.act(obs)
        ev = action.to_mjai()
        ev = dict(json.loads(ev) if isinstance(ev, str) else ev)
        ev.setdefault("actor", obs.player_id)
        if ev.get("type") == "dahai":
            ev["tsumogiri"] = obs.drawn_tile is not None and action.tile == obs.drawn_tile
        return ev

    def act_batch(self, decisions: list) -> list:
        """One action per decision (yamawake's Decision: game, seat, obs, kyoku_events)."""
        out: list = [None] * len(decisions)
        todo = []
        for i, d in enumerate(decisions):
            acts = d.obs.legal_actions()
            slot = self.pending.pop((d.game, d.seat), None)
            if slot is not None:                 # the discard after a riichi declaration
                try:
                    out[i] = discard_of(acts, slot, d.obs.drawn_tile)
                    self.counters["riichi_discards"] += 1
                    continue
                except ValueError:
                    self.counters["riichi_discard_missing"] += 1
            mask = np.zeros(121, bool)
            for a in acts:
                if int(a.action_type) == RIICHI:
                    mask[[RIICHI0 + t for t in riichi_discards_obs(d.obs)]] = True
                else:
                    mask[index_of(a)] = True
            if mask.sum() <= 1:
                out[i] = acts[0] if mask.sum() == 0 else env_actions(d.obs, int(np.flatnonzero(mask)[0]))[0]
                self.counters["single"] += 1
                continue
            todo.append((i, d, mask))
        if not todo:
            return out
        logits, order = self._logits(todo)
        items = [todo[m] for m in order]
        choice = self._choose(items, logits)
        for (i, d, _), c in zip(items, choice):
            a, then = env_actions(d.obs, int(c))
            if then is not None:
                self.pending[(d.game, d.seat)] = then
                self.counters["riichi"] += 1
            out[i] = a
            self.counters["nn"] += 1
        return out

    def _choose(self, items: list, logits: torch.Tensor) -> list[int]:
        """Action indices from (M, 121) logits: a sample over the legal actions or the argmax."""
        if not self.sample:
            return logits.argmax(-1).tolist()
        import torch
        legal = torch.from_numpy(np.stack([m for _, _, m in items]))
        p = torch.softmax(logits.masked_fill(~legal, float("-inf")), -1)
        return torch.multinomial(p, 1, generator=self.gen)[:, 0].tolist()

    def _logits(self, todo: list) -> tuple:
        """(M, 121) logits of the decisions [(index, Decision, legal mask)] and their order in the batch."""
        import torch
        dev = torch.device(self.device)
        sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
        t0 = time.perf_counter()
        x = self._features(todo)
        t1 = time.perf_counter()
        self._carry_cpu(x)
        x["arr"].pop("ev")
        t2 = time.perf_counter()
        xd = _to_device(x["arr"], dev)
        xd["_L"] = x["_L"]
        sync()
        t3 = time.perf_counter()
        if self.fast:
            from pxr_mahjong.model.fast import flat_events
            with torch.no_grad():
                logits = self.run(flat_events(xd) if x["_L"] else xd).cpu()
            for name, dt in (
                ("ms_features", t1 - t0),
                ("ms_carry_cpu", t2 - t1),
                ("ms_transfer", t3 - t2),
                ("ms_policy", time.perf_counter() - t3),
            ):
                self.counters[name] += round(1e3 * dt)
            self.counters["calls"] += 1
            return logits, x["_order"]
        amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp == "bf16")
        with torch.no_grad(), amp:
            rd = self.m.read_part(xd, pre=self._carry(xd))
            sync()
            t4 = time.perf_counter()
            dr, dh = self.m.dp_columns(xd)
            t5 = time.perf_counter()
            logits = self.m.policy_part(xd, rd, dr, dh).float().cpu()
            t6 = time.perf_counter()
        for name, dt in (("ms_features", t1 - t0), ("ms_carry_cpu", t2 - t1), ("ms_transfer", t3 - t2),
                         ("ms_read", t4 - t3), ("ms_dp", t5 - t4), ("ms_policy", t6 - t5)):
            self.counters[name] += round(1e3 * dt)
        self.counters["calls"] += 1
        return logits, x["_order"]
