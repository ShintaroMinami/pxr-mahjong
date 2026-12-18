"""The runner's CUDA graphs, their code between the kernels through torch.compile or eager (model.runner.Runner's
inductor), against the eager runner and the policy (where there is a GPU and nvcc; apart from test_fast: from an empty
compile cache, the first batch compiles all six compiled parts, about 35 s on an RTX 4000 Ada)."""
from __future__ import annotations

import torch
from test_fast import SMALL, TICKS, _batches, _spread, needs_gpu

from pxr_mahjong.model.fast import FastPolicy
from pxr_mahjong.model.runner import Runner


@needs_gpu
def test_graphs_with_and_without_torch_compile(tmp_path) -> None:
    """The runner's CUDA graphs on the first batches (one river size), their code between the kernels eager or through
    torch.compile: eager in the graphs is the eager runner's (bit for bit but the calls' logits, summed with atomics),
    compiled within 1e-2 of it; both near the policy's."""
    m, got = _batches(SMALL, tmp_path / "model.pt", "cuda", TICKS)
    got = got[:6]
    m = m.cuda()

    def logits(**kw) -> list:
        f = FastPolicy(m, torch.float16, slots=8)
        run = Runner(f, rows=32, events=256, trans=256, mb=6, emb=8, cuda=True, **kw)
        with torch.no_grad():
            return [run({k: v.cuda() for k, v in x.items()}).cpu() for x, _ in got]

    eager, graphed, compiled = logits(compiled=False), logits(inductor=False), logits()
    spread = _spread(got)
    for (x, ref), a, b, c in zip(got, eager, graphed, compiled):
        legal = x["legal"].bool()
        assert torch.equal(a[:, :113], b[:, :113]) and float((a - b).abs().max()) < 1e-2
        assert float((a - c).abs().max()) < 1e-2
        assert float((c - ref)[legal].abs().max()) < 0.02 * spread
