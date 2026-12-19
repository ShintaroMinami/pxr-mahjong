"""A riichi mahjong agent with PxR attention.

    import pxr_mahjong as pxr
    player = pxr.load()                  # a PxrPlayer of the published weights: act(obs), act_batch(decisions)
    pxr.duel("<weights>", "<other weights>", walls=100)
    pxr.models()
"""

__all__ = ["PxrPlayer", "duel", "load", "models"]


def __getattr__(name: str):
    # imported on first use: the package itself stays light
    if name == "PxrPlayer":
        from pxr_mahjong.play.player import PxrPlayer
        return PxrPlayer
    if name in ("duel", "load", "models"):
        from pxr_mahjong import api
        return getattr(api, name)
    raise AttributeError(f"module 'pxr_mahjong' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
