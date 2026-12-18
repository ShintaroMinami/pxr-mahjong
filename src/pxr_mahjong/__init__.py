"""A riichi mahjong agent with PxR attention."""

__all__ = ["PxrPlayer"]


def __getattr__(name: str):
    if name == "PxrPlayer":                      # imported on first use: the package itself stays light
        from pxr_mahjong.play.player import PxrPlayer
        return PxrPlayer
    raise AttributeError(f"module 'pxr_mahjong' has no attribute {name!r}")
