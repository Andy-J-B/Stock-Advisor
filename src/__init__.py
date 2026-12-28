"""Stock Advisor package.

Submodules are imported lazily so lightweight entry points such as
``python -m src.market_calendar`` do not pull in the full dependency set
(yfinance, pandas, etc.) just because the package was imported.
"""

from importlib import import_module

_LAZY_SUBMODULES = ("portfolio", "advisor", "config", "data_client", "alpha_vantage")

__version__ = "0.2.0"
__all__ = list(_LAZY_SUBMODULES)


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        module = import_module(f"src.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_SUBMODULES))
