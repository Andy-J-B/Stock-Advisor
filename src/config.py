from __future__ import annotations

import json

from src.database import init_db, Setting

# Default scoring weights for the conviction score
DEFAULT_BRIEF_WEIGHTS = {
    "sentiment": 0.25,
    "technical": 0.20,
    "ml_pred": 0.30,
    "analyst": 0.25,
}

# Target profile used by the AI investment-plan section of the nightly brief.
# Percentages are of the fully invested portfolio (holdings + deployable cash).
DEFAULT_INVESTMENT_PLAN_PROFILE = {
    "targets": {"core": 30, "gold": 10, "growth": 55, "defensive": 5},
    "core_tickers": [
        "SPY",
        "VOO",
        "VTI",
        "VFV.TO",
        "VCE.TO",
        "XEQT.TO",
        "VEQT.TO",
        "ZSP.TO",
    ],
    "gold_tickers": ["KILO.B.TO", "KILO.TO", "GLD", "IAU", "CGL.TO", "XGD.TO"],
    "growth_tickers": [
        "NVDA",
        "MSFT",
        "GOOGL",
        "GOOG",
        "AAPL",
        "AMZN",
        "META",
        "AVGO",
        "TSLA",
        "AMD",
        "PLTR",
        "NFLX",
        "ORCL",
        "SHOP.TO",
        "CSU.TO",
    ],
    "defensive_tickers": ["COST", "KO", "PEP", "JNJ", "PG", "WMT", "MCD", "HD", "ABBV"],
    "tradable_buckets": ["core", "gold", "growth", "defensive"],
    "max_single_name_pct": 12,
    "tranches": 5,
    "us_n": 30,
    "ca_n": 5,
    "notes": (
        "Roughly 40% safe assets (broad index ETFs such as SPY/VFV/VCE plus gold "
        "KILO.B) and about 55-60% technology/growth (NVDA, MSFT, GOOGL, etc.), "
        "with up to 5% in defensives such as COST or KO."
    ),
}


def load_settings() -> dict:
    init_db()
    result = {}
    for s in Setting.select():
        if s.key == "risk_allocation":
            result[s.key] = json.loads(s.value)
        elif s.key == "brief_weights":
            result[s.key] = json.loads(s.value)
        elif s.key == "investment_plan_profile":
            result[s.key] = json.loads(s.value)
        elif s.key in ("conservative", "moderate", "aggressive"):
            continue
        else:
            result[s.key] = s.value
    return result


def update_allocation(conservative: int, moderate: int, aggressive: int):
    init_db()
    Setting.get_or_create(key="risk_allocation", defaults={"value": "{}"})
    Setting.update(
        value=json.dumps(
            {
                "conservative": conservative,
                "moderate": moderate,
                "aggressive": aggressive,
            }
        )
    ).where(Setting.key == "risk_allocation").execute()


def load_brief_weights() -> dict[str, float]:
    """Load conviction score weights, falling back to defaults."""
    settings = load_settings()
    user = settings.get("brief_weights", {})
    weights = dict(DEFAULT_BRIEF_WEIGHTS)
    weights.update(user)
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def update_brief_weights(weights: dict[str, float]):
    """Persist custom brief scoring weights."""
    init_db()
    Setting.get_or_create(key="brief_weights", defaults={"value": "{}"})
    Setting.update(value=json.dumps(weights)).where(Setting.key == "brief_weights").execute()


def load_investment_plan_profile() -> dict:
    """Load the AI investment-plan target profile, merging user overrides.

    Stored under the ``investment_plan_profile`` setting as JSON. Nested
    ``targets`` and lists are merged over ``DEFAULT_INVESTMENT_PLAN_PROFILE``
    so a partial override (e.g. only ``targets``) keeps the sensible defaults.
    """
    settings = load_settings()
    user = settings.get("investment_plan_profile") or {}
    profile = dict(DEFAULT_INVESTMENT_PLAN_PROFILE)
    for key, value in user.items():
        if key == "targets" and isinstance(value, dict):
            merged = dict(DEFAULT_INVESTMENT_PLAN_PROFILE["targets"])
            merged.update(value)
            profile["targets"] = merged
        else:
            profile[key] = value
    return profile


def update_investment_plan_profile(updates: dict):
    """Persist a partial investment-plan profile override."""
    init_db()
    current = load_investment_plan_profile()
    for key, value in updates.items():
        if key == "targets" and isinstance(value, dict):
            merged = dict(current.get("targets") or {})
            merged.update(value)
            current["targets"] = merged
        else:
            current[key] = value
    Setting.get_or_create(key="investment_plan_profile", defaults={"value": "{}"})
    Setting.update(value=json.dumps(current)).where(
        Setting.key == "investment_plan_profile"
    ).execute()
