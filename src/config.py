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

# Default position-sizing and risk limits for trade plans (see src.planning).
# Percentages are of total portfolio net worth in CAD.
DEFAULT_RISK_SETTINGS = {
    "risk_per_trade_pct": 1.0,
    "max_position_pct": 10.0,
    "max_sector_pct": 25.0,
    "min_cash_pct": 5.0,
    "min_rr": 2.0,
    "earnings_warn_days": 7,
    # 0 disables the optional new-buy earnings blackout (P1.4).
    "earnings_block_days": 0.0,
    # Portfolio risk limits checked by `risk-report --check` (P0.5).
    "max_top5_pct": 60.0,
    "max_currency_pct": 90.0,
    "max_cluster_pct": 35.0,
    "max_beta": 1.5,
    "max_drawdown_pct": 25.0,
    "var_95_limit_pct": 5.0,
    "cluster_correlation": 0.70,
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


def _risk_setting_from_db(key: str):
    init_db()
    row = Setting.get_or_none(Setting.key == key)
    if row is None:
        return None
    try:
        parsed = json.loads(row.value)
    except (TypeError, ValueError):
        try:
            return float(row.value)
        except (TypeError, ValueError):
            return None
    if isinstance(parsed, dict):
        parsed = parsed.get(key)
    return parsed


def load_risk_settings() -> dict:
    """Load position-sizing and risk limits, merging user overrides.

    Stored individually as ``SETTING.key = value`` rows so the generic
    ``settings`` command can also list/set them without special casing.
    """
    import logging

    log = logging.getLogger(__name__)
    settings = dict(DEFAULT_RISK_SETTINGS)
    for key, default in DEFAULT_RISK_SETTINGS.items():
        value = _risk_setting_from_db(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            log.warning("Ignoring invalid risk setting %s=%r", key, value)
            continue
        if key == "earnings_block_days":
            if number < 0:
                log.warning("Ignoring negative risk setting %s=%r", key, value)
                continue
            settings[key] = min(number, 90.0)
            continue
        if number <= 0:
            log.warning("Ignoring non-positive risk setting %s=%r", key, value)
            continue
        settings[key] = number
    for key in ("risk_per_trade_pct", "max_position_pct", "max_sector_pct", "min_cash_pct"):
        settings[key] = min(settings[key], 100.0)
    for key in (
        "max_top5_pct",
        "max_currency_pct",
        "max_cluster_pct",
        "max_drawdown_pct",
        "var_95_limit_pct",
    ):
        settings[key] = min(settings[key], 100.0)
    if not 0 < settings["cluster_correlation"] <= 1:
        settings["cluster_correlation"] = DEFAULT_RISK_SETTINGS["cluster_correlation"]
    if settings["min_rr"] <= 0:
        settings["min_rr"] = DEFAULT_RISK_SETTINGS["min_rr"]
    return settings


def update_risk_settings(updates: dict) -> dict:
    """Validate and persist a partial risk-settings update."""
    allowed = set(DEFAULT_RISK_SETTINGS)
    cleaned: dict[str, float] = {}
    for key, value in updates.items():
        if key not in allowed:
            raise ValueError(f"Unknown risk setting: {key}")
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number.") from None
        if key == "earnings_block_days":
            if number < 0:
                raise ValueError(f"{key} must be zero or positive.")
            if number > 90:
                raise ValueError(f"{key} must be between 0 and 90 days.")
            cleaned[key] = number
            continue
        if number <= 0:
            raise ValueError(f"{key} must be positive.")
        if key.endswith("_pct") and number > 100:
            raise ValueError(f"{key} must be between 0 and 100.")
        if key == "cluster_correlation" and number > 1:
            raise ValueError("cluster_correlation must be between 0 and 1.")
        cleaned[key] = number

    init_db()
    for key, number in cleaned.items():
        Setting.replace(key=key, value=json.dumps(number)).execute()
    return load_risk_settings()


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
