"""Tests for configuration operations."""

import pytest
from src.database import init_db, db, Setting
from src import config


@pytest.fixture(autouse=True)
def fresh_db():
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db()
    yield
    db.drop_tables([Setting])
    db.close()
    db.init(original)


def test_load_settings_empty():
    s = config.load_settings()
    assert s == {}


def test_update_and_load_allocation():
    config.update_allocation(30, 50, 20)
    s = config.load_settings()
    alloc = s["risk_allocation"]
    assert alloc["conservative"] == 30
    assert alloc["moderate"] == 50
    assert alloc["aggressive"] == 20


def test_update_allocation_overwrites():
    config.update_allocation(10, 20, 70)
    config.update_allocation(50, 30, 20)
    s = config.load_settings()
    alloc = s["risk_allocation"]
    assert alloc["conservative"] == 50
    assert alloc["moderate"] == 30
    assert alloc["aggressive"] == 20


def test_load_brief_weights_defaults():
    w = config.load_brief_weights()
    assert w["sentiment"] == 0.25
    assert w["technical"] == 0.20
    assert w["ml_pred"] == 0.30
    assert w["analyst"] == 0.25
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_load_brief_weights_partial_custom():
    config.update_brief_weights({"sentiment": 0.5})
    w = config.load_brief_weights()
    # Custom value merged with defaults, then normalized to sum 1.0
    # sentiment 0.5 + defaults 0.2+0.3+0.25 = 1.25 → normalized
    assert abs(w["sentiment"] - 0.5 / 1.25) < 1e-9
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_load_brief_weights_normalizes():
    config.update_brief_weights(
        {
            "sentiment": 0.5,
            "technical": 0.5,
        }
    )
    w = config.load_brief_weights()
    # Merged with defaults then normalized to sum 1.0
    assert w["sentiment"] == w["technical"]
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert abs(w["sentiment"] - 0.5 / 1.55) < 1e-9


def test_load_risk_settings_defaults():
    limits = config.load_risk_settings()
    assert limits["risk_per_trade_pct"] == 1.0
    assert limits["max_position_pct"] == 10.0
    assert limits["max_sector_pct"] == 25.0
    assert limits["min_cash_pct"] == 5.0
    assert limits["min_rr"] == 2.0
    assert limits["earnings_warn_days"] == 7
    assert limits["earnings_block_days"] == 0.0


def test_update_risk_settings_merges_and_persists():
    limits = config.update_risk_settings(
        {"risk_per_trade_pct": 0.5, "max_position_pct": 8}
    )
    assert limits["risk_per_trade_pct"] == 0.5
    assert limits["max_position_pct"] == 8.0
    assert limits["max_sector_pct"] == 25.0
    assert config.load_risk_settings()["max_position_pct"] == 8.0


def test_update_risk_settings_rejects_invalid_values():
    with pytest.raises(ValueError, match="positive"):
        config.update_risk_settings({"risk_per_trade_pct": 0})
    with pytest.raises(ValueError, match="between 0 and 100"):
        config.update_risk_settings({"max_position_pct": 120})
    with pytest.raises(ValueError, match="Unknown"):
        config.update_risk_settings({"nope": 1})


def test_load_risk_settings_includes_portfolio_limits():
    limits = config.load_risk_settings()
    assert limits["max_top5_pct"] == 60.0
    assert limits["max_currency_pct"] == 90.0
    assert limits["max_cluster_pct"] == 35.0
    assert limits["max_beta"] == 1.5
    assert limits["max_drawdown_pct"] == 25.0
    assert limits["var_95_limit_pct"] == 5.0
    assert limits["cluster_correlation"] == 0.7


def test_update_risk_settings_validates_cluster_correlation_and_beta():
    updated = config.update_risk_settings(
        {"max_beta": 1.2, "var_95_limit_pct": 4.0, "cluster_correlation": 0.8}
    )
    assert updated["max_beta"] == 1.2
    assert updated["var_95_limit_pct"] == 4.0
    assert updated["cluster_correlation"] == 0.8
    with pytest.raises(ValueError, match="cluster_correlation"):
        config.update_risk_settings({"cluster_correlation": 1.5})
    with pytest.raises(ValueError, match="positive"):
        config.update_risk_settings({"max_beta": -1})


def test_update_risk_settings_earnings_calendar_limits():
    updated = config.update_risk_settings(
        {"earnings_warn_days": 5, "earnings_block_days": 3}
    )
    assert updated["earnings_warn_days"] == 5.0
    assert updated["earnings_block_days"] == 3.0

    disabled = config.update_risk_settings({"earnings_block_days": 0})
    assert disabled["earnings_block_days"] == 0.0
    assert config.load_risk_settings()["earnings_block_days"] == 0.0

    with pytest.raises(ValueError, match="zero or positive"):
        config.update_risk_settings({"earnings_block_days": -1})
    with pytest.raises(ValueError, match="between 0 and 90"):
        config.update_risk_settings({"earnings_block_days": 91})
    with pytest.raises(ValueError, match="positive"):
        config.update_risk_settings({"earnings_warn_days": 0})
