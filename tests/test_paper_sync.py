"""Tests for shared paper-trading state in Supabase (src/paper_sync.py)."""

from __future__ import annotations

import copy
import json
from datetime import date
from urllib.parse import urlparse

import pytest

from src import paper, paper_sync
from src.database import (
    ALL_MODELS,
    Account,
    PaperCompareSnapshot,
    PortfolioSnapshot,
    PositionSnapshot,
    Setting,
    db,
    init_db,
)
from src.ledger import Ledger


@pytest.fixture(autouse=True)
def memory_db(monkeypatch):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    Setting.get_or_create(
        key="risk_allocation",
        defaults={"value": json.dumps({"conservative": 30, "moderate": 40, "aggressive": 30})},
    )
    Setting.get_or_create(key="currency", defaults={"value": "USD"})
    monkeypatch.setattr("src.data_client.get_usd_to_cad", lambda: 1.35)
    monkeypatch.setattr("src.portfolio._auto_sync_portfolio", lambda: None)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


class _Resp:
    def __init__(self, payload=None, status=200):
        self.payload = [] if payload is None else payload
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.payload


class FakeSupabase:
    """Tiny in-memory PostgREST stand-in supporting select and upsert."""

    CONFLICT_KEYS = {
        "paper_accounts": ["account"],
        "paper_snapshots": ["account", "snapshot_date"],
        "paper_compare_snapshots": ["account", "captured_on"],
        "paper_settings": ["key"],
    }
    TABLES = tuple(CONFLICT_KEYS)

    def __init__(self, rows: dict | None = None):
        self.tables = {table: [] for table in self.TABLES}
        for table, table_rows in (rows or {}).items():
            self.tables[table] = copy.deepcopy(list(table_rows))
        self.calls: list[dict] = []

    def _table(self, url: str) -> str:
        path = urlparse(url).path.lstrip("/")
        return path.split("/")[-1]

    def get(self, url, **kwargs):
        table = self._table(url)
        self.calls.append({"method": "get", "url": url, **kwargs})
        if table not in self.tables:
            return _Resp([], status=404)
        params = kwargs.get("params") or {}
        rows = list(self.tables[table])
        account = params.get("account")
        if account and str(account).startswith("eq."):
            wanted = str(account)[3:]
            rows = [row for row in rows if str(row.get("account")) == wanted]
        return _Resp(copy.deepcopy(rows))

    def post(self, url, **kwargs):
        table = self._table(url)
        self.calls.append({"method": "post", "url": url, **kwargs})
        if table not in self.tables:
            return _Resp([], status=404)
        batch = kwargs.get("json") or []
        keys = self.CONFLICT_KEYS[table]
        existing = {
            tuple(str(row.get(k)) for k in keys): row
            for row in self.tables[table]
        }
        for incoming in batch:
            key = tuple(str(incoming.get(k)) for k in keys)
            if key in existing:
                existing[key].update(copy.deepcopy(incoming))
            else:
                row = copy.deepcopy(incoming)
                self.tables[table].append(row)
                existing[key] = row
        return _Resp(batch)

    def rows(self, table: str) -> list[dict]:
        return self.tables[table]


def _use_fake(monkeypatch, fake: FakeSupabase):
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.test/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "key")
    monkeypatch.setattr(paper_sync, "_sync_enabled", lambda force=False: True)
    monkeypatch.setattr(paper_sync, "_client_runner", lambda client, fn: fn(fake))


def _reset_db():
    """Simulate a fresh runner with a new empty SQLite database."""
    db.close()
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)


def _seed(ledger=None):
    ledger = ledger or Ledger()
    acc = ledger.ensure_account("PAPER", "CAD", kind="paper")
    ledger.record_deposit(
        acc,
        "10000.0",
        "CAD",
        trade_date=date(2026, 1, 2),
        external_id="paper-init:PAPER",
    )
    ledger.record_buy(
        acc,
        "AAA.TO",
        10,
        50.0,
        currency="CAD",
        trade_date=date(2026, 1, 3),
        fee=1.0,
        external_id="paper:2026-01-03:AAA.TO:buy",
    )
    return acc


def _log_snapshot(acc, snap_date="2026-01-03", net_worth_cents=10_050_000):
    snap = PortfolioSnapshot.create(
        snapshot_date=snap_date,
        account=acc,
        net_worth_cents=net_worth_cents,
        invested_cents=500_000,
        cash_cents=9_550_000,
        cost_basis_cents=500_000,
        fx_rate_e8=135_000_000,
    )
    position = Ledger().get_positions(acc)[0]
    PositionSnapshot.create(
        snapshot=snap,
        account=acc,
        instrument=position.instrument_id,
        shares_micros=10_000_000,
        price_cents=10_000,
        value_cents=100_000,
        cost_basis_cents=100_000,
        unrealized_pnl_cents=0,
        weight_e6=1_000_000,
    )
    return snap


def test_sync_disabled_for_memory_db_without_force(monkeypatch):
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.test/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "key")
    _seed()
    pulled = paper_sync.pull_paper_state()
    pushed = paper_sync.push_paper_state()
    assert pulled["enabled"] is False
    assert pushed["enabled"] is False


def test_unconfigured_sync_is_noop(monkeypatch):
    monkeypatch.delenv("DATABASE_REST_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    result = paper_sync.sync_paper_state(force=True)
    assert result["pulled"]["enabled"] is False
    assert result["pulled"]["reason"] == "unconfigured"
    assert result["pushed"]["reason"] == "unconfigured"


def test_push_then_hydrate_roundtrip_restores_ledger_and_state(monkeypatch):
    fake = FakeSupabase()
    _use_fake(monkeypatch, fake)

    ledger = Ledger()
    acc = _seed(ledger)
    ledger.record_sell(
        acc,
        "AAA.TO",
        4,
        60.0,
        currency="CAD",
        trade_date=date(2026, 2, 3),
        fee=1.0,
        external_id="paper:2026-02-03:AAA.TO:sell",
    )
    _log_snapshot(acc)
    paper._save_compare_snapshot(
        acc,
        {
            "end": "2026-01-03",
            "benchmark": "VFV.TO",
            "comparison": {"paper_twr": 0.01},
        },
        captured_on=date(2026, 1, 3),
    )

    summary = paper_sync.sync_paper_state()
    assert summary["pushed"]["accounts"] == 1
    assert summary["pushed"]["snapshots"] == 1
    assert summary["pushed"]["compares"] == 1
    assert len(fake.rows("paper_accounts")) == 1
    assert len(fake.rows("paper_snapshots")) == 1
    assert len(fake.rows("paper_compare_snapshots")) == 1
    assert any(row["key"] == "paper_min_days" for row in fake.rows("paper_settings"))

    # Wipe the local database completely to simulate a fresh CI runner.
    _reset_db()
    assert Account.select().count() == 0

    hydrated = paper_sync.pull_paper_state()
    assert hydrated["accounts"] == 1
    assert hydrated["snapshots"] == 1
    assert hydrated["compares"] == 1
    assert hydrated["settings"] == len(paper.DEFAULT_PAPER_SETTINGS)

    restored = Account.get(Account.name == "PAPER")
    assert restored.kind == "paper"
    assert restored.currency == "CAD"
    assert restored.initial_cash_cents == 0
    assert len(restored.transactions) == 3

    local = Ledger()
    assert float(local.get_cash(restored)) == pytest.approx(10_000.0 - 500.0 - 1.0 + 240.0 - 1.0)
    positions = local.get_positions(restored)
    assert len(positions) == 1
    assert float(positions[0].shares) == pytest.approx(6.0)
    lots = local.get_lots(restored, "AAA.TO", open_only=False)
    assert len(lots) == 1

    snap_row = PortfolioSnapshot.get(
        (PortfolioSnapshot.account == restored)
        & (PortfolioSnapshot.snapshot_date == "2026-01-03")
    )
    assert snap_row.net_worth_cents == 10_050_000
    assert PositionSnapshot.select().where(PositionSnapshot.snapshot == snap_row).count() == 1
    compare_row = PaperCompareSnapshot.get(
        (PaperCompareSnapshot.account == "PAPER")
        & (PaperCompareSnapshot.captured_on == "2026-01-03")
    )
    assert json.loads(compare_row.payload)["metrics"]["paper_twr"] == 0.01


def test_pull_adopts_remote_when_remote_has_newer_transactions(monkeypatch):
    ledger = Ledger()
    acc = _seed(ledger)
    _log_snapshot(acc)
    remote = FakeSupabase()
    monkeypatch.setattr(paper_sync, "_client_runner", lambda client, fn: fn(remote))
    monkeypatch.setenv("DATABASE_REST_URL", "https://example.test/rest/v1")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "key")
    monkeypatch.setattr(paper_sync, "_sync_enabled", lambda force=False: True)
    paper_sync.push_paper_state()

    # Simulate CI adding a buy to the remote copy.
    remote_account = remote.rows("paper_accounts")[0]
    state = remote_account["state"]
    state["transactions"].append(
        {
            "key": "ext:paper:2026-03-01:BBB.TO:buy",
            "external_id": "paper:2026-03-01:BBB.TO:buy",
            "trade_date": "2026-03-01",
            "settle_date": None,
            "type": "buy",
            "quantity_micros": 5_000_000,
            "price_cents": 2_000,
            "gross_cents": 100_000,
            "fee_cents": 0,
            "currency": "CAD",
            "fx_rate_e8": 100_000_000,
            "cash_delta_cents": -100_050,
            "transfer_group_id": None,
            "note": "CI buy",
            "created_at": "2026-03-01T22:30:00Z",
            "ticker": "BBB.TO",
            "exchange": "TSX",
            "instrument_currency": "CAD",
        }
    )
    state["lots"].append(
        {
            "key": "ext:paper:2026-03-01:BBB.TO:buy",
            "open_txn_key": "ext:paper:2026-03-01:BBB.TO:buy",
            "acquired_date": "2026-03-01",
            "original_quantity_micros": 5_000_000,
            "remaining_quantity_micros": 5_000_000,
            "cost_per_share_cents": 2_000,
            "cost_currency": "CAD",
            "original_cost_basis_cents": 100_000,
            "remaining_cost_basis_cents": 100_000,
            "original_cost_basis_account_cents": 100_050,
            "remaining_cost_basis_account_cents": 100_050,
            "fx_rate_e8": 100_000_000,
            "fee_cents_account": 0,
            "source": "buy",
            "is_estimated": False,
            "closed_at": None,
            "ticker": "BBB.TO",
            "exchange": "TSX",
            "instrument_currency": "CAD",
        }
    )
    remote.tables["paper_accounts"] = [remote_account]

    summary = paper_sync.pull_paper_state()
    assert summary["accounts"] == 1
    restored = Account.get(Account.name == "PAPER")
    assert len(restored.transactions) == 3
    symbols = {p.symbol for p in Ledger().get_positions(restored)}
    assert symbols == {"AAA.TO", "BBB.TO"}


def test_pull_keeps_offline_local_transaction_not_in_remote(monkeypatch):
    fake = FakeSupabase()
    _use_fake(monkeypatch, fake)
    ledger = Ledger()
    acc = _seed(ledger)
    paper_sync.push_paper_state()
    remote_before = copy.deepcopy(fake.rows("paper_accounts")[0])

    # Local makes an offline trade after the remote snapshot was saved.
    ledger.record_buy(
        acc,
        "LOCAL.TO",
        2,
        10.0,
        currency="CAD",
        trade_date=date(2026, 4, 1),
        external_id="paper:2026-04-01:LOCAL.TO:buy",
    )
    # Restore the pre-offline remote payload to simulate stale remote state.
    fake.tables["paper_accounts"] = [remote_before]

    summary = paper_sync.pull_paper_state()
    assert summary["kept_local"] == ["PAPER"]
    assert {p.symbol for p in Ledger().get_positions(acc)} >= {"AAA.TO", "LOCAL.TO"}


def test_pull_skips_non_paper_account_collision(monkeypatch):
    fake = FakeSupabase(
        rows={
            "paper_accounts": [
                {
                    "account": "CAD",
                    "currency": "CAD",
                    "kind": "paper",
                    "state": {"version": 1, "transactions": []},
                }
            ]
        }
    )
    _use_fake(monkeypatch, fake)
    real = Ledger().ensure_account("CAD", "CAD")
    assert paper_sync.pull_paper_state()["accounts"] == 0
    assert Account.get(Account.name == "CAD").kind == real.kind != "paper"


def test_snapshot_freshness_does_not_overwrite_newer_local(monkeypatch):
    fake = FakeSupabase()
    _use_fake(monkeypatch, fake)
    acc = _seed()
    old = _log_snapshot(acc, net_worth_cents=10_050_000)
    old.created_at = "2026-01-03T22:00:00Z"
    old.save()
    paper_sync.push_paper_state()

    # Local updates the same day's snapshot later (offline).
    old.net_worth_cents = 10_500_000
    old.created_at = "2026-01-04T01:00:00Z"
    old.save()
    # Remote still has the older snapshot payload.
    remote_row = fake.rows("paper_snapshots")[0]
    remote_row["net_worth_cents"] = 10_050_000
    remote_row["updated_at"] = "2026-01-03T22:00:00Z"

    summary = paper_sync.pull_paper_state()
    assert summary["snapshots"] == 0
    local_snap = PortfolioSnapshot.get_by_id(old.id)
    assert local_snap.net_worth_cents == 10_500_000


def test_compare_freshness_restores_newer_remote_capture(monkeypatch):
    fake = FakeSupabase()
    _use_fake(monkeypatch, fake)
    acc = _seed()
    _log_snapshot(acc)
    paper_sync.push_paper_state()

    remote_compare = {
        "account": "PAPER",
        "captured_on": "2026-01-03",
        "report_end": "2026-01-03",
        "benchmark": "VFV.TO",
        "payload": {
            "metrics": {"paper_twr": {"current": 0.25}},
            "holdings": {"paper": [], "real": []},
        },
        "captured_at": "2026-01-04T03:00:00Z",
        "updated_at": "2026-01-04T03:00:00Z",
    }
    fake.tables["paper_compare_snapshots"] = [remote_compare]
    PaperCompareSnapshot.create(
        account="PAPER",
        captured_on="2026-01-03",
        report_end="2026-01-03",
        benchmark="VFV.TO",
        payload=json.dumps({"metrics": {"paper_twr": {"current": 0.1}}}),
        captured_at="2026-01-03T22:00:00Z",
    )

    summary = paper_sync.pull_paper_state()
    assert summary["compares"] == 1
    row = PaperCompareSnapshot.get(
        (PaperCompareSnapshot.account == "PAPER")
        & (PaperCompareSnapshot.captured_on == "2026-01-03")
    )
    assert json.loads(row.payload)["metrics"]["paper_twr"]["current"] == 0.25


def test_settings_hydrate_only_without_local_overrides(monkeypatch):
    fake = FakeSupabase(
        rows={
            "paper_settings": [
                {"key": "paper_min_days", "value": "45"},
                {"key": "paper_benchmark", "value": '"XEQT.TO"'},
                {"key": "ignored", "value": "1"},
            ]
        }
    )
    _use_fake(monkeypatch, fake)

    summary = paper_sync.pull_paper_state()
    assert summary["settings"] == 2
    settings = paper.load_paper_settings()
    assert settings["paper_min_days"] == 45
    assert settings["paper_benchmark"] == "XEQT.TO"

    # A local override means remote settings no longer overwrite local config.
    Setting.update(value=json.dumps(120)).where(
        Setting.key == "paper_min_days"
    ).execute()
    paper_sync.pull_paper_state()
    assert paper.load_paper_settings()["paper_min_days"] == 120


def test_paper_commands_auto_pull_and_push_shared_state(monkeypatch):
    from src import planning

    fake = FakeSupabase()
    _use_fake(monkeypatch, fake)
    monkeypatch.setattr(
        planning,
        "build_context",
        lambda account=None, **kwargs: planning.PlanContext(
            net_worth_cad=5_000.0,
            cash_cad=5_000.0,
            fx_usd_cad=1.35,
            holdings={},
            account=account,
        ),
    )
    monkeypatch.setattr(
        "src.data_client.get_current_prices_batch",
        lambda tickers: {t: (100.0, 99.0) for t in tickers},
    )

    result = paper.init_paper(cash=5_000.0)
    assert result["created"] is True
    assert len(fake.rows("paper_accounts")) == 1
    account_row = fake.rows("paper_accounts")[0]
    assert account_row["account"] == "PAPER"
    assert len(account_row["state"]["transactions"]) == 1

    # A fresh local database recovers the account on init (idempotent).
    _reset_db()
    again = paper.init_paper(cash=5_000.0)
    assert again["created"] is False
    assert Account.get(Account.name == "PAPER").kind == "paper"

    # A run writes the new transaction and snapshot back to the shared table.
    paper.run_paper(
        tickers=["AAA.TO"],
        include_watchlist=False,
        trade_date=date(2026, 2, 2),
        plan_loader=lambda day: [
            {
                "ticker": "AAA.TO",
                "action": "Buy",
                "price": 50.0,
                "currency": "CAD",
                "suggested_shares": 2,
                "accepted": True,
            }
        ],
        source="trade_plan",
        account="PAPER",
    )
    assert len(fake.rows("paper_snapshots")) == 1


def test_paper_sync_cli_json_and_flags(monkeypatch):
    from typer.testing import CliRunner

    from main import app

    calls = {}

    def fake_sync(account=None, **kwargs):
        calls["sync"] = (account, kwargs)
        return {
            "account": account,
            "pulled": {
                "enabled": True,
                "accounts": 2,
                "snapshots": 3,
                "compares": 1,
                "settings": 7,
                "errors": [],
            },
            "pushed": {
                "enabled": True,
                "accounts": 2,
                "snapshots": 3,
                "compares": 1,
                "settings": 7,
                "errors": [],
            },
        }

    monkeypatch.setattr(paper_sync, "sync_paper_state", fake_sync)
    runner = CliRunner()
    result = runner.invoke(app, ["paper", "sync", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["pulled"]["accounts"] == 2
    assert calls["sync"][0] is None

    text = runner.invoke(app, ["paper", "sync"])
    assert text.exit_code == 0
    assert "Paper Sync" in text.output
    assert "Pull" in text.output and "Push" in text.output

    bad = runner.invoke(app, ["paper", "sync", "--pull-only", "--push-only"])
    assert bad.exit_code == 1
    assert "at most one" in bad.output
