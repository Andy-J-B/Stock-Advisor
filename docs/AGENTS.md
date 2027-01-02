# Agent Context — Stock Advisor

This is the fast-start guide for coding agents. Read this first, then
`README.md` for user-facing detail and `docs/features.md` for the feature
inventory. Keep changes consistent with the existing patterns; this codebase
favours small modules, explicit fallbacks, and exact integer arithmetic.

## What this repo is

A Python 3.12 terminal application for managing CAD/USD stock portfolios. It
combines:

- a local SQLite **append-only ledger** with FIFO/LIFO/average tax lots,
- live market data (yfinance, Alpha Vantage, FMP, Finnhub, FX),
- technical/risk/ML/anomaly analytics,
- Gemini 2.5 Flash reports with local fallbacks,
- a Streamlit history dashboard over optional Supabase/Postgres tables.

The app must remain usable without any API key. Every AI/network feature needs
a local or graceful fallback.

## Quick start

```bash
# from repo root
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# first run creates data/portfolio.db and seeds settings
.venv/bin/python main.py --help
.venv/bin/python main.py lots

# tests and lint
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check .
```

For an isolated database, set `STOCK_ADVISOR_DB=/tmp/agent-portfolio.db`.
Never edit committed runtime data under `data/`.

## Repository map

| Path | What lives there |
|---|---|
| `main.py` | Typer CLI entry point. All commands and Rich output formatting. |
| `launcher.py` | Interactive numbered menu that shells out to `main.py`. |
| `dashboard.py` | Read-only Streamlit viewer for Postgres history tables. |
| `src/database.py` | Peewee models, SQLite connection, views, TTL cache helpers, legacy JSON import. |
| `src/money.py` | Exact conversions: integer cents, micro-shares, FX e-8. |
| `src/instruments.py` | Ticker → currency/exchange resolution. |
| `src/ledger.py` | Append-only ledger, buys/sells/dividends/splits/transfers, lots, realized P&L, lot corrections, reconciliation. |
| `src/migrations/` | Versioned schema migrations (`m001`…`m007`) and runner/backups. |
| `src/portfolio.py` | Compatibility facade over the ledger plus FX conversion and Supabase auto-sync. |
| `src/paper.py` | Paper/shadow account lifecycle, plan execution (technical, daily `TRADE_PLAN`, and quant-alg `PREDICTIONS` consensus sources), status, compare/diff capture and paper alerts; pulls/pushes shared state around commands. |
| `src/paper_sync.py` | Shared paper state in Supabase (`paper_accounts`, `paper_snapshots`, `paper_compare_snapshots`, `paper_settings`) with offline fallback and local-vs-remote merge rules. |
| `src/paper_comparison.py` | Strategy comparison over a common window: real portfolio vs active paper accounts (`PAPER`, `TRADE_PLAN`, `PREDICTIONS`) vs benchmark, with TWR/XIRR/drawdown/net P&L, best-effort Supabase loading for the dashboard and local SQLite loading for `paper compare-all`. |
| `src/config.py`, `src/setup.py` | Risk-allocation settings and first-run seeding. |
| `src/data_client.py` | yfinance/FMP/Finnhub/FX calls + TTL caching + batch fetching. |
| `src/alpha_vantage.py` | Alpha Vantage client (news sentiment, fundamentals, technicals, movers). |
| `src/providers.py` | `DataProvider` protocol with yfinance/Alpha Vantage adapters. |
| `src/ticker_map.py` | Canadian `.TO`/`.NE` → US ticker resolution and 30-day cache. |
| `src/advisor.py` | Gemini prompts/orchestration plus FinBERT/structural fallback. |
| `src/chat_advisor.py` | `advisor-chat` conversational flow. |
| `src/sentiment.py` | FinBERT singleton and per-headline cache. |
| `src/indicators.py` | Pure-pandas RSI/MACD/Bollinger/ATR/EMA. |
| `src/risk.py` | VaR, CVaR, Sharpe, Sortino, max drawdown. |
| `src/optimizer.py` | PyPortfolioOpt wrapper and discrete share allocation. |
| `src/features.py` | Lagged ML features (shifted to avoid lookahead). |
| `src/ml_model.py` | LightGBM classifier, walk-forward CV, model persistence. |
| `src/anomaly.py` | Isolation Forest + Gaussian Mixture anomaly flags. |
| `src/screener.py` | S&P 500/TSX 60 analyst-consensus screener. |
| `src/brief.py` | Nightly conviction scoring, market overview, Supabase persist/notify. |
| `src/newsletter.py` | HTML daily newsletter rendering and SMTP send. |
| `src/investment_plan.py` | AI buy-plan prompt (portfolio + cash + headlines + ATH data) and rules-based fallback. |
| `src/github_dispatch.py` | `repository_dispatch` helper used by the dashboard's nightly-brief button. |
| `src/market_calendar.py` | NYSE/TSX trading-day guard used by CI and `--persist` commands. |
| `src/event_calendar.py` | Earnings/dividend/split + curated FOMC/CPI/GDP/jobs event calendar and countdown flags. |
| `src/alerts.py` | Alert rule CRUD, evaluation, cooldown, market-hours/quiet-hours guards, webhook/email delivery, Supabase mirror/pull. |
| `src/watchlist_zones.py` | Deterministic watchlist entry zones, buy triggers, latest conviction lookup (local + Supabase fallback), and `watchlist_zones` Supabase current-state mirror. |
| `src/supabase_maintenance.py` | Transactional date purge for bad Supabase runs (`main.py purge-date`). |
| `src/chart_dates.py` | Timezone-safe category date axes for dashboard charts (only real snapshot dates appear as ticks). |
| `src/market_leaders.py` | `stock-status` market-cap leaders snapshot. |
| `src/predictions.py`, `src/track_record.py` | Prediction import/evaluation and track-record analytics. |
| `src/repositories/`, `src/services/` | Thin data-access and read-model layers used by brief/dashboard. |
| `tests/` | Pytest suite. Each test module generally owns an in-memory SQLite fixture. |

## Data model and invariants

SQLite lives at `data/portfolio.db` (override with `STOCK_ADVISOR_DB`). The
schema is at version **7**; see `src/migrations/__init__.py`.

Core tables:

- `account` — one per currency/account. Cash is **derived**, never stored.
- `instrument` — ticker + exchange + currency identity.
- `txn` — append-only ledger. Every cash movement, trade, dividend, split,
  adjustment, and lot correction is a row. `cash_delta_cents` drives cash.
- `lot` — tax lots created on buys (or migration/opening positions). Tracks
  original/remaining quantity and cost basis in both instrument and account
  currency.
- `lot_disposal` — one row per lot consumption with realized P&L.
- `dividend`, `corporate_action`, snapshots, `setting`, `cache_entry`.
- `alert_rule`, `alert_event` — alert rules and fired-event history (P0.3);
  Supabase mirrors are `alert_rules`, `alert_events`, `alert_settings`.
  `entry_zone` rules resolve the live trade-plan entry range (no threshold).
- Watchlist entry zones are derived on demand by `src/watchlist_zones.py`; they
  add no local SQLite table (schema stays v6). Supabase `watchlist_zones` is a
  ticker-keyed current-state mirror written only by `watchlist zones --persist`.
- `v_position`, `v_account_cash` — derived views used by queries.

Critical rules:

1. **Money is integer cents**, shares are **micro-shares**, FX is **e-8**.
   Use `src/money.py` (`to_cents`, `from_cents`, `to_micros`, `to_e8`,
   `convert_cents`, `prorate_cents`, `divide_cents`). Do not use floats for
   persistence or accounting.
2. **Never mutate aggregate holdings/cash.** Add a `txn` row and, for trades,
   update/create lots and disposals. Ledger writes belong in `src/ledger.py`
   inside `db.atomic()`.
3. **Lots are mutable accounting records, transactions are not.** A correction
   updates the lot and appends a `lot_adjustment` txn for audit, rather than
   deleting history. See `Ledger.update_lot`.
4. **Idempotency:** externally sourced writes accept `external_id`; duplicate
   imports must not double-apply. Preserve this in new ingest paths.
5. **Tax lots:** buys create lots; sells consume them FIFO by default (LIFO and
   average also supported). Existing `lot_disposal` rows must be re-priced if a
   lot's cost basis changes.
6. **Reconciliation:** `Ledger.reconcile()` compares transaction quantities,
   lot quantities, and derived/raw cash. Ledger changes should keep
   `reconcile` clean.

## CLI structure

`main.py` is a single Typer app (`app`). Sub-apps:

- `lots` — callback lists lots; `lots edit LOT_ID` corrects legacy/estimated
  lots (date, cost per share/total cost, FX).
- `dividend` — `dividend add`, `dividend list`.

Most commands are flat (`add-stock`, `sell-stock`, `deposit`, `analyze`,
`predict`, `brief`, `track-record`, `newsletter`, …). Use
`.venv/bin/python main.py --help` for the live list.

When adding a command:

- Keep all user interaction and Rich formatting in `main.py`.
- Put business logic in `src/` (usually the ledger, a service, or a client).
- Use `_confirm(...)` for destructive actions and add a `--yes` bypass where
  automation needs it.
- Catch `ValueError` from domain code, print a red error, and exit non-zero
  for invalid input.

## Common change recipes

### Add or fix ledger behaviour

1. Add/modify methods in `src/ledger.py`.
2. Write inside `db.atomic()`; use `src/money.py` helpers.
3. Add tests to `tests/test_ledger.py` (in-memory DB fixture).
4. If it is user-facing, add a CLI wrapper in `main.py` and a
   `tests/test_cli_ledger.py` test.
5. Run `reconcile` assertions in tests when quantity/cash changes.

### Change the schema

1. Add `src/migrations/mNNN_description.py` with `VERSION`, `DESCRIPTION`,
   `up(db)`, `down(db)`.
2. Register it in `src/migrations/__init__.py`.
3. Update the Peewee model in `src/database.py` and any SQL views.
4. Add a migration test in `tests/test_migration.py`.
5. The runner backs up file databases and applies versions idempotently; do
   not edit old migrations after they ship.

### Add an external data source or field

- Put network calls in `src/data_client.py`, `src/alpha_vantage.py`, or a new
  client; never call HTTP from `main.py`.
- Cache with `CacheEntry` TTL helpers where practical.
- Handle missing keys/rate limits/timeouts by returning empty data so the
  command still works.
- Tests must mock network access (see `tests/test_cache.py`,
  `test_data_client` patterns, `monkeypatch` usage).

### Change scoring, brief, or predictions

- `src/brief.py` owns conviction scores and persistence; weights are stored in
  settings (`brief-weights`).
- `src/track_record.py` evaluates outcomes and predictors.
- `src/predictions.py` imports quant-alg snapshots idempotently.
- Keep ML features lagged by one bar (`src/features.py`) to avoid lookahead.
- Add focused tests in the matching `tests/test_*.py`.

### Work on the dashboard/newsletter

- `dashboard.py` reads Postgres history tables; it must not read/write the
  local ledger. Its sidebar trigger uses `src/github_dispatch.py` and the
  `GITHUB_REPO` / `GITHUB_DISPATCH_TOKEN` secrets. The Performance tab's
  strategy comparison lives in `src/paper_comparison.py`: keep pure computation
  separate from the best-effort loader, align every strategy to a shared
  window, and exclude archived paper accounts (`kind != 'paper'`).
- `src/newsletter.py` renders HTML and sends SMTP; preview/fallback must work
  without credentials. The optional watchlist-zones section is built
  best-effort with `limit=10` and omitted when empty.
- `src/investment_plan.py` builds the newsletter's AI buy plan from
  `portfolio.snapshot()` cash/holdings, `run.market` headlines and the
  `stock-status` distance-from-ATH rows. Gemini output is Markdown rendered
  safely by the newsletter; no key must yield a deterministic rules-based plan.
- Persist paths use `DATABASE_URL`/`DATABASE_REST_URL` + publishable key. Local
  commands should still work when those are absent.
- Paper accounts (`Account.kind = 'paper'`) are excluded from real portfolio
  state; never include them in real snapshots/ledger mirrors. Multiple paper
  strategies are isolated by account name (`PAPER` technical shadow,
  `TRADE_PLAN` daily brief trade-plan follower, `PREDICTIONS` quant-alg
  prediction tracker). `paper run --source trade-plan` reads the date's
  `trade_plans` rows via `brief.fetch_trade_plans`; `paper run --source
  predictions` reads non-stale `predictions` rows via
  `predictions.prediction_rows_for_date` and turns per-ticker directional
  consensus into deterministic plans (sorted by absolute conviction, `--limit`
  default 10). Keep the graceful empty/warning fallback when Supabase REST is
  unavailable, and preserve one-per-ticker-per-day idempotency for prediction
  reruns. `.github/workflows/prediction-snapshot.yml` initializes `PREDICTIONS`
  and runs the tracker after `sync-predictions`. `paper compare-all` (and
  `src.paper_comparison.load_local_strategy_comparison`) compares all active
  paper strategies plus real and benchmark over one common window; `paper-daily`
  publishes that comparison in its job summary/artifacts as well as the
  dashboard's Strategy Comparison tab.

## Testing conventions

- Tests use an in-memory Peewee DB and `init_db(skip_migration=True)`.
- CLI tests use `typer.testing.CliRunner` and widen the Rich console.
- Mock `src.data_client.get_usd_to_cad` and any network calls.
- Add regression tests for every bug fix; keep existing fixtures/patterns.
- Before committing: `.venv/bin/python -m pytest tests/ -q` and
  `.venv/bin/python -m ruff check .`.

## Gotchas

- `main.py` loads `.env` at import time. API keys are optional.
- The root Typer callback calls `setup.initialize_app()` on every invocation,
  which creates/seeds the database in non-interactive/CI mode.
- `portfolio.save()` is a deprecated no-op; write through the ledger.
- Local writes may auto-sync to Supabase unless `STOCK_ADVISOR_NO_SYNC` is set.
  Tests monkeypatch `src.portfolio._auto_sync_portfolio`.
- `docs/` is mostly git-ignored local notes; this file is tracked so agents can
  find it after checkout.
- Dates are stored as ISO `YYYY-MM-DD` text. Use `to_iso_date`.
- When a lot has disposals, changing its cost basis must also update
  `lot_disposal` cost basis and realized P&L. `Ledger.update_lot` is the
  reference implementation.
- Canadian tickers: `.TO` is TSX (CAD), `.NE` is a CDR (CAD). Use
  `ticker_map.py` rather than ad-hoc suffix stripping. Risk statistics and
  dashboard charts fall back from sparse `.NE` history to US-equivalent
  symbols (`ticker_map.us_candidate_tickers`) while keeping the original
  CDR ticker/currency for positions, weights and exposure.
- Holiday guard: nightly jobs and the CLI `--persist` commands are gated on
  both NYSE and TSX being open (`src/market_calendar.py`). Default "today" is
  `market_calendar.market_today()` on the NYSE/TSX Eastern clock
  (`America/New_York`), never the runner's UTC date — CI after 00:00 UTC must
  still treat the current Eastern session as today and stamp persisted
  `run_date`s with the market date. Use `market_today()` for new nightly date
  defaults rather than `date.today()`. Manual bypass is `--force` (CLI) or
  `force: true` (`workflow_dispatch`).
- Bad run cleanup: `python main.py purge-date YYYY-MM-DD [--dry-run] [--yes]`
  deletes date-keyed Supabase rows in one Postgres transaction
  (`src/supabase_maintenance.py`); current-state mirrors are untouched.
- Cron is `53 19 * * 1-5` (19:53 UTC) in `.github/workflows/nightly-brief.yml` —
  intentionally early to absorb GitHub Actions cron delays so runs land after
  US/TSX close.
- Supabase history tables are keyed by `run_date`; do not purge by `created_at`
  (prediction sync for a prior trading day may run after midnight UTC).

## Useful references

- `README.md` — commands, env vars, feature overview, schema notes.
- `docs/features.md` — detailed feature inventory and roadmap.
- `DB_SCHEMA_MIGRATION.md` — v1→v2 ledger design and acceptance criteria.
- `sql/supabase_brief.sql` — Postgres history-table DDL for the dashboard.
- `src/migrations/m001_initial.py` — canonical ledger tables/views.
