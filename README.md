# Terminal Stock Advisor

Python CLI tool for managing stock portfolios across CAD/USD accounts, tracking live prices, and getting AI-driven investment advice backed by quantitative analysis, FinBERT sentiment, and LightGBM predictions.

**Version:** 0.2.0

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py          # first launch runs setup wizard
```

Optional interactive menu:

```bash
.venv/bin/python launcher.py
```

## Environment Variables

`.env` file in project root (all optional; app works without them):

| Variable               | Purpose                                                                                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY`       | AI reports via Gemini 2.5 Flash (`research`, `analyze`, `market-update`, `portfolio-news`, `rebalance`) |
| `ALPHAVANTAGE_API_KEY` | News sentiment, fundamentals, technical indicators, price fallback                                      |
| `FINNHUB_API_KEY`      | Macro news                                                                                              |
| `NEWSAPI_API_KEY`      | Macro news fallback                                                                                     |
| `FMP_API_KEY`          | Advanced fundamentals (key-metrics-ttm)                                                                                |
| `DATABASE_URL`         | Postgres connection string (Supabase) for `brief --persist` (direct connection URI) |
| `DATABASE_REST_URL`    | Supabase PostgREST base URL (e.g. `https://<ref>.supabase.co/rest/v1`)              |
| `SUPABASE_PUBLISHABLE_KEY` | Supabase **publishable** key (`sb_publishable_...`) for PostgREST inserts       |
| `NOTIFY_WEBHOOK_URL`   | Discord/Slack/Telegram webhook for `brief --notify`, `alerts` and failure alerts |
| `SMTP_HOST`            | SMTP server for the daily newsletter (e.g. `smtp.gmail.com`)                              |
| `SMTP_PORT`            | SMTP port (default `587` STARTTLS)                                                        |
| `SMTP_USER`            | SMTP login (e.g. your Gmail address)                                                      |
| `SMTP_PASSWORD`        | SMTP **App Password** (not your Gmail password)                                           |
| `EMAIL_FROM`           | Sender address (defaults to `SMTP_USER`)                                                  |
| `EMAIL_FROM_NAME`      | Sender display name (default `Stock Advisor`)                                             |
| `EMAIL_TO`             | Recipient address(es), comma-separated (default `080.abae@gmail.com`)                     |
| `STOCK_ADVISOR_DB`     | Override the SQLite path (default `data/portfolio.db`); handy for testing migrations      |
| `STOCK_ADVISOR_US_BENCHMARK` | Default US benchmark symbol for `performance`/dashboard (default `VFV.TO`)            |
| `STOCK_ADVISOR_CA_BENCHMARK` | Default Canadian benchmark symbol for `performance`/dashboard (default `XIU.TO`)     |
| `STOCK_ADVISOR_NO_SYNC`| Set to any value to skip the Supabase auto-sync after local ledger writes                 |

Without `GEMINI_API_KEY`, commands fall back to locally-computed analysis.

## Commands

### Analysis & Advice

| Command              | Description                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------- |
| `analyze`            | Full portfolio review: risk metrics, technical indicators, FinBERT sentiment, Gemini AI allocation advice |
| `optimize-portfolio` | Mean-variance optimization (max-sharpe, min-volatility, efficient-risk) via PyPortfolioOpt                |
| `predict TICKER`     | LightGBM directional prediction (1-day or 5-day horizon) with walk-forward CV                             |
| `market-update`      | Macro news sentiment + Isolation Forest anomaly detection on holdings                                     |
| `portfolio-news`     | Per-ticker news sentiment with headline-level FinBERT breakdown                                           |
| `research TICKER`    | Deep-dive analyst report on a single ticker via Gemini                                                    |
| `top-buys`           | Multi-factor buy screen (analysts, quality, valuation, growth, momentum, risk) + AI investment case      |
| `stock-status`       | Market leaders by market cap (US + Canada): price, all-time high, distance from ATH, analyst opinions      |
| `risk-report [--period 2y] [--benchmark TICKER] [--check] [--json]` | Actual-weight concentration, exposure, correlation/clustering, beta, VaR/CVaR, stress tests and limit breaches (`--check` exits non-zero on breach) |
| `backtest [--strategy conviction\|top-buys\|trade-plans] [--start D] [--rebalance weekly] [--top 10] [--walk-forward] [--json]` | Event-driven long-only backtest with costs, benchmark/cash comparison and walk-forward top-N selection |
| `calendar [--days 14] [--tickers ...] [--no-macro] [--json]` | Upcoming earnings, ex-dividend, dividend pay, split and curated US macro events (FOMC/CPI/GDP/jobs), with countdown flags |
| `alerts <action> [...]` | Alert rules and intraday monitor: `add`, `list`, `remove`, `pause`, `resume`, `test`, `check [--dry-run] [--pull] [--persist]`, `mute`, `unmute`, `quiet-hours`, `events` |

### Portfolio Management

| Command                                        | Description                                       |
| ---------------------------------------------- | ------------------------------------------------- |
| `add-stock TICKER SHARES PRICE --account USD --currency USD [--date] [--fee] [--fx-rate]` | Add a purchase as a new FIFO lot (debits account cash) |
| `sell-stock TICKER SHARES PRICE --account USD [--date] [--fee] [--fx-rate] [--method fifo]` | Sell shares; proceeds stay in the selling account and realized P&L is recorded |
| `deposit AMOUNT --account USD --currency USD [--date]` | Deposit cash into an account (auto-converts to the account currency) |
| `view-portfolio`                               | Show all accounts + global CAD summary            |
| `remove-stock TICKER --account USD [--price]`  | Remove shares: a sale with `--price`, otherwise a write-off |
| `set-initial AMOUNT --account USD`             | Set initial cash balance                          |
| `update-cash AMOUNT --account USD [--date]`    | Adjust cash balance via an adjustment transaction |
| `export [--transactions] [--lots] [--include-paper]` | Export holdings, ledger transactions or lots to CSV |
| `dividends` | Show projected annual dividend income |
| `history [--account] [--ticker] [--from] [--to] [--include-paper]` | List ledger transactions |
| `lots [--account] [--ticker] [--all] [--include-paper]` | Show open (or all) tax lots with lot IDs |
| `lots edit LOT_ID [--date] [--cost] [--total-cost] [--fx-rate] [--yes]` | Correct an estimated/legacy lot's acquired date and cost basis (re-prices existing disposals and writes an audit transaction) |
| `realized [--account] [--ticker] [--year] [--include-paper]` | Show realized P&L per disposal and totals |
| `dividend add/list [--include-paper]`          | Record and review actual cash dividends |
| `transfer AMOUNT --from CAD --to USD [--date]` | Move cash between accounts with linked transactions |
| `reconcile [--account]`                        | Verify cash, positions and lots against the ledger |
| `migrate-db [--drop-legacy]`                   | Apply migrations / drop archived `legacy_*` tables |
| `import-csv FILE [--account]`                  | Import broker transactions idempotently via `external_id` |
| `paper <action> [...]`                         | Paper trading / shadow portfolio: `init`, `status`, `run`, `compare`, `sync`, `alerts`, `config` |

### Paper trading / shadow portfolio (`paper`)

A paper account is a normal ledger account with `Account.kind = 'paper'`: it uses
the same append-only ledger, FIFO lots, deposits, prices, FX rules, deterministic
trade plans and alert engine as the real portfolio. It is deliberately excluded
from real net worth, aggregate snapshots, auto-sync, risk limits, performance
reports, the nightly brief and alerts unless you run the paper-scoped commands
explicitly. Ledger listings (`history`, `lots`, `realized`, `dividend list`,
`export`, and repository/service queries) also exclude paper and archived-paper
accounts by default; pass `--include-paper` or an explicit `--account PAPER`
(e.g. `history --account PAPER`, `export --account PAPER`) to inspect them.
For how the daily brief turns quantitative signals into actions and position
sizes, see [`docs/trade-plan-explanation.md`](docs/trade-plan-explanation.md).

```bash
python main.py paper init [--account PAPER] [--cash 100000] [--currency CAD] [--benchmark VFV.TO] [--reset]
python main.py paper status [--account PAPER] [--require-eligible] [--json]
python main.py paper run [--account NAME] [--source technical|trade-plan|predictions] [--tickers NVDA,MSFT.TO] [--limit 10] [--no-watchlist] [--remote-watchlist] [--dry-run] [--ignore-earnings] [--date 2026-01-02]
python main.py paper compare [--account PAPER] [--since 2026-01-01] [--period 1y] [--benchmark VFV.TO] [--capture/--no-capture] [--json]
python main.py paper compare-all [--accounts PAPER,TRADE_PLAN,PREDICTIONS] [--since 2026-01-01] [--period 1y] [--benchmark VFV.TO] [--json]
python main.py paper alerts [--account PAPER] [--now 2026-06-15T15:00:00Z] [--json]
python main.py paper sync [--account NAME] [--pull-only|--push-only] [--json]
python main.py paper config [--virtual-cash 100000] [--benchmark VFV.TO] [--min-days 90] [--commission-bps 10] [--slippage-bps 5] [--fx-spread-bps 10]

# Dedicated account that follows the nightly brief's daily trade plans
python main.py paper init --account TRADE_PLAN
python main.py paper run --account TRADE_PLAN --source trade-plan
python main.py paper status --account TRADE_PLAN
python main.py paper compare --account TRADE_PLAN

# Dedicated account that tracks imported quant-alg predictions
python main.py paper init --account PREDICTIONS
python main.py paper run --account PREDICTIONS --source predictions --date 2026-01-02
python main.py paper status --account PREDICTIONS
python main.py paper compare --account PREDICTIONS

# Side-by-side comparison of every paper strategy + real + benchmark
python main.py paper compare-all
```

- **`paper init`** creates the `PAPER` account with virtual cash (default CAD
  100,000); rerunning is idempotent. `--account NAME` creates an isolated paper
  account (for example `TRADE_PLAN`); each paper account has its own ledger,
  daily snapshots and compare history. `--reset` archives the old account as
  `NAME_ARCHIVED_YYYYMMDD` (keeping its ledger history) and starts a fresh one.
- **`paper status`** shows paper value, cash, invested, unrealized/total return,
  ledger P&L reconciliation and the promotion gate (at least `paper_min_days`,
  default 90, of forward history with a positive total return). The gate
  breakdown includes history/return met flags and `days_remaining`;
  `--require-eligible` exits non-zero when the gate is not met so scripts and
  future automation can enforce it.
- **`paper run`** (default `--source technical`) builds plans with a
  paper-scoped `PlanContext` (paper net worth, cash and holdings), using
  explicit `--tickers` or paper holdings + watchlist. `--remote-watchlist` also
  merges the Supabase-mirrored watchlist (used by the scheduled workflow so
  ephemeral runners still get a universe). BUY/ADD plans require an accepted
  plan and positive shares; sells are capped at the holding size. Fills apply
  adverse slippage, an adverse FX spread on cross-currency trades and a
  commission in the account currency (defaults 10 bps commission, 5 bps
  slippage, 10 bps FX spread match `BacktestConfig`), enforce available paper
  cash, convert USD/CAD with the account FX helper, and use a deterministic
  `paper:<date>:<ticker>:<action>` `external_id` so reruns report `duplicate`
  instead of double-trading. It logs only per-account paper snapshots (never the
  real aggregate); `--dry-run` writes nothing.
- **`paper run --source trade-plan`** tracks the nightly brief's daily trade
  plan: it reads the day's persisted `trade_plans` rows from Supabase (written
  by `brief --persist`) and mirrors them into the dedicated `TRADE_PLAN` paper
  account (create it first with `paper init --account TRADE_PLAN`). It uses the
  plan's ticker, action, price, currency, `suggested_shares` and `accepted`
  flag: accepted BUY/ADD plans execute, TRIM/SELL plans are capped at the paper
  holding, and HOLD/rejected/no-share plans are reported as `ignored`/`skipped`
  in the run JSON. Fills use the same slippage, FX and commission rules and a
  deterministic `paper-plan:<date>:<ticker>:<action>` `external_id` (transaction
  note `Trade-plan paper <Action>`), so reruns are idempotent. It logs the
  account's own snapshot; if Supabase REST is unconfigured or no plans exist
  for the date it warns and still records an unchanged snapshot without
  trading. Inspect it with `paper status --account TRADE_PLAN` and
  `paper compare --account TRADE_PLAN`.
- **`paper run --source predictions`** tracks the quant-alg prediction
  snapshots imported by `sync-predictions`: it reads the day's prediction rows
  from Supabase `predictions` (local SQLite fallback) and mirrors the
  per-ticker consensus into the dedicated `PREDICTIONS` paper account (create
  it first with `paper init --account PREDICTIONS`). Stale-tier rows are
  excluded; every remaining row (any predictor or horizon) gets one directional
  vote (`+1`/`-1`; `0` is a no-call). Per ticker, conviction is
  `(bullish - bearish) / (bullish + bearish) * 100`; ties produce no plan.
  Results are sorted by strongest absolute consensus (capped by `--limit`,
  default 10), fed through the deterministic planner with the consensus
  conviction/recommendation for sizing, stops and risk limits, and executed
  with the same costs. A bullish call buys/adds (or trims if overweight); a
  bearish call trims a held position or is ignored when unheld. Each plan's
  notes include the vote/horizon/tier breakdown. Fills use deterministic
  `paper-pred:<date>:<ticker>:<action>` external IDs and the tracker treats any
  prior transaction for the same ticker/date as `duplicate` on reruns, so
  re-running a snapshot is idempotent even though plans are re-sized from the
  paper portfolio. If there are no rows or no directional consensus it warns
  and logs an unchanged snapshot. `.github/workflows/prediction-snapshot.yml`
  initializes `PREDICTIONS` and runs this tracker immediately after
  `sync-predictions`, sharing state through the same Supabase `paper_*` tables.
- **`paper compare`** aligns the paper account, the real portfolio and the same
  benchmark to the later of paper inception and the requested `--since`/period
  start, then reports TWR, XIRR, max drawdown, net P&L and excess returns.
  Each compare stores a per-account/day `paper_compare_snapshot` (metrics +
  paper/real holdings). The next compare includes a `diff` (JSON) and a
  "Changes since <previous capture>" table (CLI) with metric deltas and
  added/removed/changed holdings; rerunning on the same day updates that day's
  capture in place, and `--no-capture` computes the diff without saving.
- **`paper compare-all`** builds one side-by-side strategy table and common
  calendar window for all active paper accounts (by default `PAPER`,
  `TRADE_PLAN`, `PREDICTIONS` and any other active paper accounts), the real
  portfolio and the benchmark. Use `--accounts` to select a subset. It reads
  shared paper state pulled from Supabase, reports TWR/XIRR/max drawdown/net
  P&L/excess returns, and writes no compare diff capture (use `paper compare`
  for per-account day-over-day diffs).
- **Daily schedule** — `.github/workflows/paper-daily.yml` runs weekdays after
  the US/TSX close (22:23 UTC) through the same NYSE/TSX trading-day guard,
  shares paper accounts, snapshots, compare baselines and settings through the
  Supabase `paper_*` tables (with the Actions cache kept as an additional
  fallback), initializes both `PAPER` and
  `TRADE_PLAN`, runs the technical `paper run --remote-watchlist` and the
  trade-plan `paper run --account TRADE_PLAN --source trade-plan`, then captures
  both `paper compare` diffs and the all-strategy `paper compare-all` snapshot,
  writes both metric/diff tables plus the all-strategy comparison and the day's
  plan-execution counts to the job summary, and uploads the JSON
  `paper-run.json` / `paper-compare.json` / `paper-plan-run.json` /
  `paper-plan-compare.json` / `paper-compare-all.json` artifacts. Manual dispatch accepts `force` and
  `tickers`; set the optional `PAPER_TICKERS` repo variable to override the
  technical watchlist. Locally, schedule the same cycle after close, e.g.:
  `15 18 * * 1-5 cd /path/to/Stock-Advisor && .venv/bin/python main.py paper init && .venv/bin/python main.py paper init --account TRADE_PLAN && .venv/bin/python main.py paper run && .venv/bin/python main.py paper run --account TRADE_PLAN --source trade-plan && .venv/bin/python main.py paper compare && .venv/bin/python main.py paper compare --account TRADE_PLAN`.
- **Shared local/CI state** — paper accounts, daily snapshots, compare captures
  and paper settings are mirrored to Supabase (`paper_accounts`,
  `paper_snapshots`, `paper_compare_snapshots`, `paper_settings`; run
  `sql/supabase_brief.sql` once). `paper init`, `paper run`, `paper compare`,
  `paper status` and `paper alerts` pull remote paper state before acting and
  mutating commands push it back, so local and the scheduled GitHub Actions
  runner converge on one paper ledger instead of maintaining separate accounts.
  Remote state is adopted when it has newer transactions; offline local
  transactions are preserved and pushed on the next sync. The real portfolio
  mirrors are never touched. Paper settings hydrate only when the local DB has
  no explicit paper overrides, so a local `paper config` becomes the shared
  setting. Use `paper sync` for an explicit pull+push (or `--pull-only` /
  `--push-only`); sync is best-effort and a no-op when REST credentials are
  absent or `STOCK_ADVISOR_NO_SYNC=1`.
- **Dashboard strategy comparison** — the dashboard **Performance** tab adds a
  **Strategy Comparison** section (and cumulative-return chart) over the same
  common calendar window for the real portfolio, `PAPER` (technical shadow),
  `TRADE_PLAN` (daily trade-plan follower), `PREDICTIONS` (quant-alg prediction
  consensus) and the benchmark. It reads the shared `paper_accounts` /
  `paper_snapshots` / `paper_settings` tables (archived paper accounts
  excluded), aligns TWR/XIRR/drawdown/net P&L and shows excess return vs
  benchmark and vs real, so you can judge whether any paper strategy is worth
  adopting instead of the current real planner.
- **`paper alerts`** evaluates the same active alert rules (ticker levels from
  paper-scoped plans, concentration from the paper snapshot, drawdown from the
  paper equity curve) with the same market-hours guard and quote/history
  providers. It is strictly a dry run: no events are recorded, real rule
  cooldowns are untouched and no notifications are delivered.
- **Costs and settings** live in `setting` (`paper_virtual_cash`,
  `paper_currency`, `paper_benchmark`, `paper_min_days`, `paper_commission_bps`,
  `paper_slippage_bps`, `paper_fx_spread_bps`), editable through `paper config`
  or `settings`.

### Nightly Brief & History

| Command | Description |
|---|---|
| `brief [--tickers ...] [--persist] [--notify] [--evaluate] [--ingest-predictions PATH]` | Score every holding/watchlist ticker with a conviction score [-100, +100] |
| `track-record [--since D] [--horizon 1,7,30] [--group action] [--ticker X]` | Measure hit rate, excess return vs benchmark, IC and decile spread |
| `track-record --predictor ID / --compare` | Evaluate imported quant-alg predictors instead of (or beside) the composite |
| `import-predictions <snapshot-dir>` | Idempotently import a quant-alg prediction snapshot into local SQLite |
| `sync-predictions <snapshot-dir>` | Import, mirror to Supabase `predictions`, and evaluate rolling pending 1/7/30-day horizons (the dispatch workflow then runs the `PREDICTIONS` paper tracker) |
| `brief-weights --sentiment 0.25 --ml 0.30` | View/update conviction scoring weights |
| `watchlist show / add --ticker X / remove --ticker X` | Manage watchlist tickers (scored by `brief`) |
| `watchlist zones [--json] [--persist] [--limit N]` | Entry zones, stop/targets, conviction and "what would make me buy this" for each watchlist name |
| `newsletter` | Build + email today's daily HTML newsletter |
| `dashboard.py` | Streamlit app to browse conviction history day by day |

### Configuration

| Command     | Description                                                                |
| ----------- | -------------------------------------------------------------------------- |
| `settings`  | View/update risk allocation, trade-plan limits and portfolio risk limits (`--max-top5`, `--max-currency`, `--max-cluster`, `--max-beta`, `--max-drawdown`, `--var-95-limit`, `--cluster-correlation`, `--min-rr`, `--earnings-warn-days`, `--earnings-block-days`) |
| `rebalance` | Suggest rebalancing trades to match target allocation                      |

### Risk limits (`risk-report`)

`risk-report` uses actual CAD position weights (cash included) rather than an
equal-weight proxy. Limits live in the `setting` table (manage them with
`settings` flags) and default to:

| Setting | Default | Meaning |
|---|---|---|
| `max_position_pct` | 10% | Largest single position as % of net worth |
| `max_top5_pct` | 60% | Combined top-5 weight as % of net worth |
| `min_cash_pct` | 5% | Minimum cash reserve (breached below) |
| `max_sector_pct` | 25% | Sector exposure (unknown sectors are flagged, not limit-checked) |
| `max_currency_pct` | 90% | Currency exposure including cash |
| `max_cluster_pct` | 35% | Combined weight of a correlated cluster |
| `cluster_correlation` | 0.70 | Pairwise correlation threshold for clusters |
| `max_beta` | 1.5 | Portfolio beta vs benchmark (warning) |
| `var_95_limit_pct` | 5% | Daily 95% historical VaR loss as % of net worth (warning) |
| `max_drawdown_pct` | 25% | Raw snapshot net-worth peak-to-trough (warning; cash flows included) |

Correlation, beta and VaR require at least 30 overlapping daily returns; when
history is insufficient the report says so instead of showing fabricated
numbers. Canadian CDR tickers (`.NE`, e.g. `NVDA.NE`, `GOOG.NE`, `VISA.NE`)
fall back to their US-listed equivalents (`NVDA`, `GOOG`, `V`) for price
history when the CDR's own series is missing or too short, while keeping the
original ticker and CAD currency for weights and exposure. USD/CAD listings of
the same security (`V`/`VISA.NE`, `BRK-B`/`BRK.TO`, `MU`/`MU.NE`) collapse into
one exposure for correlation and hidden-concentration clusters instead of being
compared as duplicate holdings. When both listings have history, correlation
and beta use whichever series has the most observations (usually the US listing).
Known ETFs whose provider metadata omits a sector use static approximate sector
look-through: `VFV.TO` (S&P 500), `VCE.TO` (S&P/TSX Composite) and
`KILO-B.TO`/`KILO.B.TO` (gold). Historical and
hypothetical stress figures are estimates with their assumptions shown. Run
`python main.py risk-report --check` in CI/scheduled jobs to exit non-zero on
any breach.

### Backtesting (`backtest`)

`backtest` runs a deterministic, event-driven, long-only portfolio using
persisted signals (`conviction` scores, `top-buys` picks or buy/add
`trade-plans`). It is reproducible and explicitly no-lookahead: a signal dated
`t` is only eligible at a rebalance strictly after `t`, and trades execute at
that rebalance day's close. Rebalance cadence is `daily`, `weekly` (first
trading day of each ISO week) or `monthly` (first trading day of each month);
the top-N signals are equal-weighted and names without an actual bar on the
rebalance date are not traded (missing marks are forward-filled for valuation).

Costs default to 10 bps commission (plus optional flat `--commission-per-trade`),
5 bps slippage and a 10 bps FX spread on non-CAD listings; USD prices and a USD
benchmark are converted with stored `CAD=X` history (1.35 fallback with a
warning if unavailable). Metrics include CAGR, annualized volatility, Sharpe,
Sortino, max drawdown, Calmar, closed-trade hit rate, annualized one-way
turnover, average exposure, alpha/beta, benchmark and excess return, and cash
return. Results are price-return only (no dividends, taxes or corporate
actions) and current/persisted universes can carry survivorship bias.

`--walk-forward` selects `--top` from `--top-grid` on rolling `--train-days`
windows and evaluates it on the following out-of-sample `--test-days` window,
chain-linking the test returns into one OOS curve. Small samples (<60 trading
days, or too short for a fold) and missing data emit explicit warnings.
`--json` returns the full curve, trades, folds and warnings.

```bash
python main.py backtest --strategy conviction --start 2020-01-01 --rebalance weekly --top 10
python main.py backtest --strategy top-buys --walk-forward --top-grid 5,10,15
```

### Alerts & intraday monitor (`alerts`)

Alert rules live in SQLite (`alert_rule`, `alert_event`) and can be mirrored to
Supabase (`alert_rules`, `alert_events`, `alert_settings`) so scheduled CI
runners start from shared state. Rule types: `price_above`, `price_below`,
`pct_move`, `stop_hit`, `target_hit`, `conviction_flip`, `rsi_overbought`,
`rsi_oversold`, `volume_spike`, `earnings_tomorrow`, `ex_dividend_tomorrow`,
`entry_zone`, `concentration_breach`, `drawdown_breach`. `entry_zone` resolves
the ticker's current trade-plan entry range (no threshold needed) and fires
when price is inside it; `conviction_flip` fires on a score jump of ±25 or a
crossing of the ±25 action thresholds. Ticker rules fire only when that
ticker's exchange (NYSE for US symbols, TSX for `.TO`/`.NE`) is in its regular
session (09:30–16:00 ET on a trading day); portfolio rules evaluate whenever
either market is open.

```bash
python main.py alerts add --type price_above --ticker AAPL --threshold 200 --severity warning --cooldown 60
python main.py alerts add --type stop_hit --ticker AAPL      # levels resolved from the trade plan
python main.py alerts add --type entry_zone --ticker AAPL   # fires when price enters the plan buy zone
python main.py alerts list [--active-only] [--json]
python main.py alerts test 1 [--dry-run]
python main.py alerts check --dry-run          # prints what would fire; sends/records nothing
python main.py alerts check --pull --persist   # used by the intraday workflow
python main.py alerts mute | unmute
python main.py alerts quiet-hours --start 22:00 --end 07:00 --timezone America/Toronto
python main.py alerts events [--limit 20] [--json]
```

Behaviour and guarantees:

- **Cooldown per rule** — the same rule cannot fire twice within its
  `--cooldown` window (minutes, default 60). Fired rules record
  `last_fired_at` in SQLite/Supabase.
- **Market-hours guard** — ticker alerts are skipped when the relevant
  exchange is closed; `--now ISO-8601` overrides the evaluation timestamp.
- **Failed data is not a trigger** — quote/history/plan/portfolio fetch errors
  and missing data produce warnings and never a false `stop_hit`.
- **Quiet hours / mute-all** — suppress evaluation during configured local time
  windows or when muted (`alerts mute`, or the dashboard toggle).
- **Delivery** — `NOTIFY_WEBHOOK_URL` (Discord `content` payload for Discord,
  otherwise `text`) and optional SMTP email when `SMTP_HOST` is configured;
  set `ALERTS_EMAIL=0` to skip email.
- **CI:** `.github/workflows/intraday-alerts.yml` runs
  `alerts check --pull --persist` every 30 minutes on weekdays
  (`*/30 13-21 * * 1-5`) and on manual dispatch. It needs `DATABASE_REST_URL`,
  `SUPABASE_PUBLISHABLE_KEY`, `NOTIFY_WEBHOOK_URL` and optional `SMTP_*`
  secrets.

### Event calendar (`calendar`)

`calendar --days 14` lists upcoming events in the inclusive window `[today,
today + N]` for holdings + watchlist (override with `--tickers`) plus a curated
US macro schedule: FOMC decisions, CPI releases, advance GDP and the Employment
Situation / jobs report, from Federal Reserve, BLS and BEA published calendars.
Corporate dates come from Yahoo Finance (`earnings`, `ex-dividend`, `dividend
pay` and `split`) and are estimates — confirm before trading. The macro
schedule is date-bounded; a window beyond coverage emits a warning rather than
silently implying no later events. Use `--no-macro` to omit macro items, pass
`--tickers ""` for macro only, or `--json` for machine-readable output.

`brief` and the daily newsletter automatically include upcoming event flags
such as `earnings in 2 days`, `ex-dividend tomorrow` and `FOMC in 3 days`
(best-effort: missing provider data never fails the brief).

An optional earnings blackout rule blocks new buys within `N` days of an
earnings date: configure with `settings --earnings-block-days 3` (default 0 =
disabled; valid 0–90). During a blackout, BUY/ADD plans are downgraded to
WATCH/HOLD with an explanation; override a single plan with
`python main.py plan TICKER --ignore-earnings`.

```bash
python main.py calendar --days 14
python main.py calendar --days 30 --tickers NVDA,MSFT.TO
python main.py settings --earnings-block-days 3 --earnings-warn-days 7
python main.py plan NVDA --ignore-earnings
```

### Watchlist entry zones (`watchlist zones`)

`python main.py watchlist zones [--json] [--persist] [--limit N]` turns each
watchlist name into a concrete buy decision using the same deterministic trade
plan as `plan`: current price, conviction badge (±25), entry zone, stop,
targets, R:R and a plain-English "what would make me buy this" trigger. It
never chases: names above the zone show the pullback level, names below show
what they need to reclaim, and rejected or low-conviction plans explain what
must change. Conviction comes from the latest local brief recommendation,
falling back to the latest Supabase `brief_runs`/`ticker_scores` composite.
Missing price/plan data is isolated per ticker with a warning.

`--persist` upserts the current-state `watchlist_zones` table in Supabase
(pruning departed tickers) for the dashboard tab and nightly workflow; `--json`
emits the full payload. Add alerts for zone entries
(`alerts add --type entry_zone --ticker X`) and conviction threshold crossings
(`alerts add --type conviction_flip --ticker X`, default jump ±25 or crossing
±25). The nightly brief workflow refreshes the Supabase mirror, the newsletter
renders up to 10 watchlist names with the same trigger, and the dashboard's
Watchlist Zones tab shows the current mirror.

```bash
python main.py watchlist zones
python main.py watchlist zones --limit 10 --json
python main.py watchlist zones --persist
```

## How `top-buys` Works

`top-buys` does **not** rank stocks by analyst target upside alone. It uses a
two-stage funnel so a 500-name universe stays practical:

1. **Cheap analyst pass** — pull consensus ratings and price targets for every
   ticker; drop names with thin coverage, net-bearish ratings, or no upside.
2. **Deep investigation** — for a candidate pool (default: 6× the requested
   result count, minimum 50), pull fundamentals, one year of price history,
   recommendation trends, and recent analyst rating/price-target revisions.
   Only then is the final ranking produced.

### Final score (0–100)

| Pillar | Weight | What it measures | What earns a high score |
|---|---|---|---|
| Analyst conviction | 28% | Consensus, coverage, target confidence, revisions, upside | Many analysts rate it buy/strong buy, targets are rising and not widely dispersed, coverage is deep |
| Business quality | 24% | Profitability, returns on capital, cash generation, balance sheet | High/stable ROE & ROA, strong margins, positive free cash flow, modest debt, healthy liquidity |
| Valuation | 18% | Multiples relative to growth and cash flow | Reasonable PEG, forward P/E, EV/EBITDA and P/FCF; attractive FCF yield |
| Growth | 18% | Revenue, earnings, and forward-EPS trajectory | Durable double-digit growth rather than a one-off bounce |
| Momentum | 12% | Trend, 3/6-month returns, RSI, distance from 52-week high | Constructive uptrend, not overbought; pullbacks are acceptable when fundamentals are strong |
| Risk penalty | −0–25 | Negative FCF, over-leverage, high beta, high short interest, stale/wide targets, micro-cap liquidity, extreme volatility | Penalties are shown explicitly with the pick |

The CLI prints each pillar score (`A/Q/V/G/M`) plus plain-English score drivers,
so a high rank can always be traced back to specific evidence.

### What “Strong Buy” means here

A **Strong Buy** requires broad agreement: bullish and *improving* analyst
consensus, a high-quality business, a valuation that is not stretched, real
growth, and momentum that is not deteriorating. A 100% target upside on a
weak, over-levered, cash-burning company will **not** outrank a fairly valued
high-quality compounder. The AI deep-dive is then asked to challenge the model,
explain why the market may be mispricing the stock, and state the bear case.

### What “Underrated” means here

**Underrated** is flagged when business quality, valuation, and growth are
strong but price momentum and/or consensus have not caught up. It highlights
companies where the market may be overlooking durable fundamentals because of a
temporary setback, an out-of-favour sector, thin coverage, or a sentiment
disconnect. It is a research lead, not a guarantee — the deep-dive prompt
explicitly asks what would make the analyst pass.

```bash
python main.py top-buys --limit 10
python main.py top-buys --tickers MSFT,NVDA,UNH,JPM --limit 4
python main.py top-buys --universe sp500,tsx60 --pool-size 80

# persist the ranked screen + AI case so the nightly email and dashboard can use it
python main.py top-buys --limit 10 --persist
```

## How `stock-status` Works

`stock-status` snapshots the largest US and Canadian companies by live market
cap, then reports where each one trades relative to its all-time high and what
sell-side analysts currently think. Candidate lists are re-ranked by live market
cap at runtime, so names drift in and out automatically.

```bash
python main.py stock-status                       # top 15 US + 5 Canada
python main.py stock-status --us 20 --ca 10
python main.py stock-status --tickers MSFT,NVDA,RY.TO
python main.py stock-status --sort ath            # furthest below ATH first

# persist the snapshot so the nightly email and dashboard can use it
python main.py stock-status --us 15 --ca 5 --persist
```

Columns include price, day change, market cap, trailing/forward P/E, dividend
yield, 52-week range, all-time high + date, distance from ATH, analyst rating
counts, consensus and mean target upside. ATH uses split-adjusted intraday highs
(not dividend-adjusted), so it matches what charting sites display.

## Architecture

```
Stock-Advisor/
├── main.py                 # Typer CLI entry point (20+ commands)
├── launcher.py             # Interactive command menu
├── dashboard.py            # Streamlit history dashboard (reads Supabase)
├── requirements.txt
├── .env                    # API keys (git-ignored)
├── data/                   # Runtime state (git-ignored)
│   ├── portfolio.db        # SQLite database (Peewee ORM)
│   ├── backups/            # Automatic DB backups taken before migrations
│   ├── settings.json       # Legacy config (auto-imported once, no longer created)
│   ├── portfolio.json      # Legacy portfolio (auto-imported once, no longer created)
│   └── models/             # Persisted LightGBM pickles
└── src/
    ├── database.py         # Peewee ORM models + cache helpers + JSON migration
    ├── money.py            # Exact integer cents / micro-shares / FX e-8 helpers
    ├── instruments.py      # Ticker → currency/exchange resolution
    ├── ledger.py           # Append-only transaction ledger, FIFO/LIFO lots, reconciliation
    ├── migrations/         # Versioned schema runner + v1→v2 backfill
    ├── portfolio.py        # Compatibility facade over the ledger + FX conversion + net worth
    ├── config.py           # Risk allocation settings
    ├── setup.py            # First-run setup (seeds the setting table)
    ├── data_client.py      # yfinance + FMP + Finnhub + FX data fetching
    ├── alpha_vantage.py    # Alpha Vantage API client (news, fundamentals, technicals)
    ├── providers.py        # DataProvider protocol + adapter implementations
    ├── ticker_map.py       # Canadian (.NE/.TO) to US ticker resolution
    ├── advisor.py          # Gemini AI orchestration + fallbacks
    ├── sentiment.py        # FinBERT singleton + headline caching
    ├── indicators.py       # RSI, MACD, Bollinger Bands, ATR, EMA (pure pandas)
    ├── risk.py             # VaR, CVaR, Sharpe, Sortino, Max Drawdown
    ├── event_calendar.py   # Earnings / dividend / split + curated macro calendar
    ├── alerts.py           # Alert rules, intraday evaluation, cooldown, webhook/email delivery
    ├── watchlist_zones.py  # Watchlist entry zones, buy triggers, conviction lookup, Supabase mirror
    ├── optimizer.py        # PyPortfolioOpt wrapper + discrete allocation
    ├── features.py         # Lagged feature engineering (no lookahead bias)
    ├── ml_model.py         # LightGBM classifier (walk-forward CV, auto-retrain)
    ├── anomaly.py          # Isolation Forest + GMM anomaly detection
    ├── screener.py         # Multi-factor stock screener (top-buys)
    ├── market_leaders.py   # Market-cap leaders + ATH distance + analyst opinions (stock-status)
    ├── newsletter.py       # Daily HTML email (render, SMTP, preview)
    └── brief.py            # Composite conviction scoring + market snapshot (nightly brief)
```

## Nightly Brief & History Dashboard

Two-part feature: score every ticker nightly, then browse that history day by day.

### How the conviction score works

`brief` computes a single **[-100, +100] conviction score** per ticker per day by aggregating
existing modules — no new data sources. Weights are configurable via
`brief-weights` (defaults: sentiment 0.25, technical 0.20, ML 0.30, analyst 0.25).

```
conviction = 0.25*sentiment + 0.20*technical + 0.30*ml_pred + 0.25*analyst  (+ anomaly penalty −25)
```

| Component | Source | Normalized |
|---|---|---|
| Sentiment | FinBERT compound (avg of latest 10 headlines) | −100..+100 |
| Technical | `indicators.py` RSI/MACD/BB/EMA signals | −100..+100 |
| ML | LightGBM P(up) 5-day horizon | P(up) 0..1 → −100..+100 |
| Analyst | buy/hold/sell consensus ratio (`screener.py`) | −100..+100 |
| Anomaly | Isolation Forest flag | −25 if flagged |

Raw components are stored alongside the composite so the dashboard can show *why* a score
moved, and weightings can be backtested retroactively.

On every run the brief also enriches each score with live context and stores it:
current price + daily % change, the top news headline used, the analyst
bull/hold/bear breakdown, a signal-agreement label (how much the four factors
agree), the anomaly detail (which days were unusual and why), the portfolio
weight/market value if the ticker is held, a rule-based action suggestion, and —
when a previous run exists — the composite delta and rank change. Deltas, biggest
movers, new entrants/exits and newly flagged anomalies show up in the CLI table,
the webhook, and the dashboard.

On every run the brief also snapshots a **market overview** (best-effort — any
failed source is skipped, never fails the run): close + daily % change for the
S&P 500, NASDAQ, and TSX 60 (from yfinance), plus the top 5 macro headlines
(Finnhub → NewsAPI fallback). This non-stock context is stored per run and
surfaced in the webhook message and the dashboard.

### Running the brief

```bash
python main.py brief                          # score holdings + watchlist + market snapshot, console only
python main.py brief --tickers MSFT,NVDA      # override ticker list
python main.py brief --persist                # write scores + market snapshot to Supabase Postgres
python main.py brief --persist --notify       # + post summary to Discord/Slack webhook
python main.py brief --persist --notify --evaluate  # + score prior signals against stored prices
# persist refuses non-trading days unless --force is passed

# outcome tracking / track record
python main.py track-record --since 2026-01-01 --horizon 5,20,60
python main.py track-record --group action
python main.py track-record --ticker NVDA
python main.py track-record --benchmark XIU.TO --json

# manage the tickers the brief scores
python main.py watchlist add --ticker NVDA
python main.py watchlist add --ticker MSFT,MU
python main.py watchlist remove --ticker NVDA
python main.py watchlist show

# tune weights (normalized to sum 1.0)
python main.py brief-weights --sentiment 0.30 --ml 0.30
```

### Track record (did the advice work?)

`track-record` closes the feedback loop. For every historical signal it:

- enters at the **first close after** the signal date (never the signal-day close, so there is no lookahead);
- exits 1/7/30 trading days later (configurable with `--horizon`);
- compares the return with a same-currency benchmark (`SPY` for US, `XIU.TO`
  for `.TO` tickers; override with `--benchmark`);
- reports hit rate by action, mean/median excess return, maximum adverse
  excursion, the information coefficient (Spearman score vs forward return)
  and the top-minus-bottom score decile spread.

The report always shows the observation count and refuses to over-claim below
30 observations. Signals with missing prices are skipped and logged, never
treated as zero. Outcomes are stored in `signal_outcomes` (Supabase) and the
local `signal_outcome` table, and mirrored into
`recommendations.outcome_1d/7d/30d` when a matching recommendation exists.
Horizons that have not reached their exit bar yet are stored as `pending` rows
with a `bars_elapsed` counter (shown in the dashboard), and once complete they
are skipped on later runs unless their entry/exit bars change. See
[`docs/track-record.md`](docs/track-record.md) for the full lifecycle.

The nightly workflow runs the evaluator automatically via `brief --evaluate`.

### Imported predictions (quant-alg)

quant-alg emits immutable prediction snapshots (Parquet + JSONL + `manifest.json`)
for its research-tier fixed-horizon heads. Stock-Advisor evaluates them through
the exact same no-lookahead path as the composite, and persists the full loop
outside ephemeral GitHub Actions runs:

```bash
# Local/legacy import + evaluation
python main.py import-predictions ../GitHub/quant-alg/data/predictions/<snapshot>
python main.py track-record --predictor quant_alg.tree_fixed_horizon \
  --since 2023-01-01 --source local

# Production sync: import, mirror to Supabase predictions, evaluate rolling window
python main.py sync-predictions ../GitHub/quant-alg/data/predictions/<snapshot>
```

`sync-predictions` mirrors normalized rows into the Supabase `predictions` table
(keyed by `(run_date, ticker, horizon_days, predictor)`) and evaluates every
tracked prediction for the snapshot's predictors and horizons over a rolling
lookback window (default 90 calendar days; override with `--lookback-days` or
`--since`). This is what lets a pending 7d/30d row survive across workflow runs,
refresh its `bars_elapsed` progress each day, and mature in place when its exit
bar arrives. In CI use `--require-supabase` so an incomplete mirror fails the
job instead of silently losing pending rows.

The quant-alg daily workflow dispatches each snapshot to
`.github/workflows/prediction-snapshot.yml` (`repository_dispatch` event type
`prediction-snapshot`). That workflow validates the embedded manifest/JSONL,
mirrors to Supabase, and runs `sync-predictions --require-supabase --json`.
It reuses the existing `SUPABASE_DB_URL`, `SUPABASE_REST_URL` and
`SUPABASE_PUBLISHABLE_KEY` Actions secrets; the dispatch token
(`STOCK_ADVISOR_DISPATCH_TOKEN`) is configured on the quant-alg side. If the
dispatch is not configured, download the quant-alg snapshot artifact and run
`sync-predictions` manually.

For the composite nightly brief, an optional local import remains available:

```bash
python main.py brief --ingest-predictions <snapshot> --evaluate --source local
```

Ingest and imported-prediction evaluation are isolated: a missing or corrupt
snapshot prints a warning and never blocks the composite track record. Rows are
keyed by `(run_date, ticker, horizon_days, predictor)`, so re-imports are
idempotent. `direction=0` is a no-call: it counts toward coverage, never toward
hit rate.

The Track Record dashboard tab is built around prediction progress:

- filters: history window (defaults to **All history**, with rolling windows
  and custom dates), horizons, predictors, tiers (stale hidden by default) and
  actions;
- overall KPIs: predictions tracked, matured, in progress, completion
  percentage, matured hit rate and directional coverage;
- **Progress by horizon** cards/table for 1/7/30-day horizons: matured vs
  in-progress counts, upcoming maturity, hit rate, coverage, mean/strategy
  excess, MAE and Brier;
- **Progress over time** stacked bars by signal date;
- **In progress** queue with entry date/price, `bars_elapsed / horizon`,
  remaining bars, probability and a progress bar;
- **Progress by predictor** and **Progress by tier** tables, probability
  calibration (matured rows only), predictor × horizon detail, score deciles,
  best/worst matured calls, and a diagnostics panel with latest dates/models.

Pending rows are never mixed into hit rate or calibration; a research-tier
warning is shown whenever `tier="research"` rows are visible.

### Persisting to Supabase

1. Create a Supabase project, open the SQL editor, run `sql/supabase_brief.sql`.
2. Add these to `.env` (or GitHub Actions secrets):
   - `DATABASE_URL` — **Settings → Database → Connection string → Direct connection → URI** (replace the password placeholder)
   - `DATABASE_REST_URL` — `Settings → API → Project URL` + `/rest/v1`
   - `SUPABASE_PUBLISHABLE_KEY` — `Settings → API → Publishable key` (`sb_publishable_...`). Use the **publishable** key (not the legacy `anon`, which is deprecated by end of 2026; not the secret key, which bypasses RLS). The RLS policies in the schema grant it read + write on these tables.
3. `python main.py brief --persist` upserts into:
   - `brief_runs` — one row per `run_date` (weights used + ticker list)
   - `ticker_scores` — one row per (run, ticker) with composite + raw components + enrichment (`price`, `day_change_pct`, `top_headline`, `analyst_breakdown`, `signal_agreement`, `anomaly_detail`, `portfolio_weight`, `recommendation`)
   - `market_overview` — one row per `run_date` (indices + top news snapshot). Each news item is normalized to `{title, publisher, link, summary, published_at, image, category, tickers}` by `src/news.py`; items are deduped and capped at 2 per publisher so the list stays diverse
   - `price_bars_daily` — daily OHLCV for the scored universe plus the track-record/dashboard benchmarks (`SPY`, `VFV.TO`, `XIU.TO`), so outcome evaluation and the dashboard share one stored history
   - `signal_outcomes` — one row per (signal date, ticker, horizon, predictor, benchmark): forward return, benchmark return, excess return, MAE, hit/miss, predictor/tier/probability/direction and component scores; rows are `pending` until the exit bar exists, with a `bars_elapsed` progress counter
   - `predictions` — durable source of truth for imported quant-alg predictions (run date, ticker, horizon, predictor, direction, `probability_up`, tier, model id, snapshot id); written by `sync-predictions` so pending horizons can mature in later ephemeral workflow runs
   - `recommendations` — one row per (run, ticker) with the action and score; the track record fills `outcome_1d/7d/30d` on these rows
   - `trade_plans` — the day's compact action plans (entry zone, stop, targets, suggested shares/size, risk, R:R, warnings/notes) keyed by `(run_id, ticker)` so the dashboard can show them by date and `paper run --source trade-plan` can track them in the `TRADE_PLAN` paper account
   - `watchlist` — the current watchlist, synced after any change and after a `--persist`
   - Portfolio (normalized, mirroring the local SQLite DB):
     - `portfolio_snapshots` — one aggregate row per `run_date` (all metrics in CAD); re-running the same day overwrites it in place instead of adding a second entry
     - `portfolio_snapshot_items` — per-holding breakdown of each snapshot
       (`ticker`, `account`, `shares`, `avg_price`, `price`, day/return deltas)
     - `portfolio_holdings` — current positions (portfolio of record) with
       `currency` and `cost_basis_cad`, kept in sync and pruned on every persist
     - `portfolio_accounts` — per-account `cash`/`initial_cash`, so a CI brief
       (no local DB) can rebuild the exact net worth
     - Ledger mirror (append-only history; deterministic `ledger_id` upserts):
       `ledger_transactions`, `ledger_lots`, `ledger_disposals`,
       `ledger_dividends`
4. `python main.py top-buys --persist` upserts the multi-factor screen into:
   - `top_buys_runs` — one row per `run_date` (universe, weights, pick count, AI narrative)
   - `top_buys_picks` — one ranked row per finalist (price, target, upside, score,
     verdict, pillar scores, analyst breakdown, tags, score drivers, risk flags)
5. `python main.py stock-status --persist` upserts the market-leaders snapshot into:
   - `stock_status_runs` — one row per `run_date` (universe, sort, counts, group names)
   - `stock_status_rows` — one ranked row per company per group (price, day change,
     market cap, P/E, dividend yield, 52-week range, ATH + date, distance from ATH,
     target, upside, analyst counts, consensus)
6. `python main.py watchlist zones --persist` upserts the current-state
   `watchlist_zones` mirror (per-ticker entry zone, stop/targets, conviction,
   zone status and "what would make me buy this"; departed tickers are pruned).
7. `python main.py brief --notify` posts the score summary **plus the market recap** to your webhook.

### Automated nightly runs

`.github/workflows/nightly-brief.yml` runs `brief --persist --notify --evaluate`
on a cron (weekdays 19:53 UTC — intentionally early to absorb GitHub Actions
scheduling delays so runs land after US/TSX close) and posts a failure alert
to your webhook. A fast `guard` job checks the NYSE and
TSX calendars (`src/market_calendar.py`, via `exchange_calendars`) and skips
every nightly job on weekends and exchange holidays (Christmas, Good Friday,
Thanksgiving, Canada Day, Boxing Day, etc.) so a stale-price brief is never
persisted. The guard and nightly `run_date`s use the NYSE/TSX Eastern clock
(`America/New_York`), not the UTC runner date, so a run after midnight UTC on
a still-open Eastern trading day is not skipped or mislabeled as tomorrow.
Manual `workflow_dispatch` runs accept `force: true` to bypass the
guard; the CLI `--persist` commands also refuse non-trading days unless
`--force` is passed. The `--evaluate` step stores price bars and forward
outcomes for the track record. A follow-up `top-buys` job runs `python main.py
top-buys --limit 10 --persist`, a `stock-status` job runs `python main.py
stock-status --us 30 --ca 5 --persist`, and the `newsletter` job runs after all
of them (it still sends if either enrichment job fails). A
`watchlist zones --persist` step refreshes the `watchlist_zones` mirror after
the brief (`continue-on-error`, so it never blocks the newsletter).
(`.gitlab-ci.yml` provides the same dispatch for running it on GitLab
schedules instead.) Add the API keys + `DATABASE_URL`/`DATABASE_REST_URL`/
`SUPABASE_PUBLISHABLE_KEY`/`NOTIFY_WEBHOOK_URL` as repo Actions secrets (or
GitLab project CI/CD variables). Run `sql/supabase_brief.sql` once before the
first nightly run so the enrichment jobs can persist to the `top_buys_*`,
`stock_status_*`, `price_bars_daily`, `signal_outcomes`, `trade_plans`,
`predictions` and `watchlist_zones` tables.

### Purging a bad run date

If a bad nightly run lands in Supabase (for example a holiday dispatch created
a duplicate snapshot, scores and pending outcomes), remove every date-keyed row
for that run date in one transaction:

```bash
python main.py purge-date 2026-12-25 --dry-run   # show row counts per table
python main.py purge-date 2026-12-25             # confirm, then delete
python main.py purge-date 2026-12-25 --yes       # non-interactive / CI
```

It uses `DATABASE_URL` (or `SUPABASE_DB_URL`) and deletes `brief_runs`,
`ticker_scores`, `recommendations`, `trade_plans`, `market_overview`, `portfolio_snapshots`
(and items), `top_buys_runs` (and picks), `stock_status_runs` (and rows),
`signal_outcomes`, `predictions`, `price_bars_daily` and
`position_performance_daily` rows scoped to that date. Current-state mirrors
(`portfolio_holdings`, `portfolio_accounts`, `ledger_*`, `watchlist`,
`watchlist_zones`) are intentionally untouched. The same operation is available from Actions via
`.github/workflows/purge-date.yml` (`workflow_dispatch` input `date`, optional
`dry_run`; or a `repository_dispatch` event `purge-date` with
`{"date": "YYYY-MM-DD"}`). Purge by `run_date`: data synced for a valid prior
run date (for example quant-alg predictions for Dec 24 synced early on Dec 25)
is not removed by purging Dec 25. Later nightly runs can also re-upsert
historical `price_bars_daily` rows for a purged date; the dashboard benchmark
and allocation charts are driven by `portfolio_snapshots` /
`portfolio_snapshot_items`, so those tabs stop showing a purged date as soon as
the page is reloaded.

### Prediction snapshot sync workflow

`.github/workflows/prediction-snapshot.yml` listens for the
`prediction-snapshot` repository dispatch from quant-alg. It decodes the
base64 manifest + JSONL (`src/predictions.py:materialize_dispatch_payload`),
verifies the snapshot contract and `content_sha`, then runs
`python main.py sync-predictions <snapshot> --source auto --require-supabase --json`.
No newsletter or composite brief is sent by this workflow. Configure the same
Supabase secrets as the nightly brief; a failed sync posts a webhook alert if
`NOTIFY_WEBHOOK_URL` is set.

### Daily newsletter (email)

After the nightly brief, a `newsletter` job in the same workflow builds an
HTML digest and emails it via Gmail SMTP (stdlib `smtplib`, no extra deps):

- **Executive summary** (Gemini when available, local rule-based fallback)
- **Market snapshot** — index closes/changes + top headlines
- **Portfolio** — per-position shares/price/value/weight + net-worth KPIs
- **Investment Plan** (after Portfolio) — Gemini 2.5 Flash writes a concrete,
  conditional buy ladder from the live portfolio, total combined cash, today's
  headlines and the largest stocks' distance from their all-time highs (the
  `stock-status --us 30` data). It recommends the deployment pace (weekly/dip
  tranches, time of day), exact CAD amounts per ticker, the target 40% safe /
  ~55–60% growth split, trims, and risk rules. Without a Gemini key a
  deterministic rules-based plan is rendered instead.
- **Top stocks to consider** and **Watch out** buckets from the conviction scores
- **Valuation snapshot** — market cap, P/E (TTM + forward), price/book,
  dividend yield, 52-week range, target price (best-effort via yfinance)
- **Company news** for the day's top movers
- **Watchlist entry zones** — up to 10 names with price, buy zone, stop/targets,
  conviction and "what would make me buy this" (best-effort; omitted when no
  zones are available)
- **Top Buys** (bottom section) — the persisted multi-factor screen: rank, price,
  upside, score, verdict, tags, score drivers, risk flags, summary stats
  (average score/upside, Strong Buy count) and the AI investment case. Loaded
  from the `top_buys_runs` / `top_buys_picks` tables written by the nightly
  `top-buys` job; omitted gracefully when no screen is available.
- **Market Leaders — Stock Status** (bottom section) — the persisted snapshot of
  the largest US/Canadian companies: price, day change, distance from the
  all-time high, market cap, analyst consensus, upside, plus summary stats
  (average distance from ATH/upside, Strong Buy count) grouped by market. Loaded
  from the `stock_status_runs` / `stock_status_rows` tables written by the
  nightly `stock-status` job; omitted gracefully when no snapshot is available.

```bash
python main.py newsletter                 # build + send
python main.py newsletter --no-send       # write data/newsletter_<date>.html only
python main.py newsletter --preview       # force preview even with SMTP configured
python main.py newsletter --no-plan       # skip the AI investment plan section
```

The investment-plan target profile lives in the `investment_plan_profile`
setting (defaults: 30% core index ETFs, 10% gold, 55% growth/tech, 5%
defensives, 5 weekly tranches, 12% single-name cap). It is loaded and merged
over defaults by `src/config.py`, so a partial JSON override only changes the
fields you supply.

To receive it: create a Gmail **App Password** (Google Account → Security →
2-Step Verification → App passwords) and set `SMTP_HOST=smtp.gmail.com`,
`SMTP_USER=<your gmail>`, `SMTP_PASSWORD=<app password>`, `EMAIL_TO=080.abae@gmail.com`
in `.env` (local) or as GitHub Actions secrets (CI). Without SMTP configured the
command just saves the HTML preview to `data/`, so the layout can be checked
before first send. The newsletter reuses the latest Supabase portfolio snapshot
(written by `brief --persist` into `portfolio_snapshots` + its
`portfolio_snapshot_items`) when the local SQLite DB has no holdings, so it works
headless in CI.

### History dashboard (Streamlit)

```bash
pip install -r requirements.txt
cp .streamlit/secrets.example.toml .streamlit/secrets.toml   # fill in DATABASE_URL
streamlit run dashboard.py
```

The dashboard is a pure read-only viewer over the Postgres history tables
(**no coupling to the local `portfolio.db`**). Snapshot date charts (including
**Performance vs Benchmark** and **Allocation Over Time**) label only dates that
actually exist in `portfolio_snapshots`; missing or purged dates are not drawn
as intermediate axis ticks or shifted by browser timezone. Reload the page
after a `purge-date` run to refresh the date slider. Its sidebar can also trigger the
GitHub Actions nightly-brief workflow (see below):
- Prev/◀/▶/next buttons + date slider to scrub through days
- **Overview** tab defaults to **Live prices**: re-prices the latest synced holdings (`portfolio_holdings` / `portfolio_accounts`, falling back to the latest snapshot) with live Yahoo Finance quotes + FX, shows net worth / invested / cash / day change / all-time / peak, and a per-stock table with live price, day change, CAD value/P&L, 52-week range, P/E, dividend yield, market cap, beta and analyst target. Use the toggle to return to the stored snapshot for the selected date and the refresh button to bust the 60s quote cache. Live quotes and stats degrade to stored snapshot prices/cost basis when offline.
- Market overview for the selected day: S&P 500 / NASDAQ / TSX 60 close + daily change, and an enriched **Market News** panel (up to 10 deduped headlines spread across publishers, each with a clickable link, publisher, relative timestamp, category badge, related-ticker chips and a summary). Older stored rows with only title/publisher/link still render cleanly.
- Color-coded conviction table with per-component breakdown, anomaly flags, price, daily % change, Δ vs the previous run (color-coded), signal agreement, and action hint
- Score distribution histogram and a Biggest Movers panel for the selected day
- Per-ticker history line chart (composite + all 4 components over time), plus a component breakdown area chart
- **Risk Limits** tab: actual-weight concentration (top 1/5/10, HHI, effective holdings), sector/country/currency/asset-type exposure bars (cash included), daily-return correlation heatmap with correlated clusters, regression beta, estimated loss on a −10% market move, actual-weight VaR/CVaR, net-worth drawdown, historical/hypothetical stress table with assumptions, limit breach status and data warnings.
- **Performance** tab: real portfolio TWR/benchmark analysis plus **Strategy Comparison** — common-window table and cumulative-return chart comparing real, `PAPER`, `TRADE_PLAN`, `PREDICTIONS` and benchmark with TWR, XIRR, max drawdown, net P&L, excess vs benchmark and vs real. Uses the shared `paper_*` tables, excludes archived paper accounts and degrades to an explanatory empty state until at least two shared daily snapshots exist.
- **Trade Plans** tab: the selected day's persisted P0.2 action plans — summary metrics (plans, buy/add, trim/avoid, suggested size), ranked table (action, entry zone, stop, targets, suggested shares/size, risk, R:R, warnings) and expandable plan details (basis, conviction, earnings, thesis, invalidation, tax note and data warnings). Shows a hint to rerun `sql/supabase_brief.sql` if the table is missing.
- **Top Buys** tab: the selected day's multi-factor screen — summary metrics, score bar chart, ranked table (pillar scores, upside, coverage, risk penalty), expandable score drivers/risk flags, and the AI investment case. Falls back to the latest saved screen when the selected date has none.
- **Stock Status** tab: the selected day's market-leaders snapshot — summary metrics (names, average distance from ATH/upside, Strong Buy count), group filter, distance-from-ATH bar chart, ranked table (market cap, P/E, 52-week range, ATH, consensus, upside), and expandable analyst breakdowns. Falls back to the latest saved snapshot when the selected date has none.
- **Transactions** tab: mirrored ledger rows up to the selected day, filterable by account/ticker, with quantity, price, fee, cash delta, currency and FX rate.
- **Tax Lots** tab: open lots by default (toggle to include closed), filterable by account/ticker, showing acquired date, remaining quantity, cost per share, account-currency and CAD cost basis, source and whether the lot is an estimate.
- **Watchlist Zones** tab: current entry zone, stop/targets, conviction, zone status and "what would make me buy this" for each watchlist name from the `watchlist_zones` mirror, with summary metrics (names, in entry zone, buy candidates) and a hint when the table is missing or empty.
- Expandable per-ticker details panel: top headline, analyst breakdown, signal agreement, anomaly detail, action suggestion, and full reasoning

#### Trigger the nightly brief from the dashboard

The sidebar has a **🚀 Run nightly brief now** button. It POSTs a
`repository_dispatch` event (`nightly-brief`) to
`https://api.github.com/repos/<owner>/<repo>/dispatches`, which starts
`.github/workflows/nightly-brief.yml` on the repository's default branch.

Add these to `.streamlit/secrets.toml` locally (or the Streamlit Cloud app
secrets):

```toml
GITHUB_REPO = "owner/Stock-Advisor"
GITHUB_DISPATCH_TOKEN = "github_pat_..."
# optional, defaults to nightly-brief
# GITHUB_DISPATCH_EVENT = "nightly-brief"
```

The PAT only needs permission to create repository dispatch events:

- **Classic PAT**: `repo` scope for a private repository, `public_repo` for a public one.
- **Fine-grained PAT**: repository permission **Contents → Read and write**.

The workflow still uses its own existing Actions secrets (`GEMINI_API_KEY`,
`DATABASE_*`, `SMTP_*`, etc.); the dashboard token is only used to start it.
Dispatches are asynchronous, so the new run appears in the Actions tab a few
seconds later. `GITHUB_TOKEN` is accepted as a fallback name for
`GITHUB_DISPATCH_TOKEN`.

## Key Subsystems

### Data Layer

SQLite (`data/portfolio.db`) stores an **append-only transaction ledger**, FIFO tax lots, settings, and a generic cache with TTLs (prices: 5min, news: 1h, fundamentals: 24h, ticker maps: 30d). Parallel fetching via `ThreadPoolExecutor`. FX conversion uses a free exchange-rate API.

All money, share quantities and FX rates are stored as exact integers:

| Value | Storage | Example |
|---|---|---|
| Money | integer cents | `$123.45` → `12345` |
| Shares | integer micro-shares | `1.234567` → `1234567` |
| FX | integer e-8 | `1.3652` → `136520000` |

Every buy, sell, deposit, withdrawal, dividend, split and adjustment is a row in `txn`. Lots are created on buys and consumed FIFO (LIFO/average also supported); each consumption writes a `lot_disposal` with realized P&L. `portfolio.load()` and `portfolio.snapshot()` keep their previous dict shapes, so existing callers (CLI, brief, newsletter) work unchanged. `portfolio.save()` is a deprecated no-op — writes go through the ledger.

Schema changes are applied by a versioned runner (`src/migrations/runner.py`): it records versions in `schema_version`, backs up the database before applying, and is idempotent. The v1→v2 migration renames the old `account`/`holding` tables to `legacy_*`, creates the ledger tables, backfills estimated lots from `avg_price`, then reconciles cash and positions. Legacy tables are kept for one release; `python main.py migrate-db --drop-legacy` removes them after reconciliation passes. Run `python main.py reconcile` any time to verify cash, positions and lots against the ledger.

> `DB_SCHEMA_MIGRATION.md` documents the design and acceptance criteria behind this schema.

### Canadian Ticker Handling

Portfolios support Canadian-listed securities (CDRs `.NE`, TSX `.TO`). `ticker_map.py` resolves them to US equivalents (`VISA.NE` to `V`, `GOOG.NE` to `GOOG`, `NVDA.NE` to `NVDA`, `BRK.TO` to `BRK-B`) using a static map, suffix stripping, and yfinance exchange validation. Risk statistics (`risk-report` and the dashboard Risk Limits tab) also fall back to the US listing's price history when a CDR has only sparse local bars; nightly briefs persist those US proxy bars to `price_bars_daily` as well. Unresolved tickers fall back to related market news (`KILO-B.TO` to `GLD`, `VFV.TO` to `SPY`).

### Technical Indicators

Pure-pandas implementation (no `pandas-ta`): RSI-14, MACD 12/26/9, Bollinger Bands 20/2, ATR-14, EMA 20/50. `interpret_signals()` produces readable overbought/oversold/crossover summaries.

### Sentiment Analysis

FinBERT (`ProsusAI/finbert`) scores news headlines as positive/neutral/negative. Compound scores cached per-headline in the database with 24h TTL.

### AI Reports

Gemini 2.5 Flash (`google-genai` SDK) generates market outlook, portfolio analysis, ticker deep-dives, and rebalancing suggestions. Prompts include sector exposure, macro context, and ticker-specific fundamentals.

### ML Prediction

LightGBM classifier trained on lagged price features (returns, volatility, RSI, MACD, Bollinger %B, ATR, EMA spread, volume z-score, optional VIX/10Y macro features). Walk-forward `TimeSeriesSplit` CV. Models persisted per ticker/horizon and auto-retrained after 7 days.

### Portfolio Optimization

PyPortfolioOpt wrapper for mean-variance optimization. Objectives: max-sharpe, min-volatility, efficient-risk. Outputs optimal weights and discrete share allocation given available cash.

### Anomaly Detection

Isolation Forest and Gaussian Mixture models on `volume_zscore`, `volatility_20d`, `return_1d` feature vectors. Flags unusual patterns in portfolio holdings.

### Stock Screener

Fetches S&P 500 / TSX 60 constituents from Wikipedia (cached 7d), narrows the universe on analyst consensus, then investigates the finalists on business quality, valuation, growth, momentum, recommendation revisions and risk. Every pick ships with component scores, plain-English drivers and an AI deep-dive that is asked to argue the bear case.

## Tech Stack

| Component              | Library                                             |
| ---------------------- | --------------------------------------------------- |
| CLI                    | Typer 0.25.0                                        |
| Terminal output        | Rich 15.0.0                                         |
| History dashboard      | Streamlit 1.63.0, Plotly 6.9.0                      |
| Database               | Peewee 4.0.5 (SQLite)                               |
| Market Data            | yfinance 1.3.0, Alpha Vantage, FMP, Finnhub         |
| Technical Indicators   | Pure pandas                                         |
| Portfolio Optimization | PyPortfolioOpt 1.6.0                                |
| Sentiment              | FinBERT (ProsusAI/finbert) via transformers + torch |
| ML Prediction          | LightGBM 4.7.0 + scikit-learn 1.9.0                 |
| Anomaly Detection      | scikit-learn (Isolation Forest, Gaussian Mixture)   |
| AI Reports             | google-genai (Gemini 2.5 Flash)                     |
| FX Rates               | Exchange-API (Fawaz Ahmed)                          |

## Testing

```bash
.venv/bin/python -m pytest tests/ -v
```

740 tests across 55 files: cache, database, migrations (v1→v2 backfill + reconciliation + failure restore), ledger (FIFO/LIFO/average, FX, splits, dividends, transfers), money rounding, portfolio facade, repositories/services, CLI ledger commands, setup, indicators, risk (including actual-weight limits and CDR→US history fallback), optimizer, sentiment, features, ML model, anomaly detection, screener (pillar scores, risk flags, revisions, multi-factor ranking), brief (scores, market overview, enrichment + recommendations, Supabase ledger mirror), newsletter (render, exec summary, fundamentals, recipients, SMTP, preview, watchlist zones), event calendar (corporate dates, macro schedule, earnings blackout), alerts (rules, evaluation, cooldown, market hours, delivery, Supabase mirror, entry-zone kind), watchlist entry zones (status, buy triggers, conviction lookup, Supabase mirror, CLI), Canadian-to-US ticker mapping, and CLI helpers.

CI: ruff lint + pytest with coverage (Python 3.12). `run_brief()` is headless-safe under CI/non-TTY (default risk allocation instead of the interactive setup prompt).
