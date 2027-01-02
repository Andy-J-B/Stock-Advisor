# How Trade Plans Are Built

Daily trade plans are **rule-based and deterministic**. They are not generated
by an LLM or Gemini: the nightly `brief` computes a quantitative conviction
score for each ticker, then `src/planning.py` turns that score plus portfolio
context into an action, entry/stop/target levels, and suggested share size.
Because every input and threshold is explicit, the same data produces the same
plan.

The inputs mix **ML predictions, NLP sentiment, technical indicators, analyst
consensus statistics, and anomaly detection**. The final plan is a rules layer
on top of those signals.

## 1. Daily conviction score (`src/brief.py`)

For every ticker in holdings ∪ watchlist, `brief` computes a composite score in
`[-100, +100]`:

```text
composite =
    0.25 × sentiment
  + 0.20 × technical
  + 0.30 × ML
  + 0.25 × analyst
  - 25 if anomaly flagged
```

The result is rounded and clamped to `[-100, +100]`. Weights can be changed with
`python main.py brief-weights` (defaults defined in `DEFAULT_BRIEF_WEIGHTS`):

| Component | Default weight | Source / method | Normalization |
|---|---:|---|---|
| Sentiment | 25% | FinBERT (`ProsusAI/finbert`) on recent news headlines from the data providers | Mean positive-minus-negative compound score × 100 |
| Technical | 20% | RSI(14), EMA20/EMA50 cross, MACD crossover from 6 months of prices (`src/indicators.py`) | Additive points: RSI oversold +30 / overbought −30 (neutral gives a small tilt), EMA uptrend +25 / downtrend −25, MACD bullish +25 / bearish −25; clamped to `[-100, 100]` |
| ML | 30% | Per-ticker LightGBM 5-day direction classifier trained on lagged features from ~2 years of OHLCV (`src/ml_model.py`, `src/features.py`) | `(P(up) − 0.5) × 200` → `[-100, 100]` |
| Analyst | 25% | Analyst rating counts (`strong_buy`, `buy`, `hold`, `sell`, `strong_sell`) from yfinance consensus | `(2×strong_buy + buy − sell − 2×strong_sell) / total × 50` → `[-100, 100]` |
| Anomaly | penalty | Isolation Forest on volume z-score, 20-day volatility and 1-day return (`src/anomaly.py`) | Flag subtracts 25 points |

Missing data is neutral, not invented: no news, too little price history, no
ML training data, or no analyst coverage gives that component a `0` with an
explanation. If the ML model is missing or stale, a fresh model is trained on
the ticker's price history when enough labeled data exists.

## 2. Selecting the day's plans (`planning.plans_for_brief`)

The brief does not create plans for every scored ticker. It selects up to
`limit=5` names in this order:

1. **Held names** that are overexposed or have `composite <= -25` (trim
   candidates).
2. **High-conviction names** with `composite >= +25` (or all scored names when
   nothing is held).
3. Fill the remaining slots by overall score rank.

Each selected ticker is then passed through the deterministic planner with its
brief `composite` as `conviction` and its brief `recommendation` label.

The brief also emits a rule-based recommendation text and an overexposed flag:
composite ≥ +25 is “Add / accumulate” (or “Hold” if already ≥20% of the
portfolio); composite ≤ −25 is “Reduce / consider trimming” for a holding or
“Avoid” otherwise; everything else is “Hold / watch”.

## 3. Turning a score into an action (`planning.build_trade_plan`)

Actions combine conviction, whether the ticker is held, and current position
weight versus the 10% max position limit:

| Situation | Action |
|---|---|
| Held and bearish (`conviction <= -25` or bearish recommendation) **or** overweight | `Trim` |
| Held and bullish (`conviction >= +25` or bullish recommendation) | `Add` |
| Held and neutral | `Hold` |
| Not held and bearish | `Avoid` |
| Not held and slightly negative (`conviction < 0`) | `Watch` |
| Not held and neutral/positive | `Buy` |

An optional earnings blackout can block new `Buy`/`Add` plans within a set
number of days of earnings (default disabled; `--ignore-earnings` overrides).
Earnings within 7 days always adds a warning.

## 4. Entry, stop, target and sizing (`src/planning.py`)

All price levels are derived from the ticker's price history, not from an AI
estimate:

- **Entry zone:** nearest support below the current price among EMA20, EMA50,
  or the 20-day low; fallback is 2% below the current price to current price.
  The upper end of the zone is the entry reference.
- **Stop:** the tighter (closer to entry) of 2× ATR(14) below entry or the
  20-day swing low × 0.995; fallback is 8% below entry.
- **Targets:** `T1 = entry + 2R` and `T2 = entry + 3R`, where
  `R = entry − stop`. If 20-day resistance falls between T1 and T2, T1 is
  moved to resistance; if the analyst price target is above T1, T2 is widened
  to at least the analyst target.
- **Acceptance gate:** the plan is accepted only if reward/risk (`R:R`) is at
  least `min_rr` (default 2.0). Rejected plans are still shown with a warning,
  but the paper tracker will not execute a buy for them.
- **Position sizing:** for an accepted `Buy`/`Add`, the number of shares is the
  minimum of:
  - **risk budget:** 1% of portfolio net worth ÷ risk per share,
  - **max position:** room up to 10% of net worth,
  - **cash:** cash above a 5% minimum cash reserve,
  - **sector limit:** room up to 25% of net worth when the sector is known.
- **Trim size:** the excess above the 10% max position, or at least 25% of the
  held shares when the signal is bearish, capped at the number of shares held.
- **Tax note:** when enabled, shows the highest-cost (HIFO) open lot and an
  estimated gain/loss.

## 5. What each paper account tracks: `PAPER` vs `TRADE_PLAN` vs `PREDICTIONS`

All three accounts use the same paper ledger, execution rules, costs and daily
snapshots. The difference is where their trade plans come from.

### `PAPER` — default `--source technical`

`PAPER` runs the deterministic planner itself on every paper run:

- **Universe:** its own paper holdings + local watchlist (plus the
  Supabase-mirrored remote watchlist in CI with `--remote-watchlist`), or
  explicit `--tickers`.
- **Portfolio context:** `planning.build_context(account="PAPER")`, so net
  worth, cash, holdings and sector exposure are the `PAPER` account's own.
- **Plans:** calls `planning.plan_tickers(...)` fresh each run. It does not
  read the nightly brief's composite scores or persisted `trade_plans`.
- **Actions:** generic planner output without conviction input. Unheld names
  default to `Buy`, held names `Hold`, and overweight names `Trim`; earnings
  blackout, sizing, risk, sector and cash limits still apply.
- **What it tests:** “What if I ran the generic deterministic planner on my
  watchlist/holdings in a paper account?”

Note: `PAPER` is labelled “Paper (technical)” in the dashboard, but it is not
purely technical-indicator driven. It still uses ATR stops, analyst targets,
earnings dates, etc. The key distinction is that it does not consume the
nightly brief's composite scores or published trade plans.

### `TRADE_PLAN` — `--source trade-plan`

The nightly brief persists the day's plans to Supabase `trade_plans`
(`python main.py brief --persist`), including ticker, action, price, currency,
`suggested_shares`, `accepted`, conviction, and levels. The dedicated paper
account mirrors those persisted decisions:

```bash
python main.py paper init --account TRADE_PLAN
python main.py paper run --account TRADE_PLAN --source trade-plan
python main.py paper status --account TRADE_PLAN
python main.py paper compare --account TRADE_PLAN
```

- **Universe:** whatever the nightly brief selected (normally up to 5 most
  actionable names); `--tickers` is ignored for this source.
- **Selection logic:** brief multi-factor scores (sentiment, technical, ML,
  analyst) plus overexposed/negative-conviction holdings first, then the
  highest-conviction names.
- **Actions:** `Buy` / `Add` / `Trim` / `Avoid` / `Hold` / `Watch` based on the
  brief's conviction and recommendation.
- **Portfolio context:** the daily plans are generated against the **real
  portfolio** snapshot (net worth, holdings, cash, sector exposure), so
  `suggested_shares` is what the real planner recommended. The `TRADE_PLAN`
  paper account does **not** re-size the plans for its own portfolio. It
  follows the planned share quantities using its own virtual cash: it buys the
  planned shares when affordable, trims only what it holds, and skips a buy if
  paper cash is insufficient.
- **What it tests:** “What if I actually followed the daily Trade Plans shown
  in the dashboard/newsletter?”
- If the day's brief has no persisted plans, `TRADE_PLAN` records no trades and
  warns.

### `PREDICTIONS` — `--source predictions`

The quant-alg prediction-snapshot workflow imports prediction rows via
`sync-predictions` and then tracks them in a dedicated `PREDICTIONS` paper
account:

```bash
python main.py paper init --account PREDICTIONS
python main.py paper run --account PREDICTIONS --source predictions --date 2026-01-02
python main.py paper status --account PREDICTIONS
python main.py paper compare --account PREDICTIONS
python main.py paper compare-all
```

- **Universe:** tickers with a directional consensus on that run date's
  `predictions` rows (from Supabase, local SQLite fallback).
- **Selection logic:** `stale` tier rows are excluded. Every remaining row from
  any predictor/horizon gets one vote: `direction=+1` bullish, `-1` bearish,
  `0` no-call (counted as flat, excluded from the denominator). Ties produce
  no plan. Per-ticker conviction is
  `(bullish - bearish) / (bullish + bearish) * 100`; strongest absolute
  conviction first, then ticker, capped by `--limit` (default 10).
- **Actions and sizing:** each consensus is passed through the same
  deterministic planner with that conviction and a bullish/bearish
  recommendation, using the `PREDICTIONS` account's own portfolio context.
  Bullish unheld buys, bullish held adds (or trims if overweight), bearish
  held trims, bearish unheld is reported `ignored`. Entry/stop/target,
  R:R acceptance, earnings blackout, risk/sector/cash limits and costs are
  identical to the other accounts.
- **What it tests:** “What if I actually traded the prediction model's
  directional calls?” It is the forward-test for the quant-alg prediction
  workflow, separate from the generic planner and the daily trade plans.
- If there are no prediction rows or no directional consensus, it warns and
  records an unchanged snapshot.

### Shared execution and identifiers

| | `PAPER` | `TRADE_PLAN` | `PREDICTIONS` |
|---|---|---|---|
| External ID prefix | `paper:<date>:<ticker>:<action>` | `paper-plan:<date>:<ticker>:<action>` | `paper-pred:<date>:<ticker>:<action>` |
| Transaction note prefix | `Paper shadow` | `Trade-plan paper` | `Prediction paper` |
| Plan date in run output | `null` | `plan_date` = trade date | `prediction_date` = trade date |
| Rerun guard | per action external ID | per action external ID | one transaction per ticker/date (plan changes still report `duplicate`) |
| Ledger isolation | Paper-only snapshots, never real portfolio | Paper-only snapshots, never real portfolio | Paper-only snapshots, never real portfolio |

Fills use the paper cost model (10 bps commission, 5 bps slippage, 10 bps FX
spread on cross-currency trades by default), and the deterministic external IDs
make reruns idempotent. The dashboard comparison therefore answers three
separate questions: is the generic planner on the watchlist beating
real/benchmark (`PAPER`), is following the daily brief's trade plans beating
real/benchmark (`TRADE_PLAN`), and is trading the prediction workflow's calls
beating real/benchmark (`PREDICTIONS`)? See the main README's paper-trading
section for the full execution and comparison details.

## 6. Validation and caveats

- The same score and plan rules are used by the brief, newsletter, watchlist
  zones, backtests (`--strategy trade-plans`), and paper trader. The composite
  score's forward performance is tracked by `track-record`; the paper account
  provides a forward test after costs.
- These are heuristic, transparent rules, not a guarantee of profit. Paper
  results are a forward test and not financial advice. No generative AI model
  makes the trading decision.

Key code paths: `src/brief.py` (`compute_composite`,
`plans_for_brief` consumers), `src/planning.py` (`build_trade_plan`,
`plans_for_brief`), `src/paper.py` (`run_paper`, `execute_plans`), and
`src/config.py` (`DEFAULT_BRIEF_WEIGHTS`, `DEFAULT_RISK_SETTINGS`).
