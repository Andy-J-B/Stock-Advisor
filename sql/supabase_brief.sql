-- Supabase / Postgres schema for the Nightly Brief history
-- Run this in the Supabase SQL editor (or psql) once to set up the tables
-- the `main.py brief --persist` command writes to.

create table if not exists brief_runs (
    id            bigserial primary key,
    run_date      date not null unique,
    generated_at  timestamptz not null default now(),
    weights_used  jsonb not null,
    tickers       jsonb
);

-- Schema evolution: make sure existing brief_runs tables get the tickers
-- column (the nightly CI brief reads the last run's universe from here).
alter table brief_runs add column if not exists tickers jsonb;

create table if not exists ticker_scores (
    id             bigserial primary key,
    run_id         bigint not null references brief_runs(id) on delete cascade,
    ticker         text not null,
    composite      numeric not null,
    sentiment      numeric,
    technical      numeric,
    ml_pred        numeric,
    analyst        numeric,
    anomaly_flag   boolean not null default false,
    reasoning      text,
    unique (run_id, ticker)
);

-- Richer per-ticker enrichment captured with each run (best-effort columns).
alter table ticker_scores add column if not exists price numeric;
alter table ticker_scores add column if not exists day_change_pct numeric;
alter table ticker_scores add column if not exists top_headline text;
alter table ticker_scores add column if not exists analyst_breakdown text;
alter table ticker_scores add column if not exists signal_agreement text;
alter table ticker_scores add column if not exists anomaly_detail text;
alter table ticker_scores add column if not exists portfolio_weight numeric;
alter table ticker_scores add column if not exists recommendation text;

-- Create index so the dashboard's per-ticker history lookup is fast.
create index if not exists idx_ticker_scores_ticker_run on ticker_scores (ticker, run_id);

-- Live watchlist: mirrored from the local SQLite watchlist so the nightly
-- CI brief can see current trackers even on a fresh runner.
create table if not exists watchlist (
    ticker    text primary key,
    added_at  timestamptz not null default now()
);

-- Non-stock market context stored per run: major index moves + top news,
-- so the dashboard and webhook can recap the day beyond the tickers.
-- news is a JSON array of normalized items:
-- {title, publisher, link, summary, published_at, image, category, tickers}
create table if not exists market_overview (
    run_date     date primary key,
    indices      jsonb not null,
    news         jsonb not null,
    generated_at timestamptz not null default now()
);

-- Portfolio data: normalized, persistent copy of the local portfolio so the
-- nightly CI brief + newsletter can render portfolio status without a local
-- database.  Three tables:
--   * portfolio_holdings        — current positions (portfolio of record)
--   * portfolio_snapshots       — one immutable aggregate row per brief run
--   * portfolio_snapshot_items  — per-holding breakdown of each snapshot
--
-- This replaces the original single JSONB-blob `portfolio_snapshots` design
-- (dropped below) with a queryable relational schema.

-- One-time migration: drop only the *legacy* JSONB portfolio_snapshots table
-- (it had a `data` jsonb column). Once the normalized schema is in place no
-- snapshot history is ever wiped by re-running this file.
do $$
begin
  if exists (
    select 1 from information_schema.columns
    where table_schema = 'public'
      and table_name = 'portfolio_snapshots'
      and column_name = 'data'
  ) then
    drop table portfolio_snapshots cascade;
  end if;
end $$;

-- Make this file re-runnable: clear every existing policy in public so the
-- create policy statements below can be re-applied fresh.
do $$
declare r record;
begin
  for r in
    select policyname as name, tablename as tbl
    from pg_policies
    where schemaname = 'public'
  loop
    execute format('drop policy if exists %I on %I', r.name, r.tbl);
  end loop;
end $$;

create table if not exists portfolio_holdings (
    id         bigserial primary key,
    account    text not null,
    ticker     text not null,
    shares     numeric not null default 0,
    avg_price  numeric not null default 0,
    currency   text,
    cost_basis_cad numeric,
    updated_at timestamptz not null default now(),
    unique (account, ticker)
);
create index if not exists idx_portfolio_holdings_ticker on portfolio_holdings (ticker);
-- Schema evolution for existing mirrors: cost currency and CAD cost basis.
alter table portfolio_holdings add column if not exists currency text;
alter table portfolio_holdings add column if not exists cost_basis_cad numeric;

-- Account cash/initial balances (in the account's native currency, mirroring
-- the local Account table) — lets a CI brief rebuild the exact net worth even
-- for accounts with no positions.
create table if not exists portfolio_accounts (
    id            bigserial primary key,
    account       text not null unique,
    cash          numeric not null default 0,
    initial_cash  numeric not null default 0,
    updated_at    timestamptz not null default now()
);

-- Append-only ledger mirror (deterministic ledger_id = account:kind:local_id).
create table if not exists ledger_transactions (
    ledger_id         text primary key,
    account           text not null,
    external_id       text,
    trade_date        date not null,
    type              text not null,
    ticker            text,
    quantity          numeric default 0,
    price             numeric default 0,
    fee               numeric default 0,
    gross             numeric default 0,
    currency          text,
    fx_rate           numeric default 1,
    cash_delta        numeric default 0,
    transfer_group_id text,
    note              text,
    created_at        timestamptz,
    updated_at        timestamptz not null default now()
);
create index if not exists idx_ledger_txn_account_date on ledger_transactions (account, trade_date);
create index if not exists idx_ledger_txn_ticker_date on ledger_transactions (ticker, trade_date);

create table if not exists ledger_lots (
    ledger_id                 text primary key,
    account                   text not null,
    ticker                    text not null,
    acquired_date             date not null,
    original_quantity         numeric not null default 0,
    remaining_quantity        numeric not null default 0,
    cost_per_share            numeric not null default 0,
    cost_currency             text,
    original_cost_basis       numeric not null default 0,
    remaining_cost_basis      numeric not null default 0,
    remaining_cost_basis_cad  numeric not null default 0,
    fx_rate                   numeric default 1,
    source                    text,
    is_estimated              boolean not null default false,
    closed_at                 date,
    updated_at                timestamptz not null default now()
);
create index if not exists idx_ledger_lots_account_ticker on ledger_lots (account, ticker);
create index if not exists idx_ledger_lots_open on ledger_lots (account, ticker) where remaining_quantity > 0;

create table if not exists ledger_disposals (
    ledger_id               text primary key,
    account                 text not null,
    ticker                  text not null,
    lot_ledger_id           text not null,
    sell_ledger_id          text not null,
    quantity                numeric not null default 0,
    proceeds                numeric not null default 0,
    cost_basis              numeric not null default 0,
    realized_pnl            numeric not null default 0,
    proceeds_instrument     numeric not null default 0,
    cost_basis_instrument   numeric not null default 0,
    realized_pnl_instrument numeric not null default 0,
    currency                text,
    fx_rate                 numeric default 1,
    realized_at             date not null,
    updated_at              timestamptz not null default now()
);
create index if not exists idx_ledger_disposals_ticker_date on ledger_disposals (ticker, realized_at);

create table if not exists ledger_dividends (
    ledger_id        text primary key,
    account          text not null,
    ticker           text not null,
    pay_date         date not null,
    ex_date          date,
    shares           numeric not null default 0,
    amount_per_share numeric not null default 0,
    gross            numeric not null default 0,
    withholding      numeric not null default 0,
    net              numeric not null default 0,
    currency         text,
    fx_rate          numeric default 1,
    updated_at       timestamptz not null default now()
);
create index if not exists idx_ledger_dividends_account_date on ledger_dividends (account, pay_date);

create table if not exists portfolio_snapshots (
    id             bigserial primary key,
    run_id         bigint not null references brief_runs(id) on delete cascade unique,
    run_date       date not null unique,
    net_worth_cad  numeric not null,
    invested_cad   numeric not null,
    cash_cad       numeric not null default 0,
    cost_cad       numeric not null default 0,
    day_change_cad numeric not null default 0,
    day_pct        numeric not null default 0,
    return_pct     numeric not null default 0,
    return_cad     numeric not null default 0,
    all_time_pct   numeric not null default 0,
    all_time_cad   numeric not null default 0,
    fx_usd_cad     numeric not null default 1,
    generated_at   timestamptz not null default now()
);

create table if not exists portfolio_snapshot_items (
    id             bigserial primary key,
    snapshot_id    bigint not null references portfolio_snapshots(id) on delete cascade,
    ticker         text not null,
    account        text not null,
    shares         numeric not null,
    avg_price      numeric not null default 0,
    price          numeric,
    day_change_pct numeric,
    day_change_cad numeric not null default 0,
    value_cad      numeric not null default 0,
    return_pct     numeric not null default 0,
    return_cad     numeric not null default 0,
    unique (snapshot_id, account, ticker)
);
create index if not exists idx_snapshot_items_ticker on portfolio_snapshot_items (ticker);

-- Heal migrations: if a previous destructive run dropped the parent table via
-- CASCADE, the items/unique FK constraints can be missing. Re-create them so
-- PostgREST upserts and cascades keep working.
do $$
begin
  if not exists (
    select 1 from pg_constraint c
    join pg_class t on t.oid = c.conrelid
    where t.relname = 'portfolio_snapshot_items' and c.contype = 'f'
  ) then
    alter table portfolio_snapshot_items
      add constraint portfolio_snapshot_items_snapshot_id_fkey
      foreign key (snapshot_id) references portfolio_snapshots(id) on delete cascade;
  end if;
end $$;

-- Row-level security: the anon key (used by both the nightly `brief --persist`
-- in CI and the read-only Streamlit dashboard) needs select + write access.
alter table brief_runs         enable row level security;
alter table ticker_scores      enable row level security;
alter table watchlist          enable row level security;
alter table market_overview    enable row level security;
alter table portfolio_snapshots      enable row level security;
alter table portfolio_snapshot_items enable row level security;
alter table portfolio_holdings        enable row level security;
alter table portfolio_accounts        enable row level security;
alter table ledger_transactions       enable row level security;
alter table ledger_lots               enable row level security;
alter table ledger_disposals          enable row level security;
alter table ledger_dividends          enable row level security;

create policy "allow read" on brief_runs            for select using (true);
create policy "allow read" on ticker_scores         for select using (true);
create policy "allow read" on watchlist             for select using (true);
create policy "allow read" on market_overview       for select using (true);
create policy "allow read" on portfolio_snapshots        for select using (true);
create policy "allow read" on portfolio_snapshot_items   for select using (true);
create policy "allow read" on portfolio_holdings          for select using (true);
create policy "allow read" on portfolio_accounts          for select using (true);
create policy "allow read" on ledger_transactions         for select using (true);
create policy "allow read" on ledger_lots                 for select using (true);
create policy "allow read" on ledger_disposals            for select using (true);
create policy "allow read" on ledger_dividends            for select using (true);

create policy "allow write" on brief_runs
    for insert with check (true);
create policy "allow update" on brief_runs
    for update using (true) with check (true);

create policy "allow write" on ticker_scores
    for insert with check (true);
create policy "allow update" on ticker_scores
    for update using (true) with check (true);

create policy "allow write" on watchlist
    for insert with check (true);
create policy "allow update" on watchlist
    for update using (true) with check (true);
create policy "allow delete" on watchlist
    for delete using (true);

create policy "allow write" on market_overview
    for insert with check (true);
create policy "allow update" on market_overview
    for update using (true) with check (true);

create policy "allow write" on portfolio_snapshots
    for insert with check (true);
create policy "allow update" on portfolio_snapshots
    for update using (true) with check (true);

create policy "allow write" on portfolio_snapshot_items
    for insert with check (true);
create policy "allow update" on portfolio_snapshot_items
    for update using (true) with check (true);
create policy "allow delete" on portfolio_snapshot_items
    for delete using (true);

create policy "allow write" on portfolio_holdings
    for insert with check (true);
create policy "allow update" on portfolio_holdings
    for update using (true) with check (true);
create policy "allow delete" on portfolio_holdings
    for delete using (true);

create policy "allow write" on portfolio_accounts
    for insert with check (true);
create policy "allow update" on portfolio_accounts
    for update using (true) with check (true);
create policy "allow delete" on portfolio_accounts
    for delete using (true);

create policy "allow write" on ledger_transactions
    for insert with check (true);
create policy "allow update" on ledger_transactions
    for update using (true) with check (true);

create policy "allow write" on ledger_lots
    for insert with check (true);
create policy "allow update" on ledger_lots
    for update using (true) with check (true);

create policy "allow write" on ledger_disposals
    for insert with check (true);
create policy "allow update" on ledger_disposals
    for update using (true) with check (true);

create policy "allow write" on ledger_dividends
    for insert with check (true);
create policy "allow update" on ledger_dividends
    for update using (true) with check (true);
-- Enhanced schema additions
create table if not exists price_bars_daily (
    ticker      text not null,
    date        date not null,
    open        numeric,
    high        numeric,
    low         numeric,
    close       numeric,
    adj_close   numeric,
    volume      bigint,
    source      text default 'yfinance',
    primary key (ticker, date)
);
create index if not exists idx_price_bars_daily_ticker_date on price_bars_daily (ticker, date);
create index if not exists idx_price_bars_daily_date on price_bars_daily (date);

create table if not exists position_performance_daily (
    id               bigserial primary key,
    account          text,
    ticker           text not null,
    date             date not null,
    shares           numeric default 0,
    price_close      numeric default 0,
    value_local      numeric default 0,
    value_cad        numeric default 0,
    cost_basis_cad   numeric default 0,
    unrealized_pnl_cad numeric default 0,
    realized_pnl_cad numeric default 0,
    day_pnl_cad      numeric default 0,
    weight           numeric default 0,
    unique (account, ticker, date)
);
create index if not exists idx_perf_daily_ticker_date on position_performance_daily (ticker, date);
create index if not exists idx_perf_daily_date on position_performance_daily (date);

create table if not exists recommendations (
    id           uuid primary key default gen_random_uuid(),
    run_id       bigint references brief_runs(id) on delete cascade,
    ticker       text not null,
    action       text,
    score        numeric,
    rationale    jsonb,
    constraints  jsonb,
    executed     boolean default false,
    outcome_1d   jsonb,
    outcome_7d   jsonb,
    outcome_30d  jsonb,
    created_at   timestamptz not null default now()
);
create index if not exists idx_recommendations_run_id on recommendations (run_id);
create index if not exists idx_recommendations_ticker on recommendations (ticker);
-- One recommendation per run/ticker so `brief --persist` can upsert and the
-- track record can attach outcome_1d/7d/30d to a stable row.
create unique index if not exists idx_recommendations_run_ticker
    on recommendations (run_id, ticker);

-- RLS for new tables
alter table price_bars_daily              enable row level security;
alter table position_performance_daily    enable row level security;
alter table recommendations               enable row level security;

create policy "allow read" on price_bars_daily for select using (true);
create policy "allow read" on position_performance_daily for select using (true);
create policy "allow read" on recommendations for select using (true);

create policy "allow write" on price_bars_daily
    for insert with check (true);
create policy "allow update" on price_bars_daily
    for update using (true) with check (true);

create policy "allow write" on position_performance_daily
    for insert with check (true);
create policy "allow update" on position_performance_daily
    for update using (true) with check (true);

create policy "allow write" on recommendations
    for insert with check (true);
create policy "allow update" on recommendations
    for update using (true) with check (true);

-- ---------------------------------------------------------------------------
-- Top-buys screen history (written by `main.py top-buys --persist`)
-- ---------------------------------------------------------------------------

create table if not exists top_buys_runs (
    id            bigserial primary key,
    run_date      date not null unique,
    generated_at  timestamptz not null default now(),
    universe      text,
    pick_limit    integer,
    min_analysts  integer default 3,
    weights_used  jsonb,
    picks_count   integer default 0,
    narrative     text
);

create table if not exists top_buys_picks (
    id               bigserial primary key,
    run_id           bigint not null references top_buys_runs(id) on delete cascade,
    rank             integer not null,
    symbol           text not null,
    company          text,
    sector           text,
    price            numeric,
    target           numeric,
    target_low       numeric,
    target_high      numeric,
    upside           numeric,
    score            numeric,
    verdict          text,
    tags             jsonb not null default '[]'::jsonb,
    score_reasons    jsonb not null default '[]'::jsonb,
    risk_flags       jsonb not null default '[]'::jsonb,
    analyst_score    numeric,
    quality_score    numeric,
    valuation_score  numeric,
    growth_score     numeric,
    momentum_score   numeric,
    underrated_score numeric,
    strong_buy       integer,
    buy              integer,
    hold             integer,
    sell             integer,
    strong_sell      integer,
    total_analysts   integer,
    data_coverage    numeric,
    risk_penalty     numeric,
    revisions        jsonb,
    unique (run_id, symbol)
);
create index if not exists idx_top_buys_picks_run on top_buys_picks (run_id, rank);
create index if not exists idx_top_buys_picks_symbol on top_buys_picks (symbol);

alter table top_buys_runs  enable row level security;
alter table top_buys_picks enable row level security;

create policy "allow read" on top_buys_runs  for select using (true);
create policy "allow read" on top_buys_picks for select using (true);

create policy "allow write" on top_buys_runs
    for insert with check (true);
create policy "allow update" on top_buys_runs
    for update using (true) with check (true);
create policy "allow delete" on top_buys_runs
    for delete using (true);

create policy "allow write" on top_buys_picks
    for insert with check (true);
create policy "allow update" on top_buys_picks
    for update using (true) with check (true);
create policy "allow delete" on top_buys_picks
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Market-leaders / stock-status history (written by `main.py stock-status --persist`)
-- ---------------------------------------------------------------------------

create table if not exists stock_status_runs (
    id            bigserial primary key,
    run_date      date not null unique,
    generated_at  timestamptz not null default now(),
    universe      text,
    sort          text,
    us_count      integer default 0,
    ca_count      integer default 0,
    total_count   integer default 0,
    groups        jsonb not null default '[]'::jsonb
);

create table if not exists stock_status_rows (
    id             bigserial primary key,
    run_id         bigint not null references stock_status_runs(id) on delete cascade,
    group_name     text not null,
    rank           integer not null,
    symbol         text not null,
    company        text,
    currency       text,
    price          numeric,
    day_pct        numeric,
    market_cap     numeric,
    pe             numeric,
    fwd_pe         numeric,
    div_yield      numeric,
    high_52w       numeric,
    low_52w        numeric,
    ath            numeric,
    ath_date       text,
    from_ath_pct   numeric,
    target         numeric,
    upside_pct     numeric,
    strong_buy     integer,
    buy            integer,
    hold           integer,
    sell           integer,
    strong_sell    integer,
    total_analysts integer,
    consensus      text,
    unique (run_id, group_name, symbol)
);
create index if not exists idx_stock_status_rows_run on stock_status_rows (run_id, group_name, rank);
create index if not exists idx_stock_status_rows_symbol on stock_status_rows (symbol);

alter table stock_status_runs enable row level security;
alter table stock_status_rows enable row level security;

create policy "allow read" on stock_status_runs for select using (true);
create policy "allow read" on stock_status_rows for select using (true);

create policy "allow write" on stock_status_runs
    for insert with check (true);
create policy "allow update" on stock_status_runs
    for update using (true) with check (true);
create policy "allow delete" on stock_status_runs
    for delete using (true);

create policy "allow write" on stock_status_rows
    for insert with check (true);
create policy "allow update" on stock_status_rows
    for update using (true) with check (true);
create policy "allow delete" on stock_status_rows
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Track record / outcome evaluation (written by `main.py brief --evaluate`
-- and `main.py track-record`)
-- ---------------------------------------------------------------------------

create table if not exists signal_outcomes (
    id                          bigserial primary key,
    run_date                    date not null,
    ticker                      text not null,
    action                      text,
    composite                   numeric,
    horizon_days                int not null,
    entry_date                  date,
    exit_date                   date,
    entry_price                 numeric,
    exit_price                  numeric,
    return_pct                  numeric,
    benchmark_return_pct        numeric,
    excess_return_pct           numeric,
    max_adverse_excursion_pct   numeric,
    hit                         boolean,
    benchmark                   text default 'SPY',
    sentiment                   numeric,
    technical                   numeric,
    ml_pred                     numeric,
    analyst                     numeric,
    status                      text not null default 'complete',
    bars_elapsed                int not null default 0,
    predictor                   text not null default 'composite',
    score                       numeric,
    probability_up              numeric,
    tier                        text not null default 'composite',
    model_id                    text,
    direction                   int,
    created_at                  timestamptz default now(),
    unique (run_date, ticker, horizon_days, predictor, benchmark)
);
-- Pending-state columns for existing deployments that ran the older schema.
alter table signal_outcomes add column if not exists status text not null default 'complete';
alter table signal_outcomes add column if not exists bars_elapsed int not null default 0;
-- m005: multi-predictor dimension. Existing rows become 'composite'.
alter table signal_outcomes add column if not exists predictor text not null default 'composite';
alter table signal_outcomes add column if not exists score numeric;
alter table signal_outcomes add column if not exists probability_up numeric;
alter table signal_outcomes add column if not exists tier text not null default 'composite';
alter table signal_outcomes add column if not exists model_id text;
alter table signal_outcomes add column if not exists direction int;
alter table signal_outcomes
    drop constraint if exists signal_outcomes_run_date_ticker_horizon_days_benchmark_key;
create unique index if not exists idx_signal_outcomes_predictor_unique
    on signal_outcomes (run_date, ticker, horizon_days, predictor, benchmark);
create index if not exists idx_signal_outcomes_ticker_date
    on signal_outcomes (ticker, run_date);
create index if not exists idx_signal_outcomes_status
    on signal_outcomes (status);
create index if not exists idx_signal_outcomes_run_date
    on signal_outcomes (run_date);
create index if not exists idx_signal_outcomes_horizon
    on signal_outcomes (horizon_days);

alter table signal_outcomes enable row level security;

create policy "allow read" on signal_outcomes for select using (true);
create policy "allow write" on signal_outcomes
    for insert with check (true);
create policy "allow update" on signal_outcomes
    for update using (true) with check (true);
create policy "allow delete" on signal_outcomes
    for delete using (true);

-- m005: imported predictions (source of truth for what was predicted, before
-- the forward outcome exists). Keyed by source + horizon, not benchmark.
create table if not exists predictions (
    id                  bigserial primary key,
    run_date            date not null,
    ticker              text not null,
    horizon_days        int not null,
    predictor           text not null,
    direction           int not null default 0,
    probability_up      numeric,
    confidence          numeric,
    score               numeric,
    validated_edge      boolean not null default false,
    tier                text not null default 'research',
    model_id            text,
    feature_fingerprint text,
    snapshot_id         text,
    created_at          timestamptz default now(),
    unique (run_date, ticker, horizon_days, predictor)
);
create index if not exists idx_predictions_ticker_date
    on predictions (ticker, run_date);
create index if not exists idx_predictions_predictor
    on predictions (predictor);

alter table predictions enable row level security;

create policy "allow read" on predictions for select using (true);
create policy "allow write" on predictions
    for insert with check (true);
create policy "allow update" on predictions
    for update using (true) with check (true);
create policy "allow delete" on predictions
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Trade plans by day (P0.2; written by `main.py brief --persist`)
-- ---------------------------------------------------------------------------

create table if not exists trade_plans (
    id                   bigserial primary key,
    run_id               bigint not null references brief_runs(id) on delete cascade,
    run_date             date not null,
    rank                 integer not null default 1,
    ticker               text not null,
    action               text,
    price                numeric,
    currency             text,
    entry_low            numeric,
    entry_high           numeric,
    stop                 numeric,
    stop_basis           text,
    target_1             numeric,
    target_2             numeric,
    target_basis         text,
    risk_per_share       numeric,
    rr                   numeric,
    suggested_shares     integer default 0,
    suggested_value_cad  numeric default 0,
    risk_cad             numeric default 0,
    risk_budget_cad      numeric default 0,
    current_shares       numeric default 0,
    current_value_cad    numeric default 0,
    current_weight_pct   numeric default 0,
    sector               text,
    sector_exposure_pct  numeric default 0,
    conviction           numeric,
    earnings_date        date,
    earnings_in_days     integer,
    reason               text,
    invalidation         text,
    tax_note             text,
    warnings             jsonb not null default '[]'::jsonb,
    notes                jsonb not null default '[]'::jsonb,
    accepted             boolean not null default true,
    data_warning         text,
    generated_at         timestamptz not null default now(),
    unique (run_id, ticker)
);
create index if not exists idx_trade_plans_run_date on trade_plans (run_date);
create index if not exists idx_trade_plans_run_rank on trade_plans (run_id, rank);

alter table trade_plans enable row level security;

create policy "allow read" on trade_plans for select using (true);
create policy "allow write" on trade_plans
    for insert with check (true);
create policy "allow update" on trade_plans
    for update using (true) with check (true);
create policy "allow delete" on trade_plans
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Alerts (P0.3; written by `alerts` CLI and the intraday monitor workflow)
-- ---------------------------------------------------------------------------

create table if not exists alert_rules (
    id                bigserial primary key,
    ticker            text,
    kind              text not null,
    threshold         numeric,
    severity          text not null default 'warning',
    cooldown_minutes  integer not null default 60,
    enabled           boolean not null default true,
    note              text,
    params            jsonb not null default '{}'::jsonb,
    created_at        timestamptz not null default now(),
    last_fired_at     timestamptz
);
create index if not exists idx_alert_rules_enabled on alert_rules (enabled);
create index if not exists idx_alert_rules_ticker on alert_rules (ticker);

create table if not exists alert_events (
    id          bigserial primary key,
    rule_id     bigint references alert_rules(id) on delete set null,
    ticker      text,
    kind        text not null,
    fired_at    timestamptz not null default now(),
    severity    text not null default 'warning',
    price       numeric,
    message     text not null,
    delivered   boolean not null default false,
    channels    jsonb not null default '[]'::jsonb,
    details     jsonb not null default '{}'::jsonb
);
create index if not exists idx_alert_events_rule_fired
    on alert_events (rule_id, fired_at desc);
create index if not exists idx_alert_events_fired_at
    on alert_events (fired_at desc);

create table if not exists alert_settings (
    key         text primary key,
    value       text,
    updated_at  timestamptz not null default now()
);

alter table alert_rules    enable row level security;
alter table alert_events   enable row level security;
alter table alert_settings enable row level security;

create policy "allow read" on alert_rules for select using (true);
create policy "allow write" on alert_rules
    for insert with check (true);
create policy "allow update" on alert_rules
    for update using (true) with check (true);
create policy "allow delete" on alert_rules
    for delete using (true);

create policy "allow read" on alert_events for select using (true);
create policy "allow write" on alert_events
    for insert with check (true);
create policy "allow update" on alert_events
    for update using (true) with check (true);
create policy "allow delete" on alert_events
    for delete using (true);

create policy "allow read" on alert_settings for select using (true);
create policy "allow write" on alert_settings
    for insert with check (true);
create policy "allow update" on alert_settings
    for update using (true) with check (true);
create policy "allow delete" on alert_settings
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Watchlist entry zones (P1.5; derived current state written by
-- `main.py watchlist zones --persist`). Keyed by ticker; re-generated daily.
-- ---------------------------------------------------------------------------

create table if not exists watchlist_zones (
    ticker               text primary key,
    updated_at           timestamptz not null default now(),
    price                numeric,
    currency             text,
    action               text,
    conviction           numeric,
    entry_low            numeric,
    entry_high           numeric,
    stop                 numeric,
    target_1             numeric,
    target_2             numeric,
    rr                   numeric,
    suggested_shares     integer default 0,
    suggested_value_cad  numeric default 0,
    zone_status          text,
    distance_pct         numeric,
    buy_trigger          text,
    accepted             boolean not null default false,
    earnings_date        date,
    earnings_in_days     integer,
    warnings             jsonb not null default '[]'::jsonb,
    data_warning         text
);

alter table watchlist_zones enable row level security;

create policy "allow read" on watchlist_zones for select using (true);
create policy "allow write" on watchlist_zones
    for insert with check (true);
create policy "allow update" on watchlist_zones
    for update using (true) with check (true);
create policy "allow delete" on watchlist_zones
    for delete using (true);

-- ---------------------------------------------------------------------------
-- Shared paper-trading state (written by `main.py paper ...` via src/paper_sync)
-- ---------------------------------------------------------------------------
-- Local machines and the scheduled GitHub Actions runner each have their own
-- SQLite ledger.  These tables hold the canonical shared paper state so both
-- converge on the same paper accounts, daily snapshots and compare captures.
-- Real-portfolio tables above remain untouched by paper sync.

create table if not exists paper_accounts (
    account              text primary key,
    currency             text not null default 'CAD',
    kind                 text not null default 'paper',
    cost_basis_method    text not null default 'fifo',
    initial_cash_cents   bigint not null default 0,
    opened_at            text,
    is_active            boolean not null default true,
    created_at           text,
    state                jsonb not null default '{}'::jsonb,
    updated_at           timestamptz not null default now()
);

create table if not exists paper_snapshots (
    account              text not null,
    snapshot_date        date not null,
    net_worth_cents      bigint not null default 0,
    invested_cents       bigint not null default 0,
    cash_cents           bigint not null default 0,
    cost_basis_cents     bigint not null default 0,
    day_change_cents     bigint not null default 0,
    fx_rate_e8           bigint not null default 100000000,
    holdings             jsonb not null default '[]'::jsonb,
    created_at           text,
    updated_at           timestamptz not null default now(),
    primary key (account, snapshot_date)
);
create index if not exists idx_paper_snapshots_date
    on paper_snapshots (snapshot_date);

create table if not exists paper_compare_snapshots (
    account              text not null,
    captured_on          date not null,
    report_end           date,
    benchmark            text,
    payload              jsonb not null default '{}'::jsonb,
    captured_at          text,
    updated_at           timestamptz not null default now(),
    primary key (account, captured_on)
);
create index if not exists idx_paper_compare_captured_on
    on paper_compare_snapshots (captured_on);

create table if not exists paper_settings (
    key                  text primary key,
    value                text,
    updated_at           timestamptz not null default now()
);

alter table paper_accounts          enable row level security;
alter table paper_snapshots         enable row level security;
alter table paper_compare_snapshots enable row level security;
alter table paper_settings          enable row level security;

create policy "allow read" on paper_accounts for select using (true);
create policy "allow write" on paper_accounts
    for insert with check (true);
create policy "allow update" on paper_accounts
    for update using (true) with check (true);
create policy "allow delete" on paper_accounts
    for delete using (true);

create policy "allow read" on paper_snapshots for select using (true);
create policy "allow write" on paper_snapshots
    for insert with check (true);
create policy "allow update" on paper_snapshots
    for update using (true) with check (true);
create policy "allow delete" on paper_snapshots
    for delete using (true);

create policy "allow read" on paper_compare_snapshots for select using (true);
create policy "allow write" on paper_compare_snapshots
    for insert with check (true);
create policy "allow update" on paper_compare_snapshots
    for update using (true) with check (true);
create policy "allow delete" on paper_compare_snapshots
    for delete using (true);

create policy "allow read" on paper_settings for select using (true);
create policy "allow write" on paper_settings
    for insert with check (true);
create policy "allow update" on paper_settings
    for update using (true) with check (true);
create policy "allow delete" on paper_settings
    for delete using (true);
