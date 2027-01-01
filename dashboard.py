"""
Enhanced Streamlit dashboard with Plotly visualizations.
Run: streamlit run dashboard_new.py
"""

from __future__ import annotations

import html as html_escape
import json
import os
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

from src import live_quotes
from src import news as news_utils
from src.chart_dates import date_category_axis, to_iso_dates
from src.github_dispatch import dispatch_repository_event, workflow_runs_url
from src.prediction_progress import (
    MIN_DIRECTIONAL_OBSERVATIONS,
    pending_queue,
    progress_breakdown,
    progress_summary,
)
from src.track_record import (
    calibration_bins,
    outcomes_from_records,
    probability_metrics,
    summarize as summarize_outcomes,
)


def _get_engine():
    url = os.getenv("DATABASE_URL", "")
    if not url:
        try:
            url = st.secrets["DATABASE_URL"]
        except Exception:
            st.error("Set DATABASE_URL")
            st.stop()
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    elif url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    return create_engine(url)


engine = _get_engine()
st.set_page_config(page_title="Stock Advisor - Enhanced Dashboard", layout="wide")


# ---------------------------------------------------------------------------
# Manual trigger — GitHub Actions repository_dispatch (nightly brief)
# ---------------------------------------------------------------------------


def _dashboard_secret(name: str, default: str = "") -> str:
    """Environment first (local), then Streamlit secrets (Streamlit Cloud)."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        secret = st.secrets.get(name, default)
    except Exception:
        secret = default
    if secret is None:
        return default
    return str(secret).strip() or default


def _render_market_news(news: list) -> None:
    """Show enriched market news (falls back gracefully for legacy rows)."""
    normalized = [
        news_utils.normalize_news_item(n) for n in news or [] if isinstance(n, dict)
    ]
    items = news_utils.dedupe_and_diversify(
        [n for n in normalized if n],
        limit=10,
    )
    if not items:
        return
    sources = {item["publisher"] for item in items if item.get("publisher")}
    label = f"\U0001f4f0 Market News \u2014 {len(items)} stories"
    if len(sources) > 1:
        label += f" from {len(sources)} sources"
    with st.expander(label, expanded=True):
        cols = st.columns(2)
        for idx, item in enumerate(items):
            cols[idx % 2].markdown(
                news_utils.news_item_html(item),
                unsafe_allow_html=True,
            )


def _dispatch_config() -> dict:
    return {
        "repo": _dashboard_secret("GITHUB_REPO"),
        "token": (
            _dashboard_secret("GITHUB_DISPATCH_TOKEN")
            or _dashboard_secret("GITHUB_TOKEN")
        ),
        "event": _dashboard_secret("GITHUB_DISPATCH_EVENT", "nightly-brief"),
    }


def _render_dispatch_sidebar() -> None:
    """Sidebar button that starts .github/workflows/nightly-brief.yml."""
    cfg = _dispatch_config()
    missing = [
        name
        for name, value in (
            ("GITHUB_REPO", cfg["repo"]),
            ("GITHUB_DISPATCH_TOKEN", cfg["token"]),
        )
        if not value
    ]

    with st.sidebar:
        st.subheader("Nightly brief")
        if missing:
            st.warning(
                "Set `" + "`, `".join(missing) + "` in `.streamlit/secrets.toml` "
                "(or the Streamlit Cloud app secrets) to enable the trigger."
            )
        else:
            st.caption(
                "Starts the GitHub Actions workflow (`repository_dispatch: "
                f"{cfg['event']}`). The workflow runs on the default branch."
            )

        confirm = st.checkbox(
            "Confirm: run the workflow and send the newsletter",
            value=False,
            disabled=bool(missing),
        )
        clicked = st.button(
            "🚀 Run nightly brief now",
            type="primary",
            use_container_width=True,
            disabled=bool(missing) or not confirm,
        )

        if clicked:
            with st.spinner("Dispatching workflow..."):
                ok, message = dispatch_repository_event(
                    cfg["repo"], cfg["token"], cfg["event"]
                )
            st.session_state["brief_dispatch_result"] = {
                "ok": ok,
                "message": message,
                "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

        result = st.session_state.get("brief_dispatch_result")
        if result:
            if result["ok"]:
                st.success(result["message"])
                try:
                    st.markdown(
                        f"[View workflow runs]({workflow_runs_url(cfg['repo'])})"
                    )
                except ValueError:
                    pass
            else:
                st.error(result["message"])
            st.caption(f"Last attempt: {result['at']}")
        st.caption(
            "GitHub dispatches are asynchronous; the run usually appears in "
            "Actions within a few seconds."
        )


_render_dispatch_sidebar()


# ---------------------------------------------------------------------------
# Live Overview pricing (latest synced holdings re-priced with live quotes)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_quotes(tickers: tuple[str, ...]):
    quotes = live_quotes.fetch_live_quotes(list(tickers))
    return quotes, datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_data(ttl=900, show_spinner=False)
def _cached_live_stats(tickers: tuple[str, ...]):
    return live_quotes.fetch_ticker_stats(list(tickers))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fx_usd_cad(fallback: float):
    return live_quotes.fetch_fx_usd_cad(fallback)


def _float(value, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        number = float(value)
        return default if pd.isna(number) else number
    except (TypeError, ValueError):
        return default


def _signed_cad(value) -> str:
    """Format CAD with a leading sign before the dollar sign: -$77.81 / +$5,922.54."""
    amount = _float(value)
    if amount > 0:
        return f"+${amount:,.2f}"
    if amount < 0:
        return f"-${abs(amount):,.2f}"
    return "$0.00"


def _load_live_basis() -> dict:
    """Latest holdings/cash for live pricing.

    Prefers the synced ``portfolio_holdings`` / ``portfolio_accounts`` mirror
    (fresh after every local write) and falls back to the most recent
    ``portfolio_snapshots`` row plus its items.
    """
    latest = None
    latest_items = pd.DataFrame()
    try:
        snap_df = pd.read_sql(
            text("SELECT * FROM portfolio_snapshots ORDER BY run_date DESC LIMIT 1"),
            engine,
        )
        if not snap_df.empty:
            latest = snap_df.iloc[0]
            latest_items = pd.read_sql(
                text("SELECT * FROM portfolio_snapshot_items WHERE snapshot_id = :sid"),
                engine,
                params={"sid": int(latest["id"])},
            )
    except Exception:
        pass

    fallback_by_key: dict = {}
    fallback_by_ticker: dict = {}
    if not latest_items.empty:
        for _, item in latest_items.iterrows():
            ticker = str(item.get("ticker") or "").upper()
            if not ticker:
                continue
            fb = {
                "fallback_price": _float(item.get("price")),
                "fallback_day_pct": item.get("day_change_pct"),
            }
            fallback_by_ticker[ticker] = fb
            key = (str(item.get("account") or ""), ticker)
            fallback_by_key[key] = fb

    try:
        holdings_df = pd.read_sql(
            text(
                "SELECT account, ticker, shares, avg_price, currency, cost_basis_cad "
                "FROM portfolio_holdings ORDER BY account, ticker"
            ),
            engine,
        )
    except Exception:
        holdings_df = pd.DataFrame()
    try:
        accounts_df = pd.read_sql(
            text("SELECT account, cash, initial_cash FROM portfolio_accounts"),
            engine,
        )
    except Exception:
        accounts_df = pd.DataFrame()

    snapshot_fx = _float(latest.get("fx_usd_cad")) if latest is not None else 0.0
    fx_fallback = snapshot_fx if snapshot_fx > 0 else 1.35
    fx = _cached_fx_usd_cad(fx_fallback)

    holdings: list[dict] = []
    basis_label = ""
    if not holdings_df.empty:
        for _, h in holdings_df.iterrows():
            ticker = str(h.get("ticker") or "").upper()
            if not ticker:
                continue
            row = {
                "account": h.get("account") or "CAD",
                "ticker": ticker,
                "shares": _float(h.get("shares")),
                "avg_price": _float(h.get("avg_price")),
                "currency": h.get("currency"),
                "cost_basis_cad": _float(h.get("cost_basis_cad")),
            }
            fb = fallback_by_key.get(
                (str(row["account"]), ticker)
            ) or fallback_by_ticker.get(ticker)
            if fb:
                row.update(fb)
            holdings.append(row)
        basis_label = "synced holdings (portfolio_holdings)"
    elif latest is not None and not latest_items.empty:
        for _, item in latest_items.iterrows():
            ticker = str(item.get("ticker") or "").upper()
            if not ticker:
                continue
            cost_cad = _float(item.get("value_cad")) - _float(item.get("return_cad"))
            holdings.append(
                {
                    "account": item.get("account") or "CAD",
                    "ticker": ticker,
                    "shares": _float(item.get("shares")),
                    "avg_price": _float(item.get("avg_price")),
                    "currency": None,
                    "cost_basis_cad": cost_cad if cost_cad > 0 else 0.0,
                    "fallback_price": _float(item.get("price")),
                    "fallback_day_pct": item.get("day_change_pct"),
                }
            )
        basis_label = f"latest snapshot ({str(latest['run_date'])[:10]})"

    cash_cad = 0.0
    initial_cad = 0.0
    accounts_usable = False
    if not accounts_df.empty:
        for _, a in accounts_df.iterrows():
            mult = 1.0
            if str(a.get("account") or "").strip().upper() == "USD":
                mult = fx
            cash_cad += _float(a.get("cash")) * mult
            initial_cad += _float(a.get("initial_cash")) * mult
        accounts_usable = cash_cad > 0 or initial_cad > 0

    if not accounts_usable and latest is not None:
        cash_cad = _float(latest.get("cash_cad"))
        net_snap = _float(latest.get("net_worth_cad"))
        all_time_snap = _float(latest.get("all_time_cad"))
        if net_snap > 0 and all_time_snap != 0:
            candidate = net_snap - all_time_snap
            if candidate > 0:
                initial_cad = candidate
        if initial_cad <= 0 and net_snap > 0:
            all_time_pct_snap = _float(latest.get("all_time_pct"))
            if all_time_pct_snap > -100 and all_time_pct_snap != 0:
                initial_cad = net_snap / (1 + all_time_pct_snap / 100)

    if not basis_label:
        if accounts_usable:
            basis_label = "synced accounts (portfolio_accounts)"
        elif latest is not None:
            basis_label = f"latest snapshot ({str(latest['run_date'])[:10]})"

    return {
        "holdings": holdings,
        "cash_cad": cash_cad,
        "initial_cad": initial_cad,
        "fx_usd_cad": fx,
        "basis_label": basis_label or "no synced data",
        "latest_snapshot_date": (
            str(latest["run_date"])[:10] if latest is not None else None
        ),
        "has_data": bool(holdings or cash_cad > 0),
    }


def load_dates():
    try:
        df = pd.read_sql("SELECT run_date FROM brief_runs ORDER BY run_date", engine)
        return df["run_date"].tolist()
    except Exception:
        return []


dates = load_dates()
if not dates:
    st.info("No brief runs found. Run `python main.py brief --persist` first.")
    st.stop()

if "date_idx" not in st.session_state:
    st.session_state.date_idx = len(dates) - 1

col1, col2, col3 = st.columns([1, 8, 1])
with col1:
    if st.button("◀", disabled=st.session_state.date_idx <= 0):
        st.session_state.date_idx -= 1
        st.rerun()
with col3:
    if st.button("▶", disabled=st.session_state.date_idx >= len(dates) - 1):
        st.session_state.date_idx += 1
        st.rerun()
with col2:
    st.session_state.date_idx = st.select_slider(
        "Date",
        options=range(len(dates)),
        value=st.session_state.date_idx,
        format_func=lambda i: str(dates[i])[:10] if dates[i] else str(i),
    )

selected_date = dates[st.session_state.date_idx]
selected_date_str = str(selected_date)[:10]

tabs = st.tabs(
    [
        "Overview",
        "Performance",
        "Performance vs Benchmark",
        "Risk & Attribution",
        "Risk Limits",
        "Allocation",
        "Conviction",
        "Trade Plans",
        "Top Buys",
        "Stock Status",
        "Ticker Deep Dive",
        "Transactions",
        "Lots",
        "Track Record",
        "Alerts",
        "Watchlist Zones",
    ]
)

with tabs[0]:
    st.header(f"Overview - {selected_date_str}")
    try:
        market_df = pd.read_sql(
            text("SELECT indices, news FROM market_overview WHERE run_date = :d"),
            engine,
            params={"d": selected_date_str},
        )
        if not market_df.empty:
            indices = market_df.iloc[0]["indices"]
            if isinstance(indices, str):
                indices = json.loads(indices)
            news = market_df.iloc[0]["news"]
            if isinstance(news, str):
                news = json.loads(news)
            cols = st.columns(3)
            for i, name in enumerate(["S&P 500", "NASDAQ", "TSX 60"]):
                if name in indices:
                    d = indices[name]
                    cols[i].metric(
                        name,
                        f"{d.get('close', 0):,.2f}",
                        f"{d.get('chg_pct', 0):+.2f}%",
                    )
            _render_market_news(news)
    except Exception as e:
        st.warning(f"Market data unavailable: {e}")

    try:
        snapshots_df = pd.read_sql(
            text("SELECT * FROM portfolio_snapshots ORDER BY run_date DESC"),
            engine,
        )
        peak_df = pd.read_sql(
            text("SELECT net_worth_cad FROM portfolio_snapshots"), engine
        )
        peak_nw = float(peak_df["net_worth_cad"].max()) if not peak_df.empty else 0.0
    except Exception:
        snapshots_df = pd.DataFrame()
        peak_nw = 0.0

    live_left, live_right = st.columns([4, 1])
    with live_left:
        live_mode = st.toggle(
            "Live prices",
            value=True,
            key="overview_live_prices",
            help=(
                "Re-price the latest synced holdings with live quotes. Turn off to "
                "view the stored snapshot for the selected date."
            ),
        )
    with live_right:
        refresh_live = st.button(
            "🔄 Refresh prices",
            key="overview_refresh_prices",
            use_container_width=True,
            disabled=not live_mode,
        )
    if refresh_live:
        _cached_live_quotes.clear()
        _cached_live_stats.clear()
        _cached_fx_usd_cad.clear()
        st.rerun()

    live_result = None
    live_basis = None
    if live_mode:
        try:
            live_basis = _load_live_basis()
            if live_basis["has_data"]:
                tickers = tuple(
                    sorted({row["ticker"] for row in live_basis["holdings"]})
                )
                if tickers:
                    quotes, quotes_at = _cached_live_quotes(tickers)
                else:
                    quotes, quotes_at = {}, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                live_result = live_quotes.reprice_portfolio(
                    live_basis["holdings"],
                    quotes,
                    live_basis["fx_usd_cad"],
                    cash_cad=live_basis["cash_cad"],
                    initial_cad=live_basis["initial_cad"],
                )
                live_result["quotes_at"] = quotes_at
            else:
                st.info("No synced holdings or snapshot found for live pricing.")
        except Exception as e:
            st.warning(
                f"Live pricing unavailable — showing stored snapshot instead: {e}"
            )
            live_result = None

    try:
        if live_result is not None:
            current_nw = float(live_result["net_worth"])
            st.caption(
                f"Live as of {live_result['quotes_at']} · FX USD/CAD "
                f"{live_result['fx_usd_cad']:.4f} · basis: {live_basis['basis_label']} · "
                "quotes cached up to 60s"
            )
            latest_snap_date = live_basis.get("latest_snapshot_date")
            if latest_snap_date and latest_snap_date != selected_date_str:
                st.caption(
                    "Live view uses the latest synced holdings; the date slider still "
                    "controls historical charts and the other tabs."
                )
            if live_basis["holdings"] and not live_result["live_count"]:
                st.warning(
                    "Could not fetch live quotes — using stored snapshot prices / cost basis."
                )
            elif live_result["missing"]:
                st.caption(
                    "⚠ No live quote for: "
                    + ", ".join(live_result["missing"])
                    + " — using stored snapshot price or cost basis."
                )

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Net Worth (CAD)", f"${current_nw:,.2f}")
            c2.metric("Invested", f"${live_result['invested']:,.2f}")
            c3.metric("Cash", f"${live_result['cash']:,.2f}")
            c4.metric(
                "Day Change",
                _signed_cad(live_result["day_chg"]),
                f"{live_result['day_pct']:+.2f}%",
            )
            c5.metric(
                "All-Time",
                f"{live_result['all_time_pct']:+.2f}%",
                _signed_cad(live_result["all_time_cad"]),
            )
            live_peak_nw = max(peak_nw, current_nw)
            if live_peak_nw > 0:
                change_from_peak_pct = (current_nw - live_peak_nw) / live_peak_nw * 100
                change_from_peak_amt = current_nw - live_peak_nw
                c6.metric(
                    "Peak Net Worth (CAD)",
                    f"${live_peak_nw:,.2f}",
                    delta=f"{change_from_peak_pct:+.2f}%",
                )
                if current_nw > peak_nw:
                    st.caption("Live net worth is at a new high.")
                else:
                    st.caption(
                        "Live vs peak net worth: "
                        f"{change_from_peak_pct:+.2f}% ({_signed_cad(change_from_peak_amt)})"
                    )

            if live_result["rows"]:
                st.subheader("Portfolio Stocks — Live Prices & Statistics")
                hold_tickers = tuple(
                    sorted({row["ticker"] for row in live_result["rows"]})
                )
                try:
                    stats = _cached_live_stats(hold_tickers)
                except Exception:
                    stats = {}
                holdings_df = pd.DataFrame(
                    live_quotes.build_holdings_table(live_result["rows"], stats)
                )
                _pnl_columns = [
                    col
                    for col in (
                        "Day %",
                        "Day P&L (CAD)",
                        "Unrealized P&L (CAD)",
                        "Return %",
                        "% from 52w High",
                        "52w Change %",
                        "Upside %",
                    )
                    if col in holdings_df.columns
                ]
                _style_df = pd.DataFrame(
                    "", index=holdings_df.index, columns=holdings_df.columns
                )
                for _col in _pnl_columns:
                    _style_df[_col] = holdings_df[_col].map(live_quotes.pnl_color)
                if (
                    "Live Price" in holdings_df.columns
                    and "Day %" in holdings_df.columns
                ):
                    _style_df["Live Price"] = holdings_df["Day %"].map(
                        live_quotes.pnl_color
                    )
                _styled_holdings = holdings_df.style.apply(
                    lambda _: _style_df, axis=None
                )
                st.dataframe(
                    _styled_holdings,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Shares": st.column_config.NumberColumn(format="%,.4f"),
                        "Avg Cost": st.column_config.NumberColumn(format="%,.2f"),
                        "Live Price": st.column_config.NumberColumn(format="%,.2f"),
                        "Day %": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Day P&L (CAD)": st.column_config.NumberColumn(format="%+,.2f"),
                        "Market Value (CAD)": st.column_config.NumberColumn(
                            format="%,.2f"
                        ),
                        "Unrealized P&L (CAD)": st.column_config.NumberColumn(
                            format="%+,.2f"
                        ),
                        "Return %": st.column_config.NumberColumn(format="%+.2f%%"),
                        "52w Low": st.column_config.NumberColumn(format="%,.2f"),
                        "52w High": st.column_config.NumberColumn(format="%,.2f"),
                        "% from 52w High": st.column_config.NumberColumn(
                            format="%+.1f%%"
                        ),
                        "52w Change %": st.column_config.NumberColumn(format="%+.1f%%"),
                        "P/E": st.column_config.NumberColumn(format="%.1f"),
                        "Fwd P/E": st.column_config.NumberColumn(format="%.1f"),
                        "Div Yield %": st.column_config.NumberColumn(format="%.2f%%"),
                        "Market Cap": st.column_config.NumberColumn(format="%,.0f"),
                        "Target": st.column_config.NumberColumn(format="%,.2f"),
                        "Upside %": st.column_config.NumberColumn(format="%+.1f%%"),
                        "Beta": st.column_config.NumberColumn(format="%.2f"),
                    },
                )
                st.caption(
                    "Prices are in each stock's native currency; value and P&L are in CAD. "
                    "Statistics via Yahoo Finance (company/fundamental data cached up to 15 min)."
                )
        else:
            # Stored snapshot matching the selected date, falling back to latest.
            snapshot_df = pd.read_sql(
                text(
                    "SELECT * FROM portfolio_snapshots WHERE run_date::text LIKE :d"
                    " ORDER BY run_date DESC LIMIT 1"
                ),
                engine,
                params={"d": f"{selected_date_str}%"},
            )
            if not snapshot_df.empty:
                latest = snapshot_df.iloc[0]
            elif not snapshots_df.empty:
                latest = snapshots_df.iloc[0]
            else:
                latest = None

            if latest is not None:
                current_nw = _float(latest.get("net_worth_cad"))
                c1, c2, c3, c4, c5, c6 = st.columns(6)
                c1.metric("Net Worth (CAD)", f"${current_nw:,.2f}")
                c2.metric("Invested", f"${_float(latest.get('invested_cad')):,.2f}")
                c3.metric("Cash", f"${_float(latest.get('cash_cad')):,.2f}")
                c4.metric(
                    "Day Change",
                    _signed_cad(latest.get("day_change_cad")),
                    f"{_float(latest.get('day_pct')):+.2f}%",
                )
                c5.metric("All-Time", f"{_float(latest.get('all_time_pct')):+.2f}%")

                if peak_nw > 0:
                    change_from_peak_pct = (current_nw - peak_nw) / peak_nw * 100
                    change_from_peak_amt = current_nw - peak_nw
                    c6.metric(
                        "Peak Net Worth (CAD)",
                        f"${peak_nw:,.2f}",
                        delta=f"{change_from_peak_pct:+.2f}%",
                    )
                    st.caption(
                        "Selected vs peak net worth: "
                        f"{change_from_peak_pct:+.2f}% ({_signed_cad(change_from_peak_amt)})"
                    )

        if len(snapshots_df) > 1:
            st.subheader("Net Worth Trend")
            autoscale = st.checkbox(
                "Autoscale Y-Axis (Zoom to Visible Range)", value=False
            )

            fig = go.Figure()
            df_plot = snapshots_df.sort_values("run_date")
            trend_dates = to_iso_dates(df_plot["run_date"])
            fig.add_trace(
                go.Scatter(
                    x=trend_dates,
                    y=df_plot["net_worth_cad"],
                    name="Net Worth",
                    mode="lines+markers",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=trend_dates,
                    y=df_plot["invested_cad"],
                    name="Invested",
                    mode="lines",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=trend_dates,
                    y=df_plot["cash_cad"],
                    name="Cash",
                    mode="lines",
                )
            )

            yaxis_config = {}
            if autoscale:
                yaxis_config = {"autorange": True}

            fig.update_layout(
                title="", height=400, yaxis=yaxis_config, uirevision="constant"
            )
            fig.update_xaxes(
                **date_category_axis(trend_dates, max_ticks=8)
            )
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Portfolio data unavailable: {e}")

with tabs[1]:
    st.header("Performance Metrics")
    try:
        snapshots_df = pd.read_sql(
            text(
                "SELECT run_date, net_worth_cad FROM portfolio_snapshots ORDER BY run_date"
            ),
            engine,
        )
        if len(snapshots_df) >= 2:
            df = snapshots_df.copy()
            df["returns"] = df["net_worth_cad"].pct_change()
            daily_rets = df["returns"].dropna().tolist()
            values = df["net_worth_cad"].tolist()
            from src.services import performance

            sharpe = performance.sharpe_ratio(daily_rets)
            sortino = performance.sortino_ratio(daily_rets)
            mdd = performance.max_drawdown(values)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sharpe Ratio", f"{sharpe:.2f}")
            c2.metric("Sortino Ratio", f"{sortino:.2f}")
            c3.metric("Max Drawdown", f"{mdd:.2%}")
            c4.metric(
                "Total Return",
                f"{((values[-1] / values[0]) - 1):.2%}" if values[0] != 0 else "N/A",
            )
            fig = px.histogram(
                x=daily_rets, nbins=30, title="Daily Returns Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need more history for performance metrics")
    except Exception as e:
        st.warning(f"Performance calculation error: {e}")

    st.divider()
    st.subheader("Strategy Comparison — Real vs Paper vs Trade Plan vs Predictions")
    try:
        from src.paper_comparison import load_strategy_comparison

        comparison = load_strategy_comparison(engine)
        warnings = comparison.get("warnings") or []
        if not comparison.get("available"):
            st.info(
                "Strategy comparison needs at least two shared daily snapshots "
                "for the real portfolio and paper accounts. Run the paper "
                "cycle (`paper run` / `paper compare`) on two or more days; "
                "shared paper tables are written when Supabase REST is configured."
            )
            for warning in warnings:
                st.caption(f"⚠ {warning}")
        else:
            st.caption(
                f"Common window: {comparison['start']} → {comparison['end']} "
                f"({comparison['days']} days) · benchmark "
                f"{comparison['benchmark_symbol']} · both series aligned to the "
                "latest strategy start and earliest common end."
            )
            if comparison.get("leader_label"):
                st.success(
                    f"Best total return over this window: "
                    f"**{comparison['leader_label']}**"
                )
            rows = []
            for row in comparison.get("strategies") or []:
                rows.append(
                    {
                        "Strategy": row["label"],
                        "Total return (TWR)": row.get("total_return"),
                        "XIRR": row.get("xirr"),
                        "Max drawdown": row.get("max_drawdown"),
                        "Excess vs benchmark": row.get("excess_return"),
                        "vs real": row.get("vs_real"),
                        "Net P&L (CAD)": row.get("net_pnl_cad"),
                        "Snapshots": row.get("data_points"),
                    }
                )
            bench = comparison.get("benchmark")
            if bench:
                rows.append(
                    {
                        "Strategy": f"Benchmark ({bench.get('label')})",
                        "Total return (TWR)": bench.get("total_return"),
                        "XIRR": None,
                        "Max drawdown": bench.get("max_drawdown"),
                        "Excess vs benchmark": None,
                        "vs real": None,
                        "Net P&L (CAD)": None,
                        "Snapshots": bench.get("data_points"),
                    }
                )

            def _pct(value):
                return "—" if value is None else f"{float(value) * 100.0:+.2f}%"

            def _money(value):
                return "—" if value is None else f"${float(value):,.2f}"

            for row in rows:
                row["Total return (TWR)"] = _pct(row["Total return (TWR)"])
                row["XIRR"] = _pct(row["XIRR"])
                row["Max drawdown"] = (
                    "—"
                    if row["Max drawdown"] is None
                    else f"{float(row['Max drawdown']) * 100.0:.2f}%"
                )
                row["Excess vs benchmark"] = _pct(row["Excess vs benchmark"])
                row["vs real"] = _pct(row["vs real"])
                row["Net P&L (CAD)"] = _money(row["Net P&L (CAD)"])
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            chart = comparison.get("chart") or {}
            chart_dates = chart.get("dates") or []
            if chart_dates:
                fig = go.Figure()
                for series in chart.get("series") or []:
                    is_bench = series.get("key") == "BENCHMARK"
                    fig.add_trace(
                        go.Scatter(
                            x=chart_dates,
                            y=series.get("values") or [],
                            mode="lines",
                            name=series.get("label") or series.get("key"),
                            line={
                                "dash": "dash" if is_bench else "solid",
                                "width": 2,
                            },
                            connectgaps=True,
                        )
                    )
                fig.update_layout(
                    title="Cumulative return over common window (%)",
                    yaxis_title="Return (%)",
                    hovermode="x unified",
                    height=420,
                )
                fig.update_xaxes(
                    **date_category_axis(chart_dates, max_ticks=8)
                )
                st.plotly_chart(fig, use_container_width=True)
            for warning in warnings:
                st.caption(f"⚠ {warning}")
            st.caption(
                "Paper strategies use the same deterministic plans, sizing and "
                "cost assumptions as the real planner; comparison is a forward "
                "test to decide whether to adopt a strategy, not financial advice."
            )
    except Exception as e:
        st.warning(f"Paper strategy comparison error: {e}")

with tabs[2]:
    st.header("Performance vs Benchmark")
    try:
        import calendar as _calendar

        from src.instruments import infer_currency
        from src.performance_report import choose_benchmarks
        from src.services import performance as perf

        snap_df = pd.read_sql(
            text(
                "SELECT run_date, net_worth_cad, cash_cad, fx_usd_cad "
                "FROM portfolio_snapshots ORDER BY run_date"
            ),
            engine,
        )
        if len(snap_df) < 2:
            st.info(
                "Need at least two daily portfolio snapshots to chart performance "
                "vs a benchmark."
            )
        else:
            snap_df["run_date"] = pd.to_datetime(snap_df["run_date"]).dt.date
            curve = [
                (row.run_date, float(row.net_worth_cad or 0.0))
                for row in snap_df.itertuples()
            ]
            fx_points = sorted(
                (row.run_date, float(row.fx_usd_cad))
                for row in snap_df.itertuples()
                if row.fx_usd_cad and float(row.fx_usd_cad) > 0
            )

            def _fx_at(when):
                rate = fx_points[0][1] if fx_points else 1.0
                for d, value in fx_points:
                    if d <= when:
                        rate = value
                    else:
                        break
                return rate

            flows: list[tuple] = []
            try:
                flows_df = pd.read_sql(
                    text(
                        "SELECT trade_date, account, type, cash_delta "
                        "FROM ledger_transactions "
                        "WHERE type IN ('deposit', 'withdrawal') "
                        "ORDER BY trade_date, ledger_id"
                    ),
                    engine,
                )
            except Exception:
                flows_df = pd.DataFrame()
            for row in flows_df.itertuples():
                when = pd.to_datetime(row.trade_date).date()
                amount = float(row.cash_delta or 0.0)
                if str(row.account or "").strip().upper() == "USD":
                    amount *= _fx_at(when)
                if amount:
                    flows.append((when, amount))

            twr_points = perf.twr_series(curve, flows)
            twr_map = dict(twr_points)
            twr_total = twr_points[-1][1] - 1.0 if len(twr_points) >= 2 else 0.0
            start_date, start_value = curve[0]
            end_date, end_value = curve[-1]
            drawdowns = perf.drawdown_series([v for _, v in twr_points])
            max_dd = min(drawdowns) if drawdowns else 0.0

            # Newer performance module exposes this helper.  Keep an inline
            # fallback because long-lived Streamlit processes can cache an
            # older imported module across script reloads.
            xirr_helper = getattr(perf, "xirr_flows_from_valuation", None)
            if xirr_helper is not None:
                xirr_flows = xirr_helper(curve, flows)
            else:
                xirr_flows = []
                if start_value > 0:
                    xirr_flows.append((start_date, -float(start_value)))
                for when, amount in flows:
                    if start_date < when <= end_date and amount:
                        xirr_flows.append((when, -float(amount)))
                if end_value > 0:
                    xirr_flows.append((end_date, float(end_value)))
            xirr_val = perf.xirr(xirr_flows)

            latest = snap_df.iloc[-1]
            latest_fx = float(latest.fx_usd_cad or _fx_at(end_date))
            try:
                item_df = pd.read_sql(
                    text(
                        "SELECT psi.ticker, SUM(psi.value_cad) AS value_cad, "
                        "SUM(psi.return_cad) AS return_cad "
                        "FROM portfolio_snapshot_items psi "
                        "JOIN portfolio_snapshots ps ON ps.id = psi.snapshot_id "
                        "WHERE ps.run_date = "
                        "(SELECT MAX(run_date) FROM portfolio_snapshots) "
                        "GROUP BY psi.ticker"
                    ),
                    engine,
                )
            except Exception:
                item_df = pd.DataFrame()

            usd_value = 0.0
            cad_value = float(latest.cash_cad or 0.0)
            for row in item_df.itertuples():
                value = float(row.value_cad or 0.0)
                if infer_currency(str(row.ticker or "")) == "USD":
                    usd_value += value
                else:
                    cad_value += value
            exposed = usd_value + cad_value
            exposure = (
                {"USD": usd_value / exposed, "CAD": cad_value / exposed}
                if exposed > 0 else {"CAD": 1.0}
            )

            choice = choose_benchmarks(None, exposure)
            bench_weights = dict(choice["weights"])
            symbols = list(bench_weights.keys())
            fetch_tickers = list(dict.fromkeys(symbols + ["CAD=X"]))
            start_fetch = start_date - timedelta(days=14)
            placeholders = ", ".join(f":t{i}" for i in range(len(fetch_tickers)))
            params = {f"t{i}": t for i, t in enumerate(fetch_tickers)}
            params["start"] = start_fetch.isoformat()
            params["end"] = end_date.isoformat()
            try:
                bars_df = pd.read_sql(
                    text(
                        "SELECT ticker, date, close FROM price_bars_daily "
                        f"WHERE ticker IN ({placeholders}) "
                        "AND date >= CAST(:start AS date) "
                        "AND date <= CAST(:end AS date) "
                        "ORDER BY ticker, date"
                    ),
                    engine,
                    params=params,
                )
            except Exception:
                bars_df = pd.DataFrame()
            series_by_ticker: dict = {}
            for row in bars_df.itertuples():
                close = row.close
                if close is None or float(close) <= 0:
                    continue
                when = pd.to_datetime(row.date).date()
                series_by_ticker.setdefault(str(row.ticker).upper(), []).append(
                    (when, float(close))
                )
            fx_series = series_by_ticker.get("CAD=X") or fx_points

            curves: dict = {}
            for symbol in symbols:
                raw = series_by_ticker.get(symbol.upper(), [])
                if not raw:
                    continue
                if infer_currency(symbol) == "USD":
                    raw, _adjusted = perf.convert_prices_to_cad(
                        raw, fx_series, "USD"
                    )
                clean = perf._clean_series(raw)
                base = None
                for when, value in clean:
                    if when <= start_date:
                        base = value
                if base is None:
                    for when, value in clean:
                        if when >= start_date:
                            base = value
                            break
                if not base:
                    continue
                curves[symbol] = [(start_date, float(base))] + [
                    (when, value) for when, value in clean if when > start_date
                ]

            bench_series: list = []
            norm_weights: dict = {}
            if curves:
                active_weight = sum(bench_weights[s] for s in curves)
                norm_weights = {
                    s: bench_weights[s] / active_weight for s in curves
                }
                if len(curves) == 1:
                    only = next(iter(curves.values()))
                    base = only[0][1]
                    bench_series = [(d, v / base) for d, v in only]
                else:
                    bench_series = perf.blend_benchmark_series(
                        curves, norm_weights
                    )
            if not bench_series:
                st.warning(
                    "No benchmark price history found in price_bars_daily for "
                    f"{', '.join(symbols)}; showing portfolio TWR only."
                )
            bench_aligned = (
                perf.align_series_on_or_before(
                    bench_series, [d for d, _ in curve]
                )
                if bench_series else {}
            )
            bench_total = (
                bench_series[-1][1] - 1.0 if len(bench_series) >= 2 else None
            )
            bench_label = choice["label"]
            if choice["blended"] and norm_weights:
                bench_label = "Blended (" + ", ".join(
                    f"{s} {norm_weights[s]:.0%}" for s in norm_weights
                ) + ")"

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "XIRR (annualized)",
                f"{xirr_val:.2%}" if xirr_val is not None else "N/A",
            )
            m2.metric("TWR (cumulative)", f"{twr_total:.2%}")
            m3.metric(
                f"Benchmark ({bench_label})",
                f"{bench_total:.2%}" if bench_total is not None else "N/A",
            )
            m4.metric(
                "Excess vs benchmark",
                f"{twr_total - bench_total:+.2%}"
                if bench_total is not None else "N/A",
            )
            m5.metric("Max drawdown", f"{max_dd:.2%}")

            chart_dates = to_iso_dates(when for when, _nw in curve)
            chart_rows = []
            for idx, (when, _nw) in enumerate(curve):
                twr_idx = twr_map.get(when, 1.0)
                bench_idx = bench_aligned.get(when)
                chart_rows.append(
                    {
                        "Date": chart_dates[idx],
                        "Portfolio (TWR)": (twr_idx - 1.0) * 100.0,
                        "Benchmark": (
                            (bench_idx - 1.0) * 100.0
                            if bench_idx is not None else None
                        ),
                    }
                )
            chart_df = pd.DataFrame(chart_rows)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=chart_df["Date"],
                    y=chart_df["Portfolio (TWR)"],
                    mode="lines",
                    name="Portfolio (TWR)",
                )
            )
            if chart_df["Benchmark"].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=chart_df["Date"],
                        y=chart_df["Benchmark"],
                        mode="lines",
                        name=f"Benchmark: {bench_label}",
                    )
                )
            fig.update_layout(
                title="Cumulative return vs benchmark (%)",
                yaxis_title="Return (%)",
                hovermode="x unified",
                height=400,
            )
            fig.update_xaxes(
                **date_category_axis(
                    chart_dates, max_ticks=8, title="Snapshot date"
                )
            )
            st.plotly_chart(fig, use_container_width=True)

            dd_df = pd.DataFrame(
                {
                    "Date": chart_df["Date"],
                    "Drawdown %": [d * 100.0 for d in drawdowns],
                }
            )
            dd_fig = px.area(
                dd_df,
                x="Date",
                y="Drawdown %",
                title="Drawdown from running peak (TWR)",
            )
            dd_fig.update_layout(height=300)
            dd_fig.update_xaxes(
                **date_category_axis(chart_dates, max_ticks=8)
            )
            st.plotly_chart(dd_fig, use_container_width=True)

            monthly = perf.monthly_returns(curve, flows)
            if monthly:
                mdf = pd.DataFrame(monthly)
                mdf["Year"] = mdf["month"].str[:4]
                mdf["MonthNum"] = mdf["month"].str[5:7].astype(int)
                month_order = [
                    _calendar.month_abbr[i] for i in range(1, 13)
                ]
                mdf["Month"] = mdf["MonthNum"].map(
                    lambda m: _calendar.month_abbr[m]
                )
                pivot = mdf.pivot(
                    index="Year", columns="Month", values="return"
                ).reindex(columns=month_order)
                pivot = pivot.reindex(sorted(pivot.index, reverse=True))
                values = (pivot * 100.0).to_numpy(dtype=float)
                finite = values[~pd.isna(values)]
                limit = (
                    float(max(abs(finite.min()), abs(finite.max())))
                    if finite.size else 1.0
                )
                limit = max(limit, 0.1)
                heat_fig = px.imshow(
                    pivot * 100.0,
                    text_auto=".1f",
                    aspect="auto",
                    color_continuous_scale="RdYlGn",
                    zmin=-limit,
                    zmax=limit,
                    title="Monthly returns heatmap — portfolio TWR (%)",
                )
                heat_fig.update_layout(height=260)
                st.plotly_chart(heat_fig, use_container_width=True)

            contrib: dict = {}
            for row in item_df.itertuples():
                ticker = str(row.ticker or "").upper()
                if not ticker:
                    continue
                contrib[ticker] = contrib.get(ticker, 0.0) + float(
                    row.return_cad or 0.0
                )
            try:
                realized_df = pd.read_sql(
                    text(
                        "SELECT ticker, account, SUM(realized_pnl) AS pnl "
                        "FROM ledger_disposals GROUP BY ticker, account"
                    ),
                    engine,
                )
            except Exception:
                realized_df = pd.DataFrame()
            for row in realized_df.itertuples():
                ticker = str(row.ticker or "").upper()
                if not ticker:
                    continue
                amount = float(row.pnl or 0.0)
                if str(row.account or "").strip().upper() == "USD":
                    amount *= latest_fx
                contrib[ticker] = contrib.get(ticker, 0.0) + amount
            try:
                div_df = pd.read_sql(
                    text(
                        "SELECT ticker, account, SUM(net) AS net "
                        "FROM ledger_dividends GROUP BY ticker, account"
                    ),
                    engine,
                )
            except Exception:
                div_df = pd.DataFrame()
            for row in div_df.itertuples():
                ticker = str(row.ticker or "").upper()
                if not ticker:
                    continue
                amount = float(row.net or 0.0)
                if str(row.account or "").strip().upper() == "USD":
                    amount *= latest_fx
                contrib[ticker] = contrib.get(ticker, 0.0) + amount

            if contrib:
                contrib_df = pd.DataFrame(
                    [{"Ticker": t, "P&L (CAD)": v} for t, v in contrib.items()]
                ).sort_values("P&L (CAD)")
                colors = [
                    "#2ca02c" if v >= 0 else "#d62728"
                    for v in contrib_df["P&L (CAD)"]
                ]
                bar_fig = go.Figure(
                    go.Bar(
                        x=contrib_df["Ticker"],
                        y=contrib_df["P&L (CAD)"],
                        marker_color=colors,
                        hovertemplate="%{x}: %{y:,.2f} CAD<extra></extra>",
                    )
                )
                bar_fig.update_layout(
                    title=(
                        "P&L contribution by holding (CAD, net of fees) — "
                        "realized + unrealized + dividends"
                    ),
                    yaxis_title="CAD",
                    height=350,
                )
                st.plotly_chart(bar_fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Performance vs benchmark error: {e}")

with tabs[3]:
    st.header("Risk & Attribution")
    try:
        items_df = pd.read_sql(
            text("""
            SELECT ps.run_date, psi.ticker, psi.value_cad, psi.shares, psi.price
            FROM portfolio_snapshot_items psi
            JOIN portfolio_snapshots ps ON ps.id = psi.snapshot_id
            ORDER BY ps.run_date, psi.value_cad DESC
        """),
            engine,
        )

        snapshot_row = pd.read_sql(
            text(
                "SELECT cash_cad, invested_cad FROM portfolio_snapshots WHERE"
                " run_date::text LIKE :d LIMIT 1"
            ),
            engine,
            params={"d": f"{selected_date_str}%"},
        )

        if (
            not items_df.empty
            and selected_date_str in items_df["run_date"].astype(str).values
        ):
            day_items = items_df[
                items_df["run_date"].astype(str).str[:10] == selected_date_str
            ]
            if not day_items.empty:
                cash_val = (
                    float(snapshot_row.iloc[0]["cash_cad"])
                    if not snapshot_row.empty
                    else 0.0
                )

                col_a, col_b = st.columns(2)

                with col_a:
                    fig1 = px.pie(
                        day_items,
                        values="value_cad",
                        names="ticker",
                        title="Equities Allocation Only",
                    )
                    st.plotly_chart(fig1, use_container_width=True)

                with col_b:
                    # Chart 2: Equities + Cash breakdown
                    cash_df = pd.DataFrame(
                        [
                            {
                                "ticker": "CASH",
                                "value_cad": cash_val,
                                "shares": 0,
                                "price": 1,
                            }
                        ]
                    )
                    combined_df = pd.concat([day_items, cash_df], ignore_index=True)
                    fig2 = px.pie(
                        combined_df,
                        values="value_cad",
                        names="ticker",
                        title="Allocation with Cash Included",
                    )
                    st.plotly_chart(fig2, use_container_width=True)

                # Chart 3: Invested vs Cash aggregate comparison
                invested_val = (
                    float(snapshot_row.iloc[0]["invested_cad"])
                    if not snapshot_row.empty
                    else day_items["value_cad"].sum()
                )
                summary_comp_df = pd.DataFrame(
                    {
                        "Asset Type": ["Equities", "Cash"],
                        "Value": [invested_val, cash_val],
                    }
                )
                fig3 = px.pie(
                    summary_comp_df,
                    values="Value",
                    names="Asset Type",
                    title="Total Portfolio Breakdown (Equities vs. Cash)",
                )
                st.plotly_chart(fig3, use_container_width=True)

                st.dataframe(
                    day_items[["ticker", "shares", "price", "value_cad"]].rename(
                        columns={"value_cad": "Value (CAD)"}
                    )
                )
        else:
            st.info("No attribution data for selected date")
    except Exception as e:
        st.warning(f"Attribution error: {e}")

with tabs[4]:
    st.header("Risk Limits")
    try:
        import importlib
        from src import risk_report as risk_report_mod
        from src.instruments import infer_currency
        from src.performance_report import choose_benchmarks

        # Long-lived Streamlit processes can retain an older imported module
        # across script reloads; refresh it so new helpers are available.
        if not hasattr(risk_report_mod, "resolve_stat_aliases"):
            risk_report_mod = importlib.reload(risk_report_mod)
        from src import ticker_map as ticker_map_mod

        if not hasattr(ticker_map_mod, "us_candidate_tickers"):
            importlib.reload(ticker_map_mod)

        selected_snap_df = pd.read_sql(
            text(
                "SELECT * FROM portfolio_snapshots WHERE run_date::text LIKE :d "
                "ORDER BY run_date DESC LIMIT 1"
            ),
            engine,
            params={"d": f"{selected_date_str}%"},
        )
        latest_snap_df = pd.read_sql(
            text("SELECT * FROM portfolio_snapshots ORDER BY run_date DESC LIMIT 1"),
            engine,
        )
        snap_df = selected_snap_df if not selected_snap_df.empty else latest_snap_df
        if snap_df.empty:
            st.info(
                "No portfolio snapshot found for risk analysis. Run "
                "`python main.py brief --persist` first."
            )
        else:
            snap_row = snap_df.iloc[0]
            snap_id = int(snap_row["id"])
            snap_date = str(snap_row.get("run_date") or selected_date_str)[:10]
            if not selected_snap_df.empty and snap_date != selected_date_str:
                st.caption(f"Showing risk snapshot for {snap_date}.")
            items_df = pd.read_sql(
                text(
                    "SELECT ticker, SUM(value_cad) AS value_cad "
                    "FROM portfolio_snapshot_items WHERE snapshot_id = :sid "
                    "GROUP BY ticker ORDER BY SUM(value_cad) DESC"
                ),
                engine,
                params={"sid": snap_id},
            )
            if items_df.empty:
                st.info("No holdings found in the latest snapshot.")
            else:
                tickers = sorted(
                    {
                        str(t).strip().upper()
                        for t in items_df["ticker"].tolist()
                        if str(t).strip()
                    }
                )
                aliases = risk_report_mod.resolve_stat_aliases(tickers)
                proxy_tickers = sorted(
                    {
                        aliases.get(ticker, ticker)
                        for ticker in tickers
                        if aliases.get(ticker, ticker) != ticker
                    }
                    - set(tickers)
                )
                try:
                    stats = _cached_live_stats(tuple(tickers))
                except Exception:
                    stats = {}
                needed_alias_stats = sorted(
                    {
                        aliases.get(ticker, ticker)
                        for ticker in tickers
                        if aliases.get(ticker, ticker) != ticker
                        and (
                            not stats.get(ticker)
                            or (stats.get(ticker) or {}).get("beta") is None
                            or not (stats.get(ticker) or {}).get("sector")
                        )
                    }
                )
                alias_stats: dict = {}
                if needed_alias_stats:
                    try:
                        alias_stats = _cached_live_stats(tuple(needed_alias_stats))
                    except Exception:
                        alias_stats = {}

                def _asset_type_for(info: dict) -> str:
                    quote_type = str(info.get("quote_type") or "").upper()
                    if quote_type in ("ETF", "MUTUALFUND"):
                        return "etf"
                    if quote_type in ("CRYPTOCURRENCY", "CURRENCY"):
                        return "cash"
                    if quote_type == "BOND":
                        return "bond"
                    return "equity"

                holdings: list[dict] = []
                for item in items_df.itertuples():
                    ticker = str(item.ticker or "").strip().upper()
                    if not ticker:
                        continue
                    info = stats.get(ticker) or {}
                    alias = aliases.get(ticker, ticker)
                    alias_info = alias_stats.get(alias) if alias != ticker else None
                    if alias_info:
                        merged_info = dict(alias_info)
                        for key, value in info.items():
                            if value not in (None, "", [], {}):
                                merged_info[key] = value
                        merged_info["currency"] = (
                            str(info.get("currency") or "").upper()
                            or infer_currency(ticker)
                        )
                        info = merged_info
                    currency = (
                        str(info.get("currency") or "").upper()
                        or infer_currency(ticker)
                    )
                    holdings.append(
                        {
                            "ticker": ticker,
                            "value_cad": _float(item.value_cad),
                            "currency": currency,
                            "sector": str(
                                info.get("sector") or info.get("industry") or ""
                            ).strip(),
                            "country": str(info.get("country") or "").strip(),
                            "asset_type": _asset_type_for(info),
                            "beta": info.get("beta"),
                        }
                    )

                cash_cad = _float(snap_row.get("cash_cad"))
                net_worth = _float(snap_row.get("net_worth_cad"))
                invested = sum(row["value_cad"] for row in holdings)
                total_value = net_worth or (invested + cash_cad)
                usd_value = sum(
                    row["value_cad"]
                    for row in holdings
                    if row["currency"] == "USD"
                )
                if total_value > 0:
                    exposure_weights = {
                        "USD": usd_value / total_value,
                        "CAD": max(total_value - usd_value, 0.0) / total_value,
                    }
                else:
                    exposure_weights = {"CAD": 1.0}
                choice = choose_benchmarks(None, exposure_weights)
                bench_weights = dict(choice["weights"])
                bench_symbols = list(bench_weights)

                end_date = date.fromisoformat(snap_date)
                start_fetch = end_date - timedelta(days=400)
                fetch_tickers = list(
                    dict.fromkeys(
                        list(tickers) + proxy_tickers + bench_symbols + ["CAD=X"]
                    )
                )
                placeholders = ", ".join(
                    f":t{i}" for i in range(len(fetch_tickers))
                )
                bar_params = {
                    f"t{i}": t for i, t in enumerate(fetch_tickers)
                }
                bar_params["start"] = start_fetch.isoformat()
                bar_params["end"] = end_date.isoformat()
                try:
                    bars_df = pd.read_sql(
                        text(
                            "SELECT ticker, date, close FROM price_bars_daily "
                            f"WHERE ticker IN ({placeholders}) "
                            "AND date >= CAST(:start AS date) "
                            "AND date <= CAST(:end AS date) "
                            "ORDER BY ticker, date"
                        ),
                        engine,
                        params=bar_params,
                    )
                except Exception:
                    bars_df = pd.DataFrame()

                series_by_ticker: dict[str, list[tuple[date, float]]] = {}
                for row in bars_df.itertuples():
                    close = _float(row.close)
                    if close <= 0:
                        continue
                    when = pd.to_datetime(row.date).date()
                    series_by_ticker.setdefault(
                        str(row.ticker).upper(), []
                    ).append((when, close))

                fx_series = series_by_ticker.get("CAD=X") or []
                snapshot_fx = _float(snap_row.get("fx_usd_cad"), 1.35) or 1.35

                def _fx_at(when: date) -> float:
                    rate = fx_series[0][1] if fx_series else snapshot_fx
                    for fx_date, fx_value in fx_series:
                        if fx_date <= when:
                            rate = fx_value
                        else:
                            break
                    return rate

                def _to_cad(points):
                    return [(d, v * _fx_at(d)) for d, v in points]

                prices: dict[str, list[tuple[date, float]]] = {}
                currency_by_ticker = {
                    row["ticker"]: row["currency"] for row in holdings
                }
                for ticker in tickers:
                    raw = series_by_ticker.get(ticker, [])
                    if not raw:
                        continue
                    prices[ticker] = (
                        _to_cad(raw)
                        if currency_by_ticker.get(ticker) == "USD"
                        else raw
                    )
                holding_ticker_set = set(tickers)
                for ticker in proxy_tickers:
                    if ticker in holding_ticker_set:
                        continue
                    raw = series_by_ticker.get(ticker, [])
                    if not raw:
                        continue
                    prices[ticker] = (
                        _to_cad(raw)
                        if infer_currency(ticker) == "USD"
                        else raw
                    )
                bench_curves: dict[str, list[tuple[date, float]]] = {}
                for symbol in bench_symbols:
                    raw = series_by_ticker.get(symbol.upper(), [])
                    if not raw:
                        continue
                    if infer_currency(symbol) == "USD":
                        raw = _to_cad(raw)
                    bench_curves[symbol] = raw
                bench_points = (
                    risk_report_mod.blend_benchmark_points(
                        bench_curves, bench_weights
                    )
                    if bench_curves
                    else []
                )
                try:
                    equity_df = pd.read_sql(
                        text(
                            "SELECT net_worth_cad FROM portfolio_snapshots "
                            "WHERE run_date <= CAST(:d AS date) ORDER BY run_date"
                        ),
                        engine,
                        params={"d": snap_date},
                    )
                    equity_values = [
                        _float(v) for v in equity_df["net_worth_cad"].tolist()
                    ]
                except Exception:
                    equity_values = []
                try:
                    from src.config import load_risk_settings

                    limits = load_risk_settings()
                except Exception:
                    limits = None

                report = risk_report_mod.build_risk_report(
                    holdings,
                    cash_cad=cash_cad,
                    net_worth_cad=net_worth or None,
                    price_series=prices,
                    benchmark_series=bench_points,
                    benchmark_label=(
                        choice.get("label", "") if bench_points else ""
                    ),
                    fx_usd_cad=snapshot_fx,
                    limits=limits,
                    equity_values=equity_values,
                    today=end_date,
                    ticker_aliases=aliases,
                )

                st.caption(
                    f"Snapshot {snap_date} · actual CAD position weights with cash "
                    "included · prices from price_bars_daily."
                )
                conc = report["concentration"]
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Net Worth (CAD)", f"${report['net_worth_cad']:,.2f}")
                m2.metric("Invested", f"${report['invested_cad']:,.2f}")
                m3.metric("Cash", f"${report['cash_cad']:,.2f}")
                m4.metric("Largest position", f"{conc['largest_weight_pct']:.1f}%")
                m5.metric("Top 5", f"{conc['top5_pct']:.1f}%")
                m6.metric(
                    "HHI / effective",
                    f"{conc['hhi']:.2f} / {conc['effective_holdings']:.1f}",
                )

                breaches = report.get("breaches") or []
                if breaches:
                    st.error(
                        f"{len(breaches)} configured risk limit "
                        f"breach{'es' if len(breaches) != 1 else ''}."
                    )
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Severity": item["severity"],
                                    "Breach": item["label"],
                                    "Current": f"{item['current']:.2f}{item['unit']}",
                                    "Threshold": f"{item['limit']:.2f}{item['unit']}",
                                    "Detail": item["message"],
                                }
                                for item in breaches
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.success("No configured risk limits breached.")
                for warning in report.get("warnings") or []:
                    st.warning(warning)

                st.subheader("Concentration & exposure")
                exp_left, exp_right = st.columns(2)
                exposures = report.get("exposures") or {}
                for dim, column in (
                    ("sector", exp_left),
                    ("currency", exp_right),
                ):
                    rows = exposures.get(dim) or []
                    if not rows:
                        continue
                    df_exp = pd.DataFrame(rows).rename(
                        columns={"group": dim.title(), "pct": "Weight %"}
                    )
                    fig = px.bar(
                        df_exp,
                        x="Weight %",
                        y=dim.title(),
                        orientation="h",
                        title=f"{dim.title()} exposure (% of net worth)",
                        text="Weight %",
                    )
                    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig.update_layout(height=280, margin=dict(l=0, r=20, t=40, b=0))
                    column.plotly_chart(fig, use_container_width=True)
                with st.expander("Country & asset-type exposure"):
                    for dim in ("country", "asset_type"):
                        rows = exposures.get(dim) or []
                        if rows:
                            st.markdown(f"**{dim.replace('_', ' ').title()}**")
                            st.dataframe(
                                pd.DataFrame(rows).rename(
                                    columns={"group": "Group", "pct": "Weight %"}
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                if conc.get("positions"):
                    with st.expander("Position weights"):
                        st.dataframe(
                            pd.DataFrame(conc["positions"]).rename(
                                columns={
                                    "ticker": "Ticker",
                                    "value_cad": "Value (CAD)",
                                    "weight_pct": "Weight %",
                                    "invested_weight_pct": "Invested weight %",
                                }
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

                st.subheader("Correlation & hidden concentration")
                corr = report.get("correlation") or {}
                if corr.get("available"):
                    matrix = corr.get("matrix")
                    if matrix is not None and not matrix.empty:
                        heat = px.imshow(
                            matrix,
                            text_auto=".2f",
                            color_continuous_scale="RdBu_r",
                            zmin=-1,
                            zmax=1,
                            aspect="auto",
                            title=(
                                "Daily-return correlation "
                                f"({corr.get('observations', 0)} trading days)"
                            ),
                        )
                        heat.update_layout(height=420)
                        st.plotly_chart(heat, use_container_width=True)
                    clusters = corr.get("clusters") or []
                    if clusters:
                        st.warning(
                            "Hidden concentration: correlated holdings may move "
                            "together even when sectors look diversified."
                        )
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Cluster": ", ".join(
                                            cluster.get("tickers") or []
                                        ),
                                        "Combined weight %": cluster.get(
                                            "combined_weight_pct", 0.0
                                        ),
                                        "Avg correlation": cluster.get(
                                            "avg_correlation", 0.0
                                        ),
                                    }
                                    for cluster in clusters
                                ]
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                else:
                    st.info(
                        "Correlation unavailable: "
                        f"{corr.get('reason') or 'insufficient overlapping history'}"
                    )

                st.subheader("Market sensitivity & stress tests")
                beta = report.get("beta") or {}
                var = report.get("risk") or {}
                market = next(
                    (
                        row
                        for row in report.get("stress_tests") or []
                        if row.get("key") == "market_minus_10"
                    ),
                    None,
                )
                s1, s2, s3, s4, s5 = st.columns(5)
                if beta.get("available") and beta.get("portfolio") is not None:
                    s1.metric(
                        f"Beta vs {beta.get('benchmark', 'benchmark')}",
                        f"{beta['portfolio']:.2f}",
                        (
                            "estimated"
                            if beta.get("estimated")
                            else "regression"
                        ),
                    )
                else:
                    s1.metric("Portfolio beta", "N/A")
                s2.metric(
                    "Est. move on market -10%",
                    f"${market['pnl_cad']:,.2f}" if market else "N/A",
                    f"{market['pnl_pct']:+.2f}%" if market else None,
                )
                if var.get("available"):
                    s3.metric(
                        "VaR 95% (daily)",
                        f"{var['var_95_pct']:.2f}%",
                        f"loss ${var['var_95_cad']:,.2f}",
                        delta_color="inverse",
                    )
                    s4.metric(
                        "CVaR 95% (daily)",
                        f"{var['cvar_95_pct']:.2f}%",
                        f"loss ${var['cvar_95_cad']:,.2f}",
                        delta_color="inverse",
                    )
                    s5.metric(
                        "VaR / CVaR coverage",
                        f"{var.get('coverage_pct', 0.0):.1f}%",
                        f"{var.get('observations', 0)} days",
                    )
                else:
                    s3.metric("VaR 95% (daily)", "N/A")
                    s4.metric("CVaR 95% (daily)", "N/A")
                    s5.metric("VaR coverage", "N/A")
                if var.get("available"):
                    st.caption(
                        "Historical-simulation VaR/CVaR use actual net-worth "
                        f"weights and {var.get('observations', 0)} aligned daily "
                        f"returns ({var.get('coverage_pct', 0.0):.1f}% of net worth "
                        "covered by price history)."
                    )
                else:
                    st.info(
                        "VaR/CVaR unavailable: "
                        f"{var.get('reason') or 'insufficient history'}"
                    )
                stress_rows = report.get("stress_tests") or []
                if stress_rows:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Scenario": row.get("label", ""),
                                    "Type": str(row.get("type", "")).title(),
                                    "P&L (CAD)": row.get("pnl_cad", 0.0),
                                    "% net worth": row.get("pnl_pct", 0.0),
                                    "Assumptions": row.get("assumptions", ""),
                                }
                                for row in stress_rows
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "Stress figures are estimates with stated assumptions, "
                        "not forecasts or guarantees."
                    )
    except Exception as e:
        st.warning(f"Risk Limits error: {e}")

with tabs[5]:
    st.header("Allocation Over Time")
    try:
        items_df = pd.read_sql(
            text("""
            SELECT ps.run_date, psi.ticker, psi.value_cad
            FROM portfolio_snapshot_items psi
            JOIN portfolio_snapshots ps ON ps.id = psi.snapshot_id
            ORDER BY ps.run_date
        """),
            engine,
        )
        if not items_df.empty:
            items_df = items_df.copy()
            items_df["run_date"] = to_iso_dates(items_df["run_date"])
            pivot = (
                items_df.pivot_table(
                    index="run_date",
                    columns="ticker",
                    values="value_cad",
                    aggfunc="sum",
                )
                .fillna(0)
                .sort_index()
            )
            allocation_dates = [str(item) for item in pivot.index]
            fig = px.area(pivot, title="Allocation Over Time (CAD)")
            fig.update_xaxes(
                **date_category_axis(
                    allocation_dates, max_ticks=8, title="Snapshot date"
                )
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No allocation history")
    except Exception as e:
        st.warning(f"Allocation error: {e}")

with tabs[6]:
    st.header(f"Conviction Scores - {selected_date_str}")
    try:
        day_df = pd.read_sql(
            text("""
            SELECT ts.ticker, ts.composite, ts.sentiment, ts.technical, ts.ml_pred, ts.analyst,
                   ts.anomaly_flag, ts.price, ts.day_change_pct, ts.portfolio_weight, ts.recommendation
            FROM ticker_scores ts
            JOIN brief_runs br ON br.id = ts.run_id
            WHERE br.run_date = :d
            ORDER BY ts.composite DESC
        """),
            engine,
            params={"d": selected_date_str},
        )
        if not day_df.empty:
            fig = px.bar(
                day_df,
                x="ticker",
                y="composite",
                color="composite",
                color_continuous_scale=["red", "yellow", "green"],
                title="Composite Scores",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(day_df)
        else:
            st.info("No scores for selected date")
    except Exception as e:
        st.warning(f"Conviction data error: {e}")

with tabs[7]:
    st.header(f"Trade Plans — {selected_date_str}")
    plans_df = pd.DataFrame()
    plans_error = ""
    try:
        plans_df = pd.read_sql(
            text(
                "SELECT * FROM trade_plans WHERE run_date = :d "
                "ORDER BY rank, ticker"
            ),
            engine,
            params={"d": selected_date_str},
        )
    except Exception as e:
        plans_error = str(e)

    if plans_error:
        st.info(
            f"Trade-plan data unavailable: {plans_error}. Run "
            "`sql/supabase_brief.sql` to create the `trade_plans` table."
        )
    elif plans_df.empty:
        st.info(
            f"No trade plans saved for {selected_date_str}. Plans are persisted "
            "by `python main.py brief --persist` (and the nightly workflow)."
        )
    else:
        def _as_list(value):
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                if not value.strip():
                    return []
                try:
                    parsed = json.loads(value)
                except Exception:
                    return [value]
                if isinstance(parsed, list):
                    return parsed
                return [str(parsed)]
            if value is None:
                return []
            try:
                if pd.isna(value):
                    return []
            except (TypeError, ValueError):
                pass
            return [str(value)]

        def _num(value):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if pd.isna(number):
                return None
            return number

        def _fmt(value, digits=2):
            number = _num(value)
            if number is None:
                return "—"
            return f"{number:,.{digits}f}"

        actions = plans_df["action"].fillna("").astype(str).str.lower()
        buy_like = int(actions.isin(["buy", "add"]).sum())
        trim_like = int(actions.isin(["trim", "avoid"]).sum())
        sized = pd.to_numeric(
            plans_df.get("suggested_value_cad", pd.Series(dtype=float)),
            errors="coerce",
        ).fillna(0).sum()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Plans", len(plans_df))
        c2.metric("Buy / Add", buy_like)
        c3.metric("Trim / Avoid", trim_like)
        c4.metric("Suggested Size", f"${sized:,.0f} CAD")
        st.caption(
            "Top action plans generated from the selected day's brief. "
            "Deterministic levels and position sizing — not financial advice."
        )

        rows = []
        for _, row in plans_df.iterrows():
            warnings = _as_list(row.get("warnings"))
            currency = str(row.get("currency") or "")
            price = _fmt(row.get("price"))
            rows.append(
                {
                    "Ticker": row.get("ticker"),
                    "Action": row.get("action"),
                    "Price": f"{price} {currency}".strip(),
                    "Entry Zone": (
                        f"{_fmt(row.get('entry_low'))} – {_fmt(row.get('entry_high'))}"
                    ),
                    "Stop": _fmt(row.get("stop")),
                    "Targets": (
                        f"{_fmt(row.get('target_1'))} / {_fmt(row.get('target_2'))}"
                    ),
                    "Shares": int(_num(row.get("suggested_shares")) or 0),
                    "Size (CAD)": _num(row.get("suggested_value_cad")) or 0.0,
                    "Risk (CAD)": _num(row.get("risk_cad")) or 0.0,
                    "R:R": _fmt(row.get("rr")),
                    "Accepted": "Yes" if bool(row.get("accepted")) else "No",
                    "Warnings": "; ".join(str(w) for w in warnings),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Plan details")
        for _, row in plans_df.iterrows():
            warnings = _as_list(row.get("warnings"))
            notes = _as_list(row.get("notes"))
            currency = str(row.get("currency") or "")
            with st.expander(
                f"{row.get('ticker')} — {row.get('action') or '—'} · "
                f"entry {_fmt(row.get('entry_low'))}–{_fmt(row.get('entry_high'))} · "
                f"stop {_fmt(row.get('stop'))} · "
                f"targets {_fmt(row.get('target_1'))} / {_fmt(row.get('target_2'))}",
                expanded=False,
            ):
                st.markdown(
                    f"**Entry zone:** {_fmt(row.get('entry_low'))} – "
                    f"{_fmt(row.get('entry_high'))} {currency}  \n"
                    f"**Stop:** {_fmt(row.get('stop'))} {currency} "
                    f"({row.get('stop_basis') or 'n/a'})  \n"
                    f"**Targets:** {_fmt(row.get('target_1'))} / "
                    f"{_fmt(row.get('target_2'))} {currency} "
                    f"({row.get('target_basis') or 'n/a'})  \n"
                    f"**Risk/share:** {_fmt(row.get('risk_per_share'))} {currency} · "
                    f"**R:R:** {_fmt(row.get('rr'))}:1 · "
                    f"**Accepted:** {'yes' if bool(row.get('accepted')) else 'no'}"
                )
                st.markdown(
                    f"**Suggested trade:** "
                    f"{int(_num(row.get('suggested_shares')) or 0)} shares "
                    f"(${_fmt(row.get('suggested_value_cad'))} CAD; "
                    f"risk ${_fmt(row.get('risk_cad'))} CAD, "
                    f"budget ${_fmt(row.get('risk_budget_cad'))} CAD)  \n"
                    f"**Current position:** {_fmt(row.get('current_shares'))} shares / "
                    f"${_fmt(row.get('current_value_cad'))} CAD "
                    f"({_fmt(row.get('current_weight_pct'))}% of net worth)  \n"
                    f"**Sector:** {row.get('sector') or 'unknown'}"
                    + (
                        f" ({_fmt(row.get('sector_exposure_pct'))}% exposure)"
                        if _num(row.get("sector_exposure_pct")) is not None
                        else ""
                    )
                )
                conviction = _num(row.get("conviction"))
                if conviction is not None:
                    st.markdown(f"**Conviction:** {conviction:+.1f}")
                if row.get("earnings_date"):
                    earnings = str(row.get("earnings_date"))[:10]
                    days = _num(row.get("earnings_in_days"))
                    if days is not None:
                        earnings += f" (in {int(days)}d)"
                    st.markdown(f"**Earnings:** {earnings}")
                if row.get("reason"):
                    st.markdown(f"**Reason:** {row.get('reason')}")
                if row.get("invalidation"):
                    st.markdown(f"**Invalidation:** {row.get('invalidation')}")
                if row.get("tax_note"):
                    st.markdown(f"**Tax note:** {row.get('tax_note')}")
                if row.get("data_warning"):
                    st.warning(str(row.get("data_warning")))
                for warning in warnings:
                    st.warning(str(warning))
                for note in notes:
                    st.caption(f"· {note}")

with tabs[8]:
    st.header("Top Buys — Multi-Factor Screen")
    try:
        runs_df = pd.read_sql(
            text("""
            SELECT id, run_date, generated_at, universe, pick_limit, picks_count, narrative
            FROM top_buys_runs
            ORDER BY run_date DESC
        """),
            engine,
        )
        if runs_df.empty:
            st.info(
                "No top-buys screens found. Run `python main.py top-buys --persist` "
                "(or the nightly workflow) first."
            )
        else:
            dates_tb = runs_df["run_date"].astype(str).str[:10]
            match = runs_df[dates_tb == selected_date_str]
            row = match.iloc[0] if not match.empty else runs_df.iloc[0]
            if match.empty:
                st.caption(
                    f"No screen saved for {selected_date_str} — showing the latest "
                    f"({str(row['run_date'])[:10]})."
                )

            picks_df = pd.read_sql(
                text("""
                SELECT * FROM top_buys_picks
                WHERE run_id = :rid
                ORDER BY rank
            """),
                engine,
                params={"rid": int(row["id"])},
            )

            st.caption(
                f"{row['universe'] or 'screen'} · {len(picks_df)} picks · "
                f"generated {str(row['generated_at'])[:16]}"
            )

            if picks_df.empty:
                st.info("This run has no picks.")
            else:
                avg_score = picks_df["score"].fillna(0).mean()
                avg_upside = picks_df["upside"].fillna(0).mean() * 100
                strong = (
                    picks_df["verdict"]
                    .fillna("")
                    .str.lower()
                    .str.contains("strong")
                    .sum()
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Picks", len(picks_df))
                c2.metric("Avg Score", f"{avg_score:.0f}/100")
                c3.metric("Avg Upside", f"{avg_upside:+.1f}%")
                c4.metric("Strong Buy", int(strong))

                fig = px.bar(
                    picks_df.sort_values("score"),
                    x="score",
                    y="symbol",
                    orientation="h",
                    color="score",
                    color_continuous_scale=["red", "yellow", "green"],
                    range_color=[0, 100],
                    title="Multi-Factor Score (0–100)",
                    hover_data=["verdict", "upside", "sector"],
                )
                st.plotly_chart(fig, use_container_width=True)

                show = picks_df.rename(
                    columns={
                        "rank": "#",
                        "symbol": "Ticker",
                        "company": "Company",
                        "sector": "Sector",
                        "price": "Price",
                        "target": "Target",
                        "upside": "Upside",
                        "score": "Score",
                        "verdict": "Verdict",
                        "analyst_score": "Analyst",
                        "quality_score": "Quality",
                        "valuation_score": "Valuation",
                        "growth_score": "Growth",
                        "momentum_score": "Momentum",
                        "underrated_score": "Underrated",
                        "data_coverage": "Coverage",
                        "risk_penalty": "Risk Penalty",
                    }
                )
                show["Upside"] = (show["Upside"].fillna(0) * 100).round(1)
                cols = [
                    "#",
                    "Ticker",
                    "Company",
                    "Sector",
                    "Price",
                    "Target",
                    "Upside",
                    "Score",
                    "Verdict",
                    "Analyst",
                    "Quality",
                    "Valuation",
                    "Growth",
                    "Momentum",
                    "Underrated",
                    "Coverage",
                    "Risk Penalty",
                ]
                st.dataframe(
                    show[[c for c in cols if c in show.columns]],
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("Why each name ranked (score drivers & risks)"):
                    for _, p in picks_df.iterrows():
                        tags = p.get("tags") or []
                        reasons = p.get("score_reasons") or []
                        risks = p.get("risk_flags") or []
                        st.markdown(
                            f"**{p['symbol']}** — {p.get('score', 0):.0f}/100 · "
                            f"{p.get('verdict') or ''}"
                            + (f" · _{', '.join(map(str, tags))}_" if tags else "")
                        )
                        for reason in reasons:
                            st.markdown(f"- {reason}")
                        if risks:
                            st.markdown(
                                "**Risk flags:** "
                                + ", ".join(html_escape.escape(str(r)) for r in risks)
                            )

                narrative = row.get("narrative")
                if isinstance(narrative, str) and narrative.strip():
                    with st.expander("AI Investment Case & Risks", expanded=False):
                        st.markdown(narrative)
    except Exception as e:
        st.info(
            f"Top-buys data unavailable: {e}. Run `sql/supabase_brief.sql` to create "
            "the `top_buys_runs` / `top_buys_picks` tables."
        )

with tabs[9]:
    st.header("Stock Status — Market Leaders")
    try:
        runs_df = pd.read_sql(
            text("""
            SELECT id, run_date, generated_at, universe, sort,
                   us_count, ca_count, total_count, groups
            FROM stock_status_runs
            ORDER BY run_date DESC
        """),
            engine,
        )
        if runs_df.empty:
            st.info(
                "No stock-status snapshots found. Run "
                "`python main.py stock-status --persist` (or the nightly workflow) first."
            )
        else:
            dates_ss = runs_df["run_date"].astype(str).str[:10]
            match = runs_df[dates_ss == selected_date_str]
            row = match.iloc[0] if not match.empty else runs_df.iloc[0]
            if match.empty:
                st.caption(
                    f"No snapshot saved for {selected_date_str} — showing the latest "
                    f"({str(row['run_date'])[:10]})."
                )

            rows_df = pd.read_sql(
                text("""
                SELECT * FROM stock_status_rows
                WHERE run_id = :rid
                ORDER BY group_name, rank
            """),
                engine,
                params={"rid": int(row["id"])},
            )

            st.caption(
                f"{row['universe'] or 'market leaders'} · {len(rows_df)} names · "
                f"generated {str(row['generated_at'])[:16]}"
            )

            if rows_df.empty:
                st.info("This run has no rows.")
            else:
                ath = rows_df["from_ath_pct"].dropna()
                upside = rows_df["upside_pct"].dropna()
                strong = (
                    rows_df["consensus"]
                    .fillna("")
                    .str.lower()
                    .str.contains("strong")
                    .sum()
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Names", len(rows_df))
                c2.metric("Avg From ATH", f"{ath.mean():+.1f}%" if len(ath) else "—")
                c3.metric(
                    "Avg Upside", f"{upside.mean():+.1f}%" if len(upside) else "—"
                )
                c4.metric("Strong Buy", int(strong))

                groups = [g for g in rows_df["group_name"].dropna().unique().tolist()]
                choice = "All"
                if len(groups) > 1:
                    choice = st.selectbox("Group", ["All", *groups])
                view = (
                    rows_df
                    if choice == "All"
                    else rows_df[rows_df["group_name"] == choice]
                )

                fig = px.bar(
                    view.sort_values("from_ath_pct", ascending=False),
                    x="from_ath_pct",
                    y="symbol",
                    orientation="h",
                    color="from_ath_pct",
                    color_continuous_scale=["red", "yellow", "green"],
                    title="Distance From All-Time High (%)",
                    hover_data=["company", "consensus", "upside_pct", "market_cap"],
                )
                st.plotly_chart(fig, use_container_width=True)

                show = view.rename(
                    columns={
                        "group_name": "Group",
                        "rank": "#",
                        "symbol": "Ticker",
                        "company": "Company",
                        "currency": "Cur",
                        "price": "Price",
                        "day_pct": "Day %",
                        "market_cap": "Mkt Cap",
                        "pe": "P/E",
                        "fwd_pe": "Fwd P/E",
                        "div_yield": "Div %",
                        "from_ath_pct": "From ATH",
                        "target": "Target",
                        "upside_pct": "Upside",
                        "consensus": "Consensus",
                        "total_analysts": "Analysts",
                    }
                )
                cols = [
                    "Group",
                    "#",
                    "Ticker",
                    "Company",
                    "Cur",
                    "Price",
                    "Day %",
                    "Mkt Cap",
                    "P/E",
                    "Fwd P/E",
                    "Div %",
                    "From ATH",
                    "Target",
                    "Upside",
                    "Consensus",
                    "Analysts",
                ]
                st.dataframe(
                    show[[c for c in cols if c in show.columns]],
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("Analyst breakdown & all-time high"):
                    for _, p in view.iterrows():
                        target = p.get("target")
                        ath_price = p.get("ath")
                        target_txt = (
                            f"${float(target):,.2f}" if pd.notna(target) else "—"
                        )
                        ath_txt = (
                            f"${float(ath_price):,.2f}" if pd.notna(ath_price) else "—"
                        )
                        st.markdown(
                            f"**{p['symbol']}** — {p.get('consensus') or 'N/A'} · "
                            f"{int(p.get('total_analysts') or 0)} analysts · "
                            f"target {target_txt}"
                        )
                        st.markdown(
                            "Strong Buy "
                            f"{int(p.get('strong_buy') or 0)} · Buy "
                            f"{int(p.get('buy') or 0)} · Hold "
                            f"{int(p.get('hold') or 0)} · Sell "
                            f"{int(p.get('sell') or 0)} · Strong Sell "
                            f"{int(p.get('strong_sell') or 0)} · ATH "
                            f"{ath_txt} ({p.get('ath_date') or '—'})"
                        )
    except Exception as e:
        st.info(
            f"Stock-status data unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `stock_status_runs` / `stock_status_rows` tables."
        )

with tabs[10]:
    st.header("Ticker Deep Dive")
    try:
        day_df = pd.read_sql(
            text("""
            SELECT DISTINCT ts.ticker FROM ticker_scores ts
            JOIN brief_runs br ON br.id = ts.run_id
            ORDER BY ts.ticker
        """),
            engine,
        )
        if not day_df.empty:
            ticker = st.selectbox("Select Ticker", day_df["ticker"].tolist())
            hist_df = pd.read_sql(
                text("""
                SELECT br.run_date, ts.composite, ts.sentiment, ts.technical, ts.ml_pred, ts.analyst
                FROM ticker_scores ts
                JOIN brief_runs br ON br.id = ts.run_id
                WHERE ts.ticker = :t
                ORDER BY br.run_date
            """),
                engine,
                params={"t": ticker},
            )
            if not hist_df.empty:
                fig = go.Figure()
                for col in [
                    "composite",
                    "sentiment",
                    "technical",
                    "ml_pred",
                    "analyst",
                ]:
                    fig.add_trace(
                        go.Scatter(
                            x=hist_df["run_date"],
                            y=hist_df[col],
                            name=col,
                            mode="lines+markers",
                        )
                    )
                fig.update_layout(title=f"{ticker} Score History", height=400)
                st.plotly_chart(fig, use_container_width=True)
            bars = pd.read_sql(
                text(
                    "SELECT * FROM price_bars_daily WHERE ticker = :t ORDER BY date DESC LIMIT 90"
                ),
                engine,
                params={"t": ticker},
            )
            if not bars.empty:
                bars = bars.sort_values("date")
                fig = go.Figure(
                    data=[
                        go.Candlestick(
                            x=bars["date"],
                            open=bars["open"],
                            high=bars["high"],
                            low=bars["low"],
                            close=bars["close"],
                        )
                    ]
                )
                fig.update_layout(title=f"{ticker} Price Chart (90 days)", height=400)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No tickers available")
    except Exception as e:
        st.warning(f"Deep dive error: {e}")

with tabs[11]:
    st.header("Transactions")
    try:
        tx_accounts = pd.read_sql(
            text("SELECT DISTINCT account FROM ledger_transactions ORDER BY account"),
            engine,
        )["account"].tolist()
        tx_filters = st.columns([1, 1, 2])
        tx_account = tx_filters[0].selectbox(
            "Account", ["All", *tx_accounts], key="tx_account"
        )
        tx_tickers = pd.read_sql(
            text(
                "SELECT DISTINCT ticker FROM ledger_transactions "
                "WHERE ticker IS NOT NULL ORDER BY ticker"
            ),
            engine,
        )["ticker"].tolist()
        tx_ticker = tx_filters[1].selectbox(
            "Ticker", ["All", *tx_tickers], key="tx_ticker"
        )
        tx_limit = tx_filters[2].slider(
            "Rows", min_value=50, max_value=1000, value=250, step=50, key="tx_limit"
        )

        clauses = ["trade_date <= :d"]
        params: dict = {"d": selected_date_str, "limit": tx_limit}
        if tx_account != "All":
            clauses.append("account = :account")
            params["account"] = tx_account
        if tx_ticker != "All":
            clauses.append("ticker = :ticker")
            params["ticker"] = tx_ticker

        tx_df = pd.read_sql(
            text(
                "SELECT trade_date, account, type, ticker, quantity, price, fee, "
                "cash_delta, currency, fx_rate, note "
                f"FROM ledger_transactions WHERE {' AND '.join(clauses)} "
                "ORDER BY trade_date DESC, ledger_id DESC LIMIT :limit"
            ),
            engine,
            params=params,
        )
        if tx_df.empty:
            st.info("No ledger transactions mirrored yet.")
        else:
            st.caption(f"{len(tx_df)} transaction(s) on or before {selected_date_str}")
            st.dataframe(
                tx_df.rename(
                    columns={
                        "trade_date": "Date",
                        "account": "Account",
                        "type": "Type",
                        "ticker": "Ticker",
                        "quantity": "Qty",
                        "price": "Price",
                        "fee": "Fee",
                        "cash_delta": "Cash Δ",
                        "currency": "Ccy",
                        "fx_rate": "FX",
                        "note": "Note",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
    except Exception as e:
        st.info(
            f"Ledger transactions unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `ledger_transactions` table."
        )

with tabs[12]:
    st.header("Tax Lots")
    try:
        lot_accounts = pd.read_sql(
            text("SELECT DISTINCT account FROM ledger_lots ORDER BY account"),
            engine,
        )["account"].tolist()
        lot_filters = st.columns([1, 1, 1])
        lot_account = lot_filters[0].selectbox(
            "Account", ["All", *lot_accounts], key="lot_account"
        )
        lot_tickers = pd.read_sql(
            text("SELECT DISTINCT ticker FROM ledger_lots ORDER BY ticker"),
            engine,
        )["ticker"].tolist()
        lot_ticker = lot_filters[1].selectbox(
            "Ticker", ["All", *lot_tickers], key="lot_ticker"
        )
        include_closed = lot_filters[2].checkbox(
            "Include fully closed lots", value=False, key="lot_closed"
        )

        clauses = []
        params = {}
        if lot_account != "All":
            clauses.append("account = :account")
            params["account"] = lot_account
        if lot_ticker != "All":
            clauses.append("ticker = :ticker")
            params["ticker"] = lot_ticker
        if not include_closed:
            clauses.append("remaining_quantity > 0")
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""

        lots_df = pd.read_sql(
            text(
                "SELECT account, ticker, acquired_date, original_quantity, "
                "remaining_quantity, cost_per_share, cost_currency, "
                "remaining_cost_basis, remaining_cost_basis_cad, source, "
                "is_estimated, closed_at "
                f"FROM ledger_lots {where}"
                "ORDER BY account, ticker, acquired_date"
            ),
            engine,
            params=params,
        )
        if lots_df.empty:
            st.info("No lots mirrored yet.")
        else:
            open_basis = lots_df.loc[
                lots_df["remaining_quantity"] > 0, "remaining_cost_basis_cad"
            ].sum()
            st.metric("Open cost basis (CAD)", f"${open_basis:,.2f}")
            st.dataframe(
                lots_df.rename(
                    columns={
                        "account": "Account",
                        "ticker": "Ticker",
                        "acquired_date": "Acquired",
                        "original_quantity": "Original Qty",
                        "remaining_quantity": "Remaining Qty",
                        "cost_per_share": "Cost/Share",
                        "cost_currency": "Ccy",
                        "remaining_cost_basis": "Cost Basis",
                        "remaining_cost_basis_cad": "Cost Basis (CAD)",
                        "source": "Source",
                        "is_estimated": "Estimated",
                        "closed_at": "Closed",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
    except Exception as e:
        st.info(
            f"Tax lots unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `ledger_lots` table."
        )

with tabs[13]:
    st.header("Track Record — Prediction Progress")
    st.caption(
        "Two states are kept separate: **in progress** predictions have not "
        "reached their exit bar and have no return yet; **matured** predictions "
        "have a fixed entry/exit bar and carry the hit-rate and calibration "
        "diagnostics. Hit rate counts directional calls only; a neutral "
        "(no-call) row is never counted as a miss."
    )

    def _pct(value, digits: int = 1) -> str:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):.{digits}f}%"

    def _signed_pct(value, digits: int = 2) -> str:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):+.{digits}f}%"

    def _num(value, digits: int = 3) -> str:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):+.{digits}f}"

    try:
        filter_cols = st.columns([1.2, 1, 1.3, 1, 1.1, 1.1])
        history_options = [
            "All history",
            "Last 30 days",
            "Last 90 days",
            "Last 180 days",
            "Last 365 days",
            "Custom",
        ]
        tr_window = filter_cols[0].selectbox(
            "History window",
            history_options,
            index=0,
            key="tr_window",
            help=(
                "All history ensures 30-day horizons have room to mature. "
                "Pending rows are always shown if their run_date is in range."
            ),
        )
        if tr_window == "Custom":
            custom_since = st.date_input(
                "Signals since",
                value=(pd.Timestamp.today() - pd.Timedelta(days=180)).date(),
                key="tr_since",
            )
            tr_since = custom_since
        elif tr_window == "All history":
            tr_since = pd.Timestamp("1970-01-01").date()
        else:
            days_by_window = {
                "Last 30 days": 30,
                "Last 90 days": 90,
                "Last 180 days": 180,
                "Last 365 days": 365,
            }
            tr_since = (
                pd.Timestamp.today() - pd.Timedelta(days=days_by_window[tr_window])
            ).date()

        base_columns = (
            "run_date, ticker, action, composite, horizon_days, "
            "entry_date, exit_date, entry_price, exit_price, return_pct, "
            "benchmark_return_pct, excess_return_pct, "
            "max_adverse_excursion_pct, hit, benchmark, status, bars_elapsed"
        )
        try:
            outcomes_df = pd.read_sql(
                text(
                    f"SELECT {base_columns}, predictor, score, probability_up, "
                    "tier, model_id, direction FROM signal_outcomes "
                    "WHERE run_date >= :d ORDER BY run_date"
                ),
                engine,
                params={"d": str(tr_since)},
            )
        except Exception:
            # Remote databases that have not applied m005 only carry the
            # composite dimension. Serve those rows honestly as composite.
            outcomes_df = pd.read_sql(
                text(
                    f"SELECT {base_columns} FROM signal_outcomes "
                    "WHERE run_date >= :d ORDER BY run_date"
                ),
                engine,
                params={"d": str(tr_since)},
            )
            outcomes_df["predictor"] = "composite"
            outcomes_df["tier"] = "composite"
            outcomes_df["score"] = outcomes_df["composite"]
            outcomes_df["probability_up"] = None
            outcomes_df["model_id"] = None
            outcomes_df["direction"] = None

        if outcomes_df.empty:
            st.info(
                "No outcomes stored yet. Run `python main.py track-record --persist` "
                "or the nightly brief with `--evaluate`."
            )
        else:
            if "status" not in outcomes_df.columns:
                outcomes_df["status"] = "complete"
            outcomes_df["status"] = outcomes_df["status"].fillna("complete").astype(str)
            if "direction" not in outcomes_df.columns:
                outcomes_df["direction"] = None
            outcomes_df["action_label"] = (
                outcomes_df["action"].fillna("(none)").astype(str)
            )
            outcomes_df["predictor_label"] = (
                outcomes_df["predictor"].fillna("composite").astype(str)
            )
            outcomes_df["tier_label"] = (
                outcomes_df["tier"].fillna("composite").astype(str)
            )

            horizons = sorted(
                int(h) for h in outcomes_df["horizon_days"].dropna().unique()
            )
            selected_h = filter_cols[1].multiselect(
                "Horizons (trading days)", horizons, default=horizons, key="tr_h"
            )
            predictors = sorted(outcomes_df["predictor_label"].unique())
            selected_p = filter_cols[2].multiselect(
                "Predictors", predictors, default=predictors, key="tr_p"
            )
            tiers = sorted(outcomes_df["tier_label"].unique())
            # Stale rows are still imported and scored, but they are not an
            # actionable snapshot: hide them by default and say so.
            default_tiers = [t for t in tiers if t != "stale"] or tiers
            selected_t = filter_cols[3].multiselect(
                "Tiers", tiers, default=default_tiers, key="tr_t"
            )
            actions = sorted(outcomes_df["action_label"].unique())
            selected_a = filter_cols[4].multiselect(
                "Actions", actions, default=actions, key="tr_a"
            )
            show_stale = "stale" in selected_t

            stale_count = int((outcomes_df["tier_label"] == "stale").sum())
            if stale_count and not show_stale:
                st.caption(
                    f"{stale_count} stale prediction rows are hidden (their bar "
                    "lagged the expected session). Select the stale tier to "
                    "inspect them."
                )

            filtered = outcomes_df[
                outcomes_df["horizon_days"].isin(selected_h)
                & outcomes_df["action_label"].isin(selected_a)
                & outcomes_df["predictor_label"].isin(selected_p)
                & outcomes_df["tier_label"].isin(selected_t)
            ].copy()
            outcomes = outcomes_from_records(filtered.to_dict("records"))

            if not outcomes:
                st.info("No prediction outcomes match the selected filters.")
            else:
                summary = progress_summary(outcomes, horizons=selected_h or horizons)
                overall = summary["overall"]

                if "research" in set(filtered["tier_label"]):
                    st.warning(
                        "Research tier: these predictions are unvalidated "
                        "(`validated_edge = false`). Treat hit rates and "
                        "excess returns as diagnostics, not as an edge or a "
                        "promotion signal."
                    )
                if "stale" in set(filtered["tier_label"]):
                    st.warning(
                        "Stale rows are included: their feature bar lagged the "
                        "expected session. Inspect them before relying on them."
                    )

                kpi_cols = st.columns(6)
                kpi_cols[0].metric("Predictions tracked", overall["total"])
                kpi_cols[1].metric(
                    "Matured",
                    overall["complete"],
                    help="Entry and exit bars both exist; return is fixed.",
                )
                kpi_cols[2].metric(
                    "In progress",
                    overall["pending"],
                    help="Waiting for entry and/or the exit bar. No return yet.",
                )
                kpi_cols[3].metric(
                    "Completion",
                    _pct(overall["completion_pct"]),
                    help="Share of tracked predictions that have matured.",
                )
                kpi_cols[4].metric(
                    "Hit rate (matured)",
                    _pct(overall["hit_rate"]),
                    help="Direction × excess return > 0 on matured directional "
                    "calls. Neutral no-calls are excluded.",
                )
                kpi_cols[5].metric(
                    "Directional coverage",
                    _pct(overall["directional_coverage_pct"]),
                    help="Share of matured rows that made a direction call "
                    "(+1 or -1); direction 0 is a no-call.",
                )
                if overall["total"]:
                    completion_fraction = min(
                        max((overall["completion_pct"] or 0.0) / 100.0, 0.0), 1.0
                    )
                    st.progress(completion_fraction)
                    extra = []
                    if overall["awaiting_entry"]:
                        extra.append(
                            f"{overall['awaiting_entry']} pending row(s) await "
                            "their entry bar"
                        )
                    if overall["mean_strategy_excess_pct"] is not None:
                        extra.append(
                            "matured mean strategy excess "
                            f"{_signed_pct(overall['mean_strategy_excess_pct'])}"
                        )
                    if overall["brier"] is not None:
                        extra.append(f"Brier {overall['brier']:.4f}")
                    if extra:
                        st.caption(" · ".join(extra))
                if (
                    overall["complete"]
                    and overall["directional_complete"] < MIN_DIRECTIONAL_OBSERVATIONS
                ):
                    st.caption(
                        f"⚠️ Only {overall['directional_complete']} matured "
                        "directional observation(s). Hit rate is anecdotal "
                        f"until at least {MIN_DIRECTIONAL_OBSERVATIONS} "
                        "directional rows mature."
                    )

                st.subheader("Progress by horizon")
                horizon_rows = summary["horizons"]
                if horizon_rows:
                    card_cols = st.columns(len(horizon_rows))
                    for col, row in zip(card_cols, horizon_rows):
                        with col:
                            st.markdown(f"**{row['label']} predictions**")
                            pct_value = row["completion_pct"]
                            st.progress(
                                0.0
                                if pct_value is None
                                else min(max(float(pct_value) / 100.0, 0.0), 1.0)
                            )
                            st.caption(
                                f"{row['complete']} matured · "
                                f"{row['pending']} in progress "
                                f"({_pct(pct_value)})"
                            )
                            if row["pending"]:
                                avg_progress = row["pending_avg_progress_pct"]
                                next_bars = row["next_bars_remaining"]
                                st.caption(
                                    "Pending avg progress "
                                    f"{_pct(avg_progress, 0)} · next matures "
                                    f"in {next_bars} bar(s)"
                                )
                            if row["awaiting_entry"]:
                                st.caption(
                                    f"{row['awaiting_entry']} awaiting entry bar"
                                )
                            st.metric("Hit rate", _pct(row["hit_rate"]))
                            st.caption(
                                "Directional coverage "
                                f"{_pct(row['directional_coverage_pct'])} · "
                                "strategy excess "
                                f"{_signed_pct(row['mean_strategy_excess_pct'])}"
                            )
                            if row["sample_warning"] and row["complete"]:
                                st.caption(
                                    "⚠️ Fewer than 30 matured directional "
                                    "observations for this horizon."
                                )

                    horizon_table = pd.DataFrame(
                        [
                            {
                                "Horizon": row["label"],
                                "Total": row["total"],
                                "Matured": row["complete"],
                                "In progress": row["pending"],
                                "Completion": _pct(row["completion_pct"]),
                                "Awaiting entry": row["awaiting_entry"],
                                "Hit rate": _pct(row["hit_rate"]),
                                "Directional cov.": _pct(
                                    row["directional_coverage_pct"]
                                ),
                                "Mean return": _signed_pct(row["mean_return_pct"]),
                                "Mean excess": _signed_pct(row["mean_excess_pct"]),
                                "Strategy excess": _signed_pct(
                                    row["mean_strategy_excess_pct"]
                                ),
                                "Mean MAE": _signed_pct(row["mean_mae_pct"]),
                                "Brier": (
                                    "—"
                                    if row["brier"] is None
                                    else f"{row['brier']:.4f}"
                                ),
                            }
                            for row in horizon_rows
                        ]
                    )
                    st.dataframe(
                        horizon_table, use_container_width=True, hide_index=True
                    )
                    st.caption(
                        "Strategy excess is direction × excess return, so it "
                        "is comparable across models that call different "
                        "amounts. MAE is the worst close within the horizon "
                        "window, not a realized loss."
                    )

                cohorts = summary["cohorts"]
                if cohorts:
                    st.subheader("Progress over time")
                    cohort_df = pd.DataFrame(cohorts)
                    plot_df = cohort_df.melt(
                        id_vars=["run_date", "total", "completion_pct"],
                        value_vars=["complete", "pending"],
                        var_name="State",
                        value_name="Predictions",
                    )
                    plot_df["State"] = plot_df["State"].map(
                        {"complete": "Matured", "pending": "In progress"}
                    )
                    fig = px.bar(
                        plot_df,
                        x="run_date",
                        y="Predictions",
                        color="State",
                        color_discrete_map={
                            "Matured": "#2ca02c",
                            "In progress": "#ff7f0e",
                        },
                        title="Prediction maturity by signal date",
                    )
                    fig.update_layout(
                        barmode="stack",
                        xaxis_title="Signal date",
                        yaxis_title="Predictions",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    latest_cohort = cohort_df.iloc[-1]
                    st.caption(
                        f"Latest signal date {latest_cohort['run_date']} · "
                        f"{int(latest_cohort['complete'])}/{int(latest_cohort['total'])} "
                        f"matured ({_pct(latest_cohort['completion_pct'])})"
                    )

                queue_rows = pending_queue(outcomes)
                if queue_rows:
                    st.subheader(f"In progress ({len(queue_rows)})")
                    st.caption(
                        "These horizons have not reached their exit bar yet and "
                        "have no realized return. Entry is the first bar after "
                        "the signal date; exit is a fixed trading-bar offset. "
                        "Each nightly sync refreshes progress and matures the "
                        "row when its exit bar arrives."
                    )
                    queue_df = pd.DataFrame(queue_rows)
                    queue_display = queue_df[
                        [
                            "run_date",
                            "ticker",
                            "horizon",
                            "predictor",
                            "tier",
                            "direction",
                            "probability_up",
                            "entry_date",
                            "entry_price",
                            "progress",
                            "progress_pct",
                            "bars_remaining",
                            "awaiting_entry",
                        ]
                    ].rename(
                        columns={
                            "run_date": "Signal date",
                            "ticker": "Ticker",
                            "horizon": "Horizon",
                            "predictor": "Predictor",
                            "tier": "Tier",
                            "direction": "Direction",
                            "probability_up": "P(up)",
                            "entry_date": "Entry date",
                            "entry_price": "Entry price",
                            "progress": "Bars",
                            "progress_pct": "Progress %",
                            "bars_remaining": "Bars left",
                            "awaiting_entry": "Awaiting entry",
                        }
                    )
                    st.dataframe(
                        queue_display,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Progress %": st.column_config.ProgressColumn(
                                "Progress %",
                                min_value=0,
                                max_value=100,
                                format="%.0f",
                            ),
                            "P(up)": st.column_config.NumberColumn(
                                "P(up)", format="%.3f"
                            ),
                        },
                    )

                st.subheader("Progress by predictor")
                predictor_rows = progress_breakdown(outcomes, "predictor")
                predictor_table = pd.DataFrame(
                    [
                        {
                            "Predictor": row["group"],
                            "Total": row["total"],
                            "Matured": row["complete"],
                            "In progress": row["pending"],
                            "Completion": _pct(row["completion_pct"]),
                            "Hit rate": _pct(row["hit_rate"]),
                            "Directional cov.": _pct(row["directional_coverage_pct"]),
                            "Mean excess": _signed_pct(row["mean_excess_pct"]),
                            "Strategy excess": _signed_pct(
                                row["mean_strategy_excess_pct"]
                            ),
                            "Daily IC": _num(row["daily_ic"]),
                            "IC": _num(row["ic"]),
                            "Brier": (
                                "—" if row["brier"] is None else f"{row['brier']:.4f}"
                            ),
                        }
                        for row in predictor_rows
                    ]
                )
                st.dataframe(predictor_table, use_container_width=True, hide_index=True)
                st.caption(
                    "Pending rows count toward Total and In progress only; they "
                    "never enter hit rate, coverage, IC or Brier. Pools across "
                    "horizons are shown here — read per-horizon cards above "
                    "before comparing predictors."
                )

                tier_rows = progress_breakdown(outcomes, "tier")
                with st.expander("Progress by tier"):
                    tier_table = pd.DataFrame(
                        [
                            {
                                "Tier": row["group"],
                                "Total": row["total"],
                                "Matured": row["complete"],
                                "In progress": row["pending"],
                                "Completion": _pct(row["completion_pct"]),
                                "Hit rate": _pct(row["hit_rate"]),
                                "Directional cov.": _pct(
                                    row["directional_coverage_pct"]
                                ),
                                "Strategy excess": _signed_pct(
                                    row["mean_strategy_excess_pct"]
                                ),
                                "Brier": (
                                    "—"
                                    if row["brier"] is None
                                    else f"{row['brier']:.4f}"
                                ),
                            }
                            for row in tier_rows
                        ]
                    )
                    st.dataframe(tier_table, use_container_width=True, hide_index=True)

                matured_df = filtered[filtered["status"] == "complete"].copy()
                matured_outcomes = [o for o in outcomes if o.is_complete]
                if matured_outcomes:
                    st.subheader("Matured diagnostics")
                    prob_outcomes = [
                        o
                        for o in matured_outcomes
                        if o.probability_up is not None and o.return_pct is not None
                    ]
                    if prob_outcomes:
                        overall_prob = probability_metrics(prob_outcomes)
                        p_cols = st.columns(4)
                        p_cols[0].metric(
                            "Probabilistic matured rows",
                            overall_prob["observations"],
                        )
                        p_cols[1].metric(
                            "Brier score",
                            (
                                "—"
                                if overall_prob["brier"] is None
                                else f"{overall_prob['brier']:.4f}"
                            ),
                            help="Mean squared error of P(up) vs. the realized "
                            "up/down outcome. 0.25 is a coin flip.",
                        )
                        p_cols[2].metric(
                            "Mean P(up)",
                            (
                                "—"
                                if overall_prob["mean_probability"] is None
                                else f"{overall_prob['mean_probability'] * 100:.1f}%"
                            ),
                        )
                        p_cols[3].metric(
                            "Realized up rate",
                            (
                                "—"
                                if overall_prob["observed_up_rate"] is None
                                else f"{overall_prob['observed_up_rate']:.1f}%"
                            ),
                        )
                        bins = [
                            b
                            for b in calibration_bins(prob_outcomes, n_bins=10)
                            if b["n"] >= 5
                        ]
                        if bins:
                            cal = pd.DataFrame(bins)
                            cal["Predicted"] = cal["mean_predicted"] * 100
                            plot = cal.melt(
                                id_vars=["bucket", "n"],
                                value_vars=["Predicted", "observed_up_rate"],
                                var_name="Series",
                                value_name="Percent",
                            )
                            plot["Series"] = plot["Series"].map(
                                {
                                    "Predicted": "Predicted P(up)",
                                    "observed_up_rate": "Realized up rate",
                                }
                            )
                            fig = px.line(
                                plot,
                                x="bucket",
                                y="Percent",
                                color="Series",
                                markers=True,
                                title=(
                                    "Calibration: predicted vs. realized up rate "
                                    "(matured only)"
                                ),
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            st.dataframe(
                                cal[
                                    [
                                        "bucket",
                                        "n",
                                        "mean_predicted",
                                        "observed_up_rate",
                                        "brier",
                                    ]
                                ].rename(
                                    columns={
                                        "bucket": "P(up) bucket",
                                        "n": "Obs",
                                        "mean_predicted": "Mean predicted",
                                        "observed_up_rate": "Realized up %",
                                        "brier": "Brier",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.caption(
                                "No probability bucket has 5 matured rows yet; "
                                "calibration needs more history."
                            )
                    else:
                        st.caption(
                            "No matured rows carry P(up); Brier and calibration "
                            "will appear after probabilistic predictions mature."
                        )

                    ic_rows = summarize_outcomes(
                        matured_outcomes, group_by="predictor_horizon"
                    )
                    if ic_rows:
                        with st.expander("Matured predictor × horizon detail"):
                            head_rows = [
                                {
                                    "Predictor": row["group"],
                                    "Matured": row["observations"],
                                    "Directional": row["directional_observations"],
                                    "Coverage": _pct(row["directional_coverage_pct"]),
                                    "Hit rate": _pct(row["hit_rate"]),
                                    "Mean excess": _pct(row["mean_excess_pct"]),
                                    "Strategy excess": _pct(
                                        row["mean_strategy_excess_pct"]
                                    ),
                                    "Daily IC": _num(row["daily_ic"]),
                                    "IC": _num(row["ic"]),
                                }
                                for row in ic_rows
                                if row["observations"] > 0
                            ]
                            st.dataframe(
                                pd.DataFrame(head_rows),
                                use_container_width=True,
                                hide_index=True,
                            )

                    score_df = matured_df.copy()
                    score_df["composite_score"] = score_df["score"].where(
                        score_df["score"].notna(), score_df["composite"]
                    )
                    decile_df = score_df.dropna(
                        subset=["composite_score", "return_pct"]
                    )
                    if len(decile_df) >= 10:
                        decile_df["Score decile"] = (
                            pd.qcut(
                                decile_df["composite_score"].rank(method="first"),
                                10,
                                labels=False,
                            )
                            + 1
                        )
                        dec_means = (
                            decile_df.groupby("Score decile")["return_pct"]
                            .mean()
                            .reset_index()
                        )
                        fig = px.bar(
                            dec_means,
                            x="Score decile",
                            y="return_pct",
                            color="return_pct",
                            color_continuous_scale=["red", "yellow", "green"],
                            title=(
                                "Forward return by score decile "
                                "(1 = lowest score, matured only)"
                            ),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    ranked = matured_df.dropna(subset=["excess_return_pct"])
                    if not ranked.empty:
                        display_cols = [
                            "run_date",
                            "ticker",
                            "action",
                            "horizon_days",
                            "return_pct",
                            "benchmark_return_pct",
                            "excess_return_pct",
                            "hit",
                        ]
                        with st.expander("Best and worst matured calls"):
                            st.markdown("**Best calls**")
                            st.dataframe(
                                ranked.nlargest(5, "excess_return_pct")[display_cols],
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.markdown("**Worst calls**")
                            st.dataframe(
                                ranked.nsmallest(5, "excess_return_pct")[display_cols],
                                use_container_width=True,
                                hide_index=True,
                            )

                with st.expander("Diagnostics"):
                    latest_signal = filtered["run_date"].max()
                    matured_dates = matured_df["exit_date"].dropna()
                    latest_exit = (
                        matured_dates.max() if not matured_dates.empty else None
                    )
                    model_ids = sorted(
                        str(m) for m in filtered["model_id"].dropna().unique()
                    )
                    st.write(
                        {
                            "rows_after_filters": len(filtered),
                            "latest_signal_date": str(latest_signal)[:10],
                            "latest_matured_exit_date": (
                                str(latest_exit)[:10]
                                if latest_exit is not None
                                else None
                            ),
                            "predictors": sorted(filtered["predictor_label"].unique()),
                            "tiers": sorted(filtered["tier_label"].unique()),
                            "model_ids": model_ids,
                            "history_window": tr_window,
                            "since": str(tr_since),
                        }
                    )
    except Exception as e:
        st.info(
            f"Track record unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `signal_outcomes` table, then run `python main.py "
            "track-record --persist`."
        )

with tabs[14]:
    st.header("Alerts — Intraday Monitor")
    st.caption(
        "Alert rules, recent firings and delivery status. The mute toggle "
        "writes only the `alert_settings` preference; history tables stay read-only."
    )

    settings_map: dict[str, str] = {}
    try:
        settings_df = pd.read_sql(
            text("SELECT key, value FROM alert_settings"),
            engine,
        )
        settings_map = {
            str(row["key"]): str(row["value"] or "")
            for _, row in settings_df.iterrows()
        }
    except Exception as e:
        st.caption(
            f"Alert settings unavailable: {e}. Run `sql/supabase_brief.sql` "
            "to create the `alert_settings` table."
        )

    current_muted = settings_map.get("alerts_mute_all", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    quiet_start = settings_map.get("alerts_quiet_start", "")
    quiet_end = settings_map.get("alerts_quiet_end", "")
    alert_tz = settings_map.get("alerts_timezone", "America/Toronto") or "America/Toronto"
    toggle_col, info_col = st.columns([1, 3])
    with toggle_col:
        muted_toggle = st.toggle(
            "Mute all alerts",
            value=current_muted,
            key="alerts_mute_toggle",
        )
    with info_col:
        quiet_text = (
            f"{quiet_start}–{quiet_end} ({alert_tz})"
            if quiet_start and quiet_end
            else "off"
        )
        st.caption(f"Quiet hours: {quiet_text}")
    if muted_toggle != current_muted:
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO alert_settings (key, value, updated_at) "
                        "VALUES ('alerts_mute_all', :v, now()) "
                        "ON CONFLICT (key) DO UPDATE SET "
                        "value = EXCLUDED.value, updated_at = now()"
                    ),
                    {"v": "true" if muted_toggle else "false"},
                )
            st.rerun()
        except Exception as e:
            st.warning(f"Could not update alert mute setting: {e}")

    try:
        rules_df = pd.read_sql(
            text(
                "SELECT id, ticker, kind, threshold, severity, cooldown_minutes, "
                "enabled, last_fired_at, note "
                "FROM alert_rules ORDER BY id"
            ),
            engine,
        )
        if rules_df.empty:
            st.info(
                "No alert rules configured yet. Add one with "
                "`python main.py alerts add --type price_above --ticker AAPL "
                "--threshold 200`."
            )
        else:
            rules_view = rules_df.copy()
            rules_view["ticker"] = rules_view["ticker"].fillna("portfolio")
            rules_view["enabled"] = rules_view["enabled"].map(
                lambda value: "active" if bool(value) else "paused"
            )
            rules_view = rules_view.rename(
                columns={
                    "id": "ID",
                    "ticker": "Ticker",
                    "kind": "Type",
                    "threshold": "Threshold",
                    "severity": "Severity",
                    "cooldown_minutes": "Cooldown (min)",
                    "enabled": "Status",
                    "last_fired_at": "Last fired",
                    "note": "Note",
                }
            )
            st.subheader(f"Active Rules ({len(rules_view)})")
            st.dataframe(
                rules_view,
                use_container_width=True,
                hide_index=True,
            )
    except Exception as e:
        st.info(
            f"Alert rules unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `alert_rules` / `alert_events` tables."
        )

    try:
        events_df = pd.read_sql(
            text(
                "SELECT fired_at, ticker, kind, severity, price, message, "
                "delivered, channels "
                "FROM alert_events ORDER BY fired_at DESC LIMIT 100"
            ),
            engine,
        )
        if events_df.empty:
            st.info("No alert events recorded yet.")
        else:
            events_view = events_df.copy()
            events_view["ticker"] = events_view["ticker"].fillna("portfolio")
            if "channels" in events_view.columns:
                events_view["channels"] = events_view["channels"].map(
                    lambda value: (
                        ", ".join(str(item) for item in value)
                        if isinstance(value, list)
                        else ("" if value is None else str(value))
                    )
                )
            events_view = events_view.rename(
                columns={
                    "fired_at": "Fired at",
                    "ticker": "Ticker",
                    "kind": "Type",
                    "severity": "Severity",
                    "price": "Price",
                    "message": "Message",
                    "delivered": "Delivered",
                    "channels": "Channels",
                }
            )
            st.subheader(f"Recent Events ({len(events_view)})")
            st.dataframe(
                events_view,
                use_container_width=True,
                hide_index=True,
            )
    except Exception as e:
        st.info(
            f"Alert events unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `alert_events` table."
        )

with tabs[15]:
    st.header("Watchlist Zones — What Would Make Me Buy This")
    st.caption(
        "Entry zone, stop, targets, conviction and buy trigger for each "
        "watchlist name. Persist with `python main.py watchlist zones --persist`; "
        "read-only here."
    )
    try:
        zones_df = pd.read_sql(
            text(
                "SELECT ticker, price, currency, conviction, entry_low, entry_high, "
                "stop, target_1, target_2, zone_status, buy_trigger, updated_at "
                "FROM watchlist_zones ORDER BY ticker"
            ),
            engine,
        )
        if zones_df.empty:
            st.info(
                "No watchlist zones saved yet. Run "
                "`python main.py watchlist zones --persist`."
            )
        else:
            in_zone = int(
                (zones_df["zone_status"].astype(str) == "in_zone").sum()
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Watchlist Names", len(zones_df))
            c2.metric("In Entry Zone", in_zone)
            c3.metric(
                "Buy Candidates",
                int(
                    (
                        pd.to_numeric(zones_df["conviction"], errors="coerce")
                        >= 25
                    ).sum()
                ),
            )
            zones_view = zones_df.copy()
            zones_view["price"] = zones_view.apply(
                lambda r: (
                    f"{float(r['price']):,.2f} {r.get('currency') or ''}".strip()
                    if pd.notna(r.get("price"))
                    else "—"
                ),
                axis=1,
            )
            zones_view["entry_zone"] = zones_view.apply(
                lambda r: (
                    f"{float(r['entry_low']):,.2f}–{float(r['entry_high']):,.2f}"
                    if pd.notna(r.get("entry_low"))
                    and pd.notna(r.get("entry_high"))
                    else "—"
                ),
                axis=1,
            )
            zones_view["targets"] = zones_view.apply(
                lambda r: " / ".join(
                    f"{float(v):,.2f}"
                    for v in (r.get("target_1"), r.get("target_2"))
                    if pd.notna(v)
                )
                or "—",
                axis=1,
            )
            zones_view["conviction"] = zones_view["conviction"].map(
                lambda v: f"{float(v):+.1f}" if pd.notna(v) else "n/a"
            )
            zones_view["stop"] = zones_view["stop"].map(
                lambda v: f"{float(v):,.2f}" if pd.notna(v) else "—"
            )
            zones_view = zones_view[
                [
                    "ticker",
                    "price",
                    "entry_zone",
                    "stop",
                    "targets",
                    "conviction",
                    "zone_status",
                    "buy_trigger",
                    "updated_at",
                ]
            ].rename(
                columns={
                    "ticker": "Ticker",
                    "price": "Price",
                    "entry_zone": "Buy zone",
                    "stop": "Stop",
                    "targets": "Targets",
                    "conviction": "Conviction",
                    "zone_status": "Status",
                    "buy_trigger": "What would make me buy this",
                    "updated_at": "Updated",
                }
            )
            st.dataframe(
                zones_view,
                use_container_width=True,
                hide_index=True,
            )
    except Exception as e:
        st.info(
            f"Watchlist zones unavailable: {e}. Run `sql/supabase_brief.sql` to "
            "create the `watchlist_zones` table, then "
            "`python main.py watchlist zones --persist`."
        )
