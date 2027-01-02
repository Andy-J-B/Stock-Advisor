import csv
import hashlib
import io
import json
import time
from datetime import date, timedelta
import typer
from pathlib import Path
from typing import Any, Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from dotenv import load_dotenv
from rich.markdown import Markdown
from rich.prompt import Confirm
from src import setup, portfolio, advisor, config, data_client, __version__
from src import risk, indicators, optimizer, features, ml_model, anomaly, ticker_map
from src import screener, brief, newsletter, market_leaders, track_record, predictions
from src import supabase_maintenance, market_calendar, planning, event_calendar, alerts, watchlist_zones
from src import paper
from src.database import (
    get_watchlist,
    add_to_watchlist,
    remove_from_watchlist,
    init_db,
    db,
    backup_db,
)
from src.ledger import Ledger
from src.migrations.runner import drop_legacy_tables
from src.money import from_cents, from_e8, from_micros

load_dotenv()

app = typer.Typer(
    name="Stock Advisor",
    help="A CLI tool to manage your portfolio and get AI-driven stock advice.",
    add_completion=False,
)
console = Console()


@app.callback(invoke_without_command=True)
def main_setup(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", help="Show version and exit.", is_eager=True
    ),
):
    if version:
        console.print(f"Stock Advisor v{__version__}")
        raise typer.Exit()

    just_initialized = setup.initialize_app()

    if ctx.invoked_subcommand is None and not just_initialized:
        console.print(
            Panel.fit(
                "[bold blue]Welcome to your Terminal Stock Advisor[/bold blue]\n"
                "Run [bold cyan]python main.py --help[/bold cyan] to see available commands."
            )
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _confirm(msg: str) -> bool:
    # Use rich's Confirm (rich markup-aware) — typer.confirm routes through
    # click's echo, which does not parse Rich markup like "[yellow]...[/yellow]".
    return Confirm.ask(msg, default=False)


def _price_color(diff: float) -> str:
    return "green" if diff >= 0 else "red"


def _pct_str(pct: float) -> str:
    return f"{pct:+.2f}%"


def _dol_str(val: float) -> str:
    return f"${val:,.2f}"


def _require_trading_day_for_persist(force: bool) -> None:
    """Block Supabase persists on days when NYSE or TSX is closed."""
    if force:
        return
    try:
        status = market_calendar.market_day_status()
    except market_calendar.MarketCalendarError as exc:
        console.print(f"[red]Trading-day guard failed: {exc}[/red]")
        raise typer.Exit(code=1)
    if status.trading_day:
        return
    console.print(
        f"[red]Refusing to persist for {status.day.isoformat()}: "
        f"{status.reason}.[/red]"
    )
    console.print(
        "[dim]A non-trading day would write stale holiday data to Supabase. "
        "Re-run with --force to override (not recommended).[/dim]"
    )
    raise typer.Exit(code=1)


def _colorize(val: float, fmt: str) -> str:
    color = _price_color(val)
    return f"[{color}]{fmt.format(val)}[/{color}]"


def _build_holding_row(
    ticker: str, shares: float, avg_price: float, live_price: float, prev_close: float
):
    cost = shares * avg_price
    value = shares * live_price
    diff = value - cost

    if prev_close > 0:
        day_diff = live_price - prev_close
        day_pct = (day_diff / prev_close) * 100
    else:
        day_diff = day_pct = 0.0

    total_day_diff = day_diff * shares
    day_color = _price_color(day_diff)
    ret_pct = (diff / cost * 100) if cost > 0 else 0.0
    ret_color = _price_color(diff)
    ret_pct_str = f"[{ret_color}]{ret_pct:+.2f}%[/{ret_color}]"
    ret_dol_str = _colorize(diff, "{:+.2f}")

    row = [
        ticker,
        str(shares),
        f"${avg_price:.2f}",
        f"${live_price:.2f}" if live_price > 0 else "[yellow]N/A[/yellow]",
        f"[{day_color}]{day_diff:+.2f} ({_pct_str(day_pct)})[/{day_color}]",
        f"[{day_color}]{total_day_diff:+.2f}[/{day_color}]",
        f"${value:,.2f}" if live_price > 0 else "[yellow]N/A[/yellow]",
        ret_pct_str if live_price > 0 else "[yellow]N/A[/yellow]",
        ret_dol_str if live_price > 0 else "[yellow]N/A[/yellow]",
    ]
    if live_price > 0:
        metrics = {"cost": cost, "value": value, "day_chg": total_day_diff}
    else:
        metrics = {"cost": cost, "value": cost, "day_chg": 0.0}
    return row, metrics


def _build_account_table(acc_name: str, multiplier: float):
    table = Table(title=f"[bold cyan]{acc_name} Portfolio[/bold cyan] (FX: {multiplier:.4f})")
    table.add_column("Ticker", style="cyan", no_wrap=True)
    table.add_column("Shares", justify="right")
    table.add_column("Avg Price", justify="right")
    table.add_column("Live Price", justify="right", style="blue")
    table.add_column("Day Change", justify="right")
    table.add_column("Day Chg ($)", justify="right")
    table.add_column("Total Value", justify="right", style="magenta")
    table.add_column("Return %", justify="right")
    table.add_column("Return $", justify="right")
    return table


def _print_account_summary(
    cash: float, initial_cash: float, cost: float, value: float, day_chg: float
):
    ret_dol = value - cost
    ret_pct = (ret_dol / cost * 100) if cost > 0 else 0
    prev_value = value - day_chg
    day_pct = (day_chg / prev_value * 100) if prev_value > 0 else 0
    total_val = value + cash
    all_time_dol = total_val - initial_cash
    all_time_pct = (all_time_dol / initial_cash * 100) if initial_cash > 0 else 0

    console.print(f"  [bold]Initial Investment:[/bold]  [white]{_dol_str(initial_cash)}[/white]")
    console.print(f"  [bold]Invested in Stocks:[/bold]  [white]{_dol_str(cost)}[/white]")
    console.print(f"  [bold]Cash Balance:[/bold]        [white]{_dol_str(cash)}[/white]")
    console.print(
        f"  [bold]Today's Return:[/bold]      {_colorize(day_chg, '{:,.2f}')} ({_colorize(day_pct, '{:+.2f}%')})"
    )
    console.print(
        f"  [bold]Holdings P/L:[/bold]        {_colorize(ret_dol, '{:,.2f}')} ({_colorize(ret_pct, '{:+.2f}%')})"
    )
    console.print(
        f"  [bold]All-Time Return:[/bold]     {_colorize(all_time_dol, '{:,.2f}')} ({_colorize(all_time_pct, '{:+.2f}%')})"
    )
    console.print(f"  [bold]Total Account Value:[/bold] [cyan]{_dol_str(total_val)}[/cyan]\n")

    return {
        "value_cad": value,
        "cost_cad": cost,
        "day_chg_cad": day_chg,
        "cash_cad": cash,
        "initial_cad": initial_cash,
    }


def _print_global_summary(grand: dict):
    ret_dol = grand["value"] - grand["cost"]
    ret_pct = (ret_dol / grand["cost"] * 100) if grand["cost"] > 0 else 0
    prev = grand["value"] - grand["day_chg"]
    day_pct = (grand["day_chg"] / prev * 100) if prev > 0 else 0
    net_worth = grand["value"] + grand["cash"]
    all_time_dol = net_worth - grand["initial"]
    all_time_pct = (all_time_dol / grand["initial"] * 100) if grand["initial"] > 0 else 0

    t = Table(
        show_header=False,
        border_style="bright_blue",
        title="[bold blue]GLOBAL PORTFOLIO SUMMARY (CAD)[/bold blue]",
    )
    t.add_row("Total Initial Invested", _dol_str(grand["initial"]))
    t.add_row(
        "Total Invested in Stocks",
        f"[bold white]{_dol_str(grand['cost'])}[/bold white]",
    )
    t.add_row("Total Combined Cash", _dol_str(grand["cash"]))
    t.add_row(
        "Today's Return",
        _colorize(grand["day_chg"], "{:,.2f}") + f" ({_colorize(day_pct, '{:+.2f}%')})",
    )
    t.add_row(
        "Stocks P/L",
        _colorize(ret_dol, "{:,.2f}") + f" ({_colorize(ret_pct, '{:+.2f}%')})",
    )
    t.add_row(
        "All-Time Global Return",
        _colorize(all_time_dol, "{:,.2f}") + f" ({_colorize(all_time_pct, '{:+.2f}%')})",
    )
    t.add_row("NET WORTH", f"[bold cyan]{_dol_str(net_worth)}[/bold cyan]")
    console.print(Panel(t, expand=False))


# ---------------------------------------------------------------------------
# Commands – Portfolio Management
# ---------------------------------------------------------------------------


@app.command()
def deposit(
    amount: float,
    account: str = typer.Option(
        "CAD", "--account", "-a", help="Destination account (e.g., USD, CAD)"
    ),
    currency: str = typer.Option("USD", "--currency", "-c", help="USD or CAD"),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Trade date (YYYY-MM-DD; defaults to today)."
    ),
):
    """Deposit cash into an account (master CAD wallet auto-converts USD)."""
    with console.status("[bold green]Processing deposit...[/bold green]"):
        final_amt, rate = portfolio.deposit_cash(amount, currency, account, trade_date)

    target_ccy = (account or "CAD").upper()
    dep_ccy = (currency or "USD").upper()
    if dep_ccy != target_ccy:
        console.print(
            f"[green]Converted ${amount:,.2f} {dep_ccy} to [bold]${final_amt:,.2f} {target_ccy}[/bold] (Rate: {rate:.4f})[/green]"
        )
    else:
        console.print(f"[green]Deposited ${final_amt:,.2f} {target_ccy}.[/green]")


@app.command()
def sell_stock(
    ticker: str,
    shares: float,
    price: float,
    account: str = typer.Option("USD", "--account", "-a"),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Trade date (YYYY-MM-DD; defaults to today)."
    ),
    fee: float = typer.Option(0.0, "--fee", help="Commission in the instrument currency."),
    fx_rate: Optional[float] = typer.Option(
        None, "--fx-rate", help="Override the instrument-to-account FX rate."
    ),
    method: str = typer.Option(
        "fifo", "--method", help="Cost basis method: fifo, lifo or average."
    ),
):
    """Sell stock; proceeds stay in the selling account and realized P&L is recorded."""
    if not _confirm(f"Sell {shares} shares of {ticker.upper()} at ${price:.2f}?"):
        raise typer.Exit()
    try:
        with console.status("[bold red]Processing sale...[/bold red]"):
            result = portfolio.sell_position_details(
                account,
                ticker,
                shares,
                price,
                trade_date=trade_date,
                fee=fee,
                fx_rate=fx_rate,
                method=method,
            )

        console.print(f"[bold green]Sold {shares} {ticker}![/bold green]")
        console.print(
            f"Proceeds added to {account.upper()} cash: [bold]${float(result['proceeds']):,.2f}[/bold]"
            f" (FX Rate: {float(result['fx_rate']):.4f})"
        )
        console.print(
            f"Realized P&L: {_colorize(float(result['realized_pnl']), '{:+,.2f}')}"
            f" (cost basis ${float(result['cost_basis']):,.2f})"
        )
        remaining = portfolio.get_account_holdings(account).get(ticker.upper())
        if remaining:
            console.print(
                f"Remaining: {remaining['shares']} shares at ${remaining['avg_price']:.2f}"
            )
        else:
            console.print("Position fully closed.")
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")


@app.command(name="set-initial")
def set_initial_cmd(
    amount: float,
    account: str = typer.Option(
        "USD", "--account", "-a", help="Account to update (e.g., USD, CAD)"
    ),
):
    """Set the initial cash investment amount for an account to track all-time returns."""
    if not _confirm(f"Set initial investment for {account.upper()} to ${amount:,.2f}?"):
        raise typer.Exit()
    portfolio.set_initial_cash(account, amount)
    console.print(
        f"[bold green]Successfully set {account.upper()} initial investment to ${amount:,.2f}[/bold green]"
    )


@app.command()
def view_portfolio(
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Specific account to view (e.g., USD, CAD)"
    ),
):
    """View portfolio with live market prices, currency conversion, and total returns."""
    current_portfolio = portfolio.load(include_paper=account.upper() != "ALL")
    for acc in ["USD", "CAD"]:
        portfolio.ensure_account_exists(current_portfolio, acc)
    accounts = current_portfolio.get("accounts", {})

    if not accounts:
        console.print("[yellow]No accounts found. Use 'add-stock' to get started.[/yellow]")
        return

    with console.status("[bold green]Fetching live exchange rates...[/bold green]"):
        fx_rate = data_client.get_usd_to_cad()

    accounts_to_show = [account.upper()] if account.upper() != "ALL" else list(accounts.keys())

    # Collect all tickers across accounts we'll show
    all_tickers: list[str] = []
    for acc_name in accounts_to_show:
        if acc_name in accounts:
            all_tickers.extend(accounts[acc_name].get("holdings", {}).keys())
    all_tickers = list(dict.fromkeys(all_tickers))  # dedupe, preserve order

    # Batch-fetch all live prices in parallel
    prices: dict[str, tuple[float, float]] = {}
    if all_tickers:
        with console.status("[bold green]Fetching live prices...[/bold green]"):
            prices = data_client.get_current_prices_batch(all_tickers)

    grand = {"value": 0.0, "cost": 0.0, "cash": 0.0, "initial": 0.0, "day_chg": 0.0}

    for acc_name in accounts_to_show:
        if acc_name not in accounts:
            console.print(f"[red]Account '{acc_name}' not found.[/red]")
            continue

        acc_data = accounts[acc_name]
        holdings = acc_data.get("holdings", {})
        cash = acc_data.get("cash", 0.0)
        initial_cash = acc_data.get("initial_cash", 0.0)
        multiplier = fx_rate if acc_name == "USD" else 1.0

        grand["cash"] += cash * multiplier
        grand["initial"] += initial_cash * multiplier

        if not holdings:
            console.print(f"\n[bold yellow]--- {acc_name} Account ---[/bold yellow]")
            console.print(f"No holdings. Cash: ${cash:,.2f}")
            continue

        table = _build_account_table(acc_name, multiplier)
        acc_cost = acc_market = acc_day = 0.0

        for ticker, data in holdings.items():
            live_price, prev_close = prices.get(ticker, (0.0, 0.0))
            row, metrics = _build_holding_row(
                ticker, data["shares"], data["avg_price"], live_price, prev_close
            )
            table.add_row(*row)
            acc_cost += metrics["cost"]
            acc_market += metrics["value"]
            acc_day += metrics["day_chg"]
            grand["value"] += metrics["value"] * multiplier
            grand["cost"] += metrics["cost"] * multiplier
            grand["day_chg"] += metrics["day_chg"] * multiplier

        console.print(table)
        _print_account_summary(cash, initial_cash, acc_cost, acc_market, acc_day)

    if accounts_to_show:
        _print_global_summary(grand)


@app.command()
def add_stock(
    ticker: str,
    shares: float,
    price: float,
    account: str = typer.Option(
        "USD", "--account", "-a", help="Account to add to (e.g., USD, CAD)"
    ),
    currency: Optional[str] = typer.Option(
        None,
        "--currency",
        "-c",
        help="Purchase price currency (USD or CAD; defaults to the instrument's currency)",
    ),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Trade date (YYYY-MM-DD; defaults to today)."
    ),
    fee: float = typer.Option(0.0, "--fee", help="Commission in the instrument currency."),
    fx_rate: Optional[float] = typer.Option(
        None, "--fx-rate", help="Override the instrument-to-account FX rate."
    ),
):
    """Add a stock purchase as a new FIFO lot."""
    portfolio.add_position(
        account,
        ticker,
        shares,
        price,
        currency,
        trade_date=trade_date,
        fee=fee,
        fx_rate=fx_rate,
    )
    console.print(
        f"[bold green]Successfully added {shares} shares of {ticker.upper()} at ${price:.2f} to your {account.upper()} account.[/bold green]"
    )


@app.command(name="update-cash")
def update_cash_cmd(
    amount: float,
    account: str = typer.Option(
        "USD", "--account", "-a", help="Account to update (e.g., USD, CAD)"
    ),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Effective date (YYYY-MM-DD; defaults to today)."
    ),
):
    """Update the available buying power (cash) in an account."""
    if not _confirm(f"Update {account.upper()} cash balance to ${amount:,.2f}?"):
        raise typer.Exit()
    portfolio.update_cash(account, amount, trade_date)
    console.print(
        f"[bold green]Successfully updated {account.upper()} buying power to ${amount:,.2f}[/bold green]"
    )


@app.command()
def remove_stock(
    ticker: str,
    shares: float = typer.Option(
        None,
        "--shares",
        "-s",
        help="Number of shares to remove (omit to remove entire position)",
    ),
    account: str = typer.Option(
        "USD", "--account", "-a", help="Account to remove from (e.g., USD, CAD)"
    ),
    price: Optional[float] = typer.Option(
        None,
        "--price",
        "-p",
        help="Sale price. With a price this records a real sale; without it the shares are written off.",
    ),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Trade date (YYYY-MM-DD; defaults to today)."
    ),
):
    """Remove a stock position: a sale with --price, otherwise a write-off."""
    label = (
        f"Remove entire position of {ticker.upper()}"
        if not shares
        else f"Remove {shares} shares of {ticker.upper()}"
    )
    if price is None:
        label += " (write-off, no cash proceeds)"
    if not _confirm(f"{label} from {account.upper()}?"):
        raise typer.Exit()
    try:
        result = portfolio.remove_position(account, ticker, shares, price, trade_date)
        if price is None:
            console.print(
                f"[yellow]Wrote off {shares or 'all'} shares of {ticker.upper()} "
                f"from {account.upper()} (no cash proceeds).[/yellow]"
            )
        else:
            sold_shares = float(from_micros(result["txn"].quantity_micros))
            console.print(
                f"[bold green]Sold {sold_shares:g} shares of {ticker.upper()} from "
                f"{account.upper()} for ${float(result['proceeds']):,.2f} "
                f"(realized P&L {float(result['realized_pnl']):+,.2f}).[/bold green]"
            )
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")


# ---------------------------------------------------------------------------
# Commands – Analysis & Advice
# ---------------------------------------------------------------------------


@app.command()
def analyze():
    """Analyze current holdings against your risk profile."""
    console.print("[bold blue]Analyzing portfolio...[/bold blue]")

    user_settings = config.load_settings()
    current_portfolio = portfolio.load()

    accounts = current_portfolio.get("accounts", {})
    has_assets = any(
        acc_data.get("holdings") or acc_data.get("cash", 0) > 0 for acc_data in accounts.values()
    )

    if not has_assets:
        console.print("[yellow]Please add stocks or cash to your portfolio first![/yellow]")
        return

    with console.status("[bold cyan]Consulting AI Advisor...[/bold cyan]"):
        advice = advisor.evaluate_portfolio(current_portfolio, user_settings)

    console.print(advice)

    # -- Risk & Signals panel ------------------------------------------------
    tickers = []
    for acc in accounts.values():
        tickers.extend(acc.get("holdings", {}).keys())
    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        return

    with console.status("[bold green]Fetching historical prices...[/bold green]"):
        close_df = data_client.get_close_prices(tickers, period="1y")

    if close_df.empty or close_df.shape[0] < 5:
        console.print("[yellow]Not enough price history for risk analysis.[/yellow]")
        return

    # Portfolio-level risk metrics (equal-weight proxy)
    port_ret = close_df.pct_change().dropna()
    port_daily = port_ret.mean(axis=1)

    risk_table = Table(
        title="[bold]Portfolio Risk Metrics (1Y)[/bold]",
        border_style="bright_magenta",
    )
    risk_table.add_column("Metric", style="cyan")
    risk_table.add_column("Value", justify="right")

    risk_table.add_row("Sharpe Ratio", f"{risk.sharpe_ratio(port_daily):.2f}")
    risk_table.add_row("Sortino Ratio", f"{risk.sortino_ratio(port_daily):.2f}")
    risk_table.add_row("Max Drawdown", f"{risk.max_drawdown(close_df.mean(axis=1)):.2%}")
    risk_table.add_row("VaR (95%)", f"{risk.historical_var(port_daily):.2%}")
    risk_table.add_row("CVaR (95%)", f"{risk.cvar(port_daily):.2%}")
    console.print(risk_table)

    # Per-ticker technical signals
    for ticker in tickers:
        if ticker not in close_df.columns:
            continue
        hist = data_client.get_price_history(ticker, period="1y")
        if hist.empty or hist.shape[0] < 50:
            continue
        indicators.compute_indicators(hist)
        sigs = indicators.interpret_signals(hist)
        if not sigs:
            continue
        sig_table = Table(
            title=f"[bold]{ticker} Technical Signals[/bold]",
            border_style="bright_cyan",
        )
        sig_table.add_column("Indicator", style="cyan")
        sig_table.add_column("Value", justify="right")
        sig_table.add_column("Signal", justify="right")
        for s in sigs:
            sig_table.add_row(s["name"], s["value"], s["signal"])
        console.print(sig_table)


def _plan_action_style(action: str) -> str:
    return {
        planning.BUY: "bold green",
        planning.ADD: "green",
        planning.TRIM: "bold red",
        planning.AVOID: "bold red",
        planning.WATCH: "yellow",
        planning.HOLD: "cyan",
    }.get(action, "white")


def _plan_currency(plan: planning.TradePlan) -> str:
    return plan.currency or "USD"


def _render_plan_table(plans: list[planning.TradePlan]) -> None:
    table = Table(title="Trade Plans", border_style="bright_blue")
    table.add_column("Ticker", style="bold cyan")
    table.add_column("Action")
    table.add_column("Price", justify="right")
    table.add_column("Entry zone", justify="right")
    table.add_column("Stop", justify="right")
    table.add_column("Targets", justify="right")
    table.add_column("Shares", justify="right")
    table.add_column("Size (CAD)", justify="right")
    table.add_column("Risk (CAD)", justify="right")
    table.add_column("R:R", justify="right")
    for p in plans:
        cur = _plan_currency(p)
        style = _plan_action_style(p.action)
        table.add_row(
            p.ticker,
            f"[{style}]{p.action}[/{style}]",
            f"{p.price:,.2f} {cur}",
            f"{p.entry_low:,.2f}-{p.entry_high:,.2f}",
            f"{p.stop:,.2f}",
            f"{p.target_1:,.2f} / {p.target_2:,.2f}",
            f"{p.suggested_shares}",
            f"${p.suggested_value_cad:,.0f}",
            f"${p.risk_cad:,.0f}",
            f"{p.rr:.2f}:1",
        )
    console.print(table)


def _render_plan_detail(plan: planning.TradePlan) -> None:
    cur = _plan_currency(plan)
    style = _plan_action_style(plan.action)
    lines = [
        f"[{style}]{plan.action}[/{style}] [bold cyan]{plan.ticker}[/bold cyan] "
        f"@ {plan.price:,.2f} {cur}  (position {plan.current_weight_pct:.1f}% of net worth)",
        "",
        f"[bold]Entry zone:[/bold] {plan.entry_low:,.2f} - {plan.entry_high:,.2f} {cur}",
        f"[bold]Stop:[/bold] {plan.stop:,.2f} {cur} ({plan.stop_basis})",
        f"[bold]Targets:[/bold] {plan.target_1:,.2f} / {plan.target_2:,.2f} {cur} "
        f"({plan.target_basis})",
        f"[bold]Risk/share:[/bold] {plan.risk_per_share:,.2f} {cur}  "
        f"[bold]R:R:[/bold] {plan.rr:.2f}:1  "
        f"[bold]Accepted:[/bold] {'yes' if plan.accepted else 'no'}",
        "",
        f"[bold]Suggested trade:[/bold] {plan.suggested_shares} shares "
        f"(${plan.suggested_value_cad:,.2f} CAD; risk ${plan.risk_cad:,.2f} CAD, "
        f"budget ${plan.risk_budget_cad:,.2f} CAD)",
        f"[bold]Sector:[/bold] {plan.sector or 'unknown'}"
        + (f" ({plan.sector_exposure_pct:.1f}% exposure)" if plan.sector else ""),
    ]
    if plan.conviction is not None:
        lines.append(f"[bold]Conviction:[/bold] {plan.conviction:+.1f}")
    if plan.earnings_date:
        lines.append(
            f"[bold]Earnings:[/bold] {plan.earnings_date}"
            + (
                f" (in {plan.earnings_in_days}d)"
                if plan.earnings_in_days is not None
                else ""
            )
        )
    lines.extend(
        [
            "",
            f"[bold]Invalidation:[/bold] {plan.invalidation}",
            f"[bold]Tax note:[/bold] {plan.tax_note}",
        ]
    )
    if plan.data_warning:
        lines.append(f"[yellow]Data warning:[/yellow] {plan.data_warning}")
    for warning in plan.warnings:
        lines.append(f"[yellow]! {warning}[/yellow]")
    for note in plan.notes:
        lines.append(f"[dim]· {note}[/dim]")
    console.print(Panel("\n".join(lines), title=f"Trade plan — {plan.ticker}", border_style="bright_blue"))


@app.command()
def plan(
    ticker: Optional[str] = typer.Argument(
        None, help="Ticker to plan (e.g., NVDA or VFV.TO)."
    ),
    portfolio_flag: bool = typer.Option(
        False, "--portfolio", help="Plan every current holding."
    ),
    watchlist_flag: bool = typer.Option(
        False, "--watchlist", help="Plan every watchlist ticker."
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
    ignore_earnings: bool = typer.Option(
        False,
        "--ignore-earnings",
        help="Override the earnings blackout and allow new buys near earnings.",
    ),
):
    """Build an actionable trade plan: entry, stop, targets, size, R:R, risk."""
    if ticker:
        tickers = [ticker.strip().upper()]
    elif portfolio_flag:
        tickers = []
    elif watchlist_flag:
        tickers = []
    else:
        console.print(
            "[red]Provide a TICKER, or use --portfolio / --watchlist.[/red]"
        )
        raise typer.Exit(code=1)

    try:
        ctx = planning.build_context()
    except Exception as exc:
        console.print(f"[yellow]Portfolio context unavailable: {exc}[/yellow]")
        ctx = planning.PlanContext(risk=config.load_risk_settings())

    plans: list[planning.TradePlan] = []
    if ticker:
        try:
            plans = [
                planning.plan_ticker(
                    tickers[0],
                    context=ctx,
                    ignore_earnings_block=ignore_earnings,
                )
            ]
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1)
    elif portfolio_flag:
        tickers = list(ctx.holdings.keys())
        if not tickers:
            console.print("[yellow]No holdings to plan.[/yellow]")
            return
        plans = planning.plan_tickers(
            tickers,
            context=ctx,
            ignore_earnings_block=ignore_earnings,
        )
    else:
        from src.database import get_watchlist

        tickers = get_watchlist()
        if not tickers:
            console.print(
                "[yellow]Watchlist is empty. Use 'watchlist add --ticker AAPL'.[/yellow]"
            )
            return
        plans = planning.plan_tickers(
            tickers,
            context=ctx,
            ignore_earnings_block=ignore_earnings,
        )

    if not plans:
        console.print("[red]Could not build a plan (missing price or history data).[/red]")
        raise typer.Exit(code=1)

    if as_json:
        console.print_json(json.dumps([p.to_dict() for p in plans]))
        return

    if len(plans) == 1 and ticker:
        _render_plan_detail(plans[0])
        return

    _render_plan_table(plans)
    for p in plans:
        for warning in p.warnings:
            console.print(f"[yellow]{p.ticker}: {warning}[/yellow]")
        for note in p.notes:
            console.print(f"[dim]{p.ticker}: {note}[/dim]")
    console.print(
        "[dim]Plans are deterministic rules using ATR/EMA/support levels and "
        "your risk limits, not financial advice.[/dim]"
    )


@app.command("optimize-portfolio")
def optimize_portfolio(
    objective: str = typer.Option(
        "max-sharpe",
        "--objective",
        "-o",
        help="Optimization objective: max-sharpe, min-volatility, efficient-risk",
    ),
    target_volatility: float = typer.Option(
        0.2,
        "--target-volatility",
        "-t",
        help=(
            "Target annualized volatility as a decimal (e.g. 0.10 = 10%, "
            "0.20 = 20%, 0.50 = 50%). Typical target range: 0.10–0.30. "
            "Only used with the efficient-risk objective. [default: 0.2]"
        ),
    ),
):
    """Suggest optimal portfolio weights using mean-variance optimization."""
    current_portfolio = portfolio.load()
    accounts = current_portfolio.get("accounts", {})

    tickers = []
    for acc in accounts.values():
        tickers.extend(acc.get("holdings", {}).keys())
    tickers = list(dict.fromkeys(tickers))

    if len(tickers) < 2:
        console.print("[yellow]Need at least 2 unique tickers to optimize.[/yellow]")
        return

    # Resolve Canadian tickers (.TO/.NE) to their US equivalents (e.g. VISA.NE → V,
    # UBER.NE → UBER) so we optimize on full US price history.
    ticker_us_map = ticker_map.resolve_tickers(tickers)
    us_tickers = [ticker_us_map.get(t.upper(), t.upper()) for t in tickers]

    dupes = {us for us in us_tickers if us_tickers.count(us) > 1}
    if dupes:
        for us in dupes:
            originals = [t for t, u in zip(tickers, us_tickers) if u == us]
            console.print(
                f"[yellow]Warning: {', '.join(originals)} all map to {us}; using a single price series.[/yellow]"
            )

    with console.status("[bold green]Fetching price history...[/bold green]"):
        close_df = data_client.get_close_prices(us_tickers, period="1y", min_rows=30)

    if close_df.empty:
        console.print("[yellow]Not enough price history (need ~30+ trading days).[/yellow]")
        return

    skipped = [t for t, us in zip(tickers, us_tickers) if us not in close_df.columns]
    if skipped:
        console.print(f"[yellow]Skipped (insufficient history <30d): {', '.join(skipped)}[/yellow]")

    if close_df.shape[1] < 2:
        console.print(
            "[yellow]Need at least 2 tickers with sufficient history to optimize.[/yellow]"
        )
        return

    if close_df.shape[0] < 30:
        console.print("[yellow]Not enough price history (need ~30+ trading days).[/yellow]")
        return

    # Map resolved US columns back to the original portfolio tickers for display.
    us_to_orig = {u: t for t, u in zip(tickers, us_tickers)}
    close_df = close_df.rename(columns={u: us_to_orig[u] for u in close_df.columns})

    try:
        result = optimizer.optimize(close_df, objective, target_volatility)
    except (ValueError, Exception) as e:
        console.print(f"[red]Optimization failed: {e}[/red]")
        raise typer.Exit()

    # Weights table
    wt = Table(
        title=f"[bold]Optimal Allocation ({objective})[/bold]",
        border_style="bright_green",
    )
    wt.add_column("Ticker", style="cyan")
    wt.add_column("Weight", justify="right")
    for t, w in sorted(result["weights"].items(), key=lambda x: -x[1]):
        if w > 0:
            wt.add_row(t, f"{w:.1%}")
    console.print(wt)

    console.print(f"  Expected annual return: [green]{result['expected_return']:.1%}[/green]")
    console.print(f"  Annual volatility:      {result['volatility']:.1%}")
    console.print(f"  Sharpe ratio:           [bold]{result['sharpe']:.2f}[/bold]")

    # Discrete allocation
    total_cash = sum(acc.get("cash", 0.0) for acc in accounts.values())
    if total_cash <= 0:
        return

    with console.status("[bold green]Computing share allocation...[/bold green]"):
        try:
            alloc = optimizer.discrete_allocation(result["weights"], close_df, total_cash)
        except Exception:
            return

    if alloc["allocations"]:
        at = Table(title=f"[bold]Discrete Allocation (${total_cash:,.0f} available)[/bold]")
        at.add_column("Ticker", style="cyan")
        at.add_column("Shares", justify="right")
        at.add_column("Approx Cost", justify="right")
        for t, shares in alloc["allocations"].items():
            latest = close_df[t].iloc[-1] if t in close_df.columns else 0
            at.add_row(t, str(shares), f"${shares * latest:,.0f}")
        at.add_row("[dim]Leftover[/dim]", "", f"${alloc['leftover']:,.0f}")
        console.print(at)


@app.command()
def predict(
    ticker: str = typer.Argument(..., help="Ticker symbol to predict"),
    horizon: int = typer.Option(
        1, "--horizon", "-h", help="Prediction horizon in trading days (1 or 5)"
    ),
    retrain: bool = typer.Option(False, "--retrain", "-r", help="Force model retraining"),
    max_age: int = typer.Option(7, "--max-age", help="Max model age in days before retrain"),
):
    """Predict next-day/week directional movement for a ticker."""
    ticker = ticker.upper()
    console.print(f"[bold blue]Predicting {ticker} ({horizon}-day horizon)...[/bold blue]")

    # Fetch price history
    with console.status("[bold green]Fetching price history...[/bold green]"):
        ohlcv = data_client.get_price_history(ticker, period="2y")

    if ohlcv.empty or ohlcv.shape[0] < 60:
        console.print("[yellow]Not enough price history (need ~60+ days).[/yellow]")
        raise typer.Exit()

    # Build features
    with console.status("[bold cyan]Building features...[/bold cyan]"):
        feat = features.build_features(ohlcv)
        target = features.build_target(ohlcv["Close"], horizon=horizon)

    # Drop columns that are entirely NaN (e.g. sentiment/macro when not provided)
    feat_clean = feat.dropna(axis=1, how="all")

    # Check if we need to train
    stale = ml_model.is_stale(ticker, horizon, max_age_days=max_age)
    if retrain or stale:
        reason = "forced retrain" if retrain else "model missing or stale"
        console.print(f"[yellow]Training model ({reason})...[/yellow]")

        mask = target.notna() & feat_clean.notna().all(axis=1)
        X_train = feat_clean.loc[mask]
        y_train = target.loc[mask]

        if len(X_train) < 30:
            console.print("[red]Not enough labeled data to train (need 30+ rows).[/red]")
            raise typer.Exit()

        with console.status("[bold green]Training LightGBM...[/bold green]"):
            result = ml_model.train(X_train, y_train)

        ml_model.save_model(
            result["model"],
            ticker,
            horizon,
            metadata={
                "cv_accuracy": result["cv_accuracy"],
                "n_train": result["n_train"],
            },
        )
        console.print(
            f"  CV accuracy: [bold]{result['cv_accuracy']:.1%}[/bold] "
            f"(walk-forward, {len(result['fold_accuracies'])} folds)"
        )
        model = result["model"]
    else:
        payload = ml_model.load_model(ticker, horizon)
        model = payload["model"]
        age_days = (time.time() - payload["trained_at"]) / 86400
        console.print(f"  Using cached model ({age_days:.0f} days old)")

    # Predict on latest row
    latest_feat = feat_clean.iloc[[-1]].dropna(axis=1)
    if latest_feat.empty:
        console.print("[yellow]Latest row has no valid features.[/yellow]")
        raise typer.Exit()

    pred = ml_model.predict(model, latest_feat.iloc[0])

    # Display result
    prob = pred["probability_up"]
    label = pred["label"]
    conf = pred["confidence"]

    if label == "up":
        console.print(
            f"\n[bold green]Signal: UP[/bold green]  "
            f"(probability {prob:.1%}, confidence {conf:.0%})"
        )
    else:
        console.print(
            f"\n[bold red]Signal: DOWN[/bold red]  "
            f"(probability {1 - prob:.1%}, confidence {conf:.0%})"
        )

    # Load saved accuracy for caveat
    payload = ml_model.load_model(ticker, horizon)
    saved_acc = (payload or {}).get("metadata", {}).get("cv_accuracy")
    if saved_acc is not None:
        console.print(
            f"\n[dim]Model holdout accuracy: {saved_acc:.1%} — "
            f"treat as a weak signal, not a recommendation.[/dim]"
        )


@app.command()
def market_update():
    """Get general market recommendations based on today's news."""
    with console.status("[bold green]Fetching latest market news...[/bold green]"):
        news = data_client.get_macro_news()

    with console.status("[bold cyan]Analyzing sentiment...[/bold cyan]"):
        recommendations = advisor.generate_market_advice(news)

    console.print(Panel(recommendations, title="Market Update", expand=False))

    # -- Anomaly detection on portfolio holdings ---------------------------
    current_portfolio = portfolio.load()
    tickers = []
    for acc in current_portfolio.get("accounts", {}).values():
        tickers.extend(acc.get("holdings", {}).keys())
    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        return

    with console.status("[bold green]Scanning for anomalies...[/bold green]"):
        anomalies_found: list[str] = []
        for ticker in tickers:
            ohlcv = data_client.get_price_history(ticker, period="6mo")
            if ohlcv.empty or ohlcv.shape[0] < 30:
                continue
            feat = features.build_features(ohlcv)
            flagged = anomaly.detect_anomalies(feat)
            if not flagged.empty:
                summary = anomaly.summarize_anomalies(flagged, ticker)
                if summary:
                    anomalies_found.append(summary)

    if anomalies_found:
        console.print(
            Panel(
                "\n\n".join(anomalies_found),
                title="[bold yellow]Anomaly Alerts[/bold yellow]",
                border_style="yellow",
            )
        )


@app.command()
def portfolio_news():
    """Get recommendations for your specific stocks based on recent news."""
    current_portfolio = portfolio.load()
    tickers = []
    for acc in current_portfolio.get("accounts", {}).values():
        tickers.extend(acc.get("holdings", {}).keys())

    if not tickers:
        console.print("[yellow]Your portfolio is empty. Nothing to analyze.[/yellow]")
        return

    # Resolve Canadian tickers to US equivalents for better news coverage.
    ticker_us_map = ticker_map.resolve_tickers(tickers)

    # Show mapping in status line
    mapped_parts = []
    for t in tickers:
        us = ticker_us_map.get(t.upper(), t)
        if us != t.upper():
            mapped_parts.append(f"{t} (→ {us})")
        else:
            mapped_parts.append(t)
    console.print(f"Fetching news for: [bold cyan]{', '.join(mapped_parts)}[/bold cyan]\n")

    # Fetch news using US tickers for better coverage
    us_tickers = [ticker_us_map.get(t.upper(), t) for t in tickers]
    with console.status("[bold green]Fetching news...[/bold green]"):
        news_batch = data_client.get_ticker_news_batch(us_tickers)

    for ticker in tickers:
        us = ticker_us_map.get(ticker.upper(), ticker)
        news = news_batch.get(us, [])

        # Fallback: if no news and ticker has a known underlying (e.g. gold ETF)
        if not news:
            fb = ticker_map.get_news_fallback(ticker)
            if fb:
                label, fb_ticker = fb
                fb_news = data_client.get_ticker_news(fb_ticker, limit=5)
                if fb_news:
                    news = fb_news
                    console.print(
                        f"  [dim]No direct news — showing {label} market news instead[/dim]"
                    )

        advice, headline_scores = advisor.analyze_ticker_sentiment(ticker, news)
        console.print(f"[bold]{ticker} Update:[/bold] {advice}")

        if headline_scores:
            st = Table(show_header=True, border_style="bright_cyan")
            st.add_column("Headline", max_width=50)
            st.add_column("Label", justify="center")
            st.add_column("Score", justify="right")
            for article, sc in zip(news[:10], headline_scores):
                label_color = {"positive": "green", "negative": "red"}.get(sc["label"], "yellow")
                st.add_row(
                    article.get("title", "")[:50],
                    f"[{label_color}]{sc['label']}[/{label_color}]",
                    f"{sc['compound']:+.2f}",
                )
            if len(headline_scores) > 1:
                avg = sum(s["compound"] for s in headline_scores) / len(headline_scores)
                st.add_row("[dim]Aggregate[/dim]", "", f"[bold]{avg:+.2f}[/bold]")
            console.print(st)

        console.print("-" * 40)


@app.command()
def settings(
    conservative: int = typer.Option(
        None, "--conservative", "-c", help="Percentage of safe assets"
    ),
    moderate: int = typer.Option(None, "--moderate", "-m", help="Percentage of standard assets"),
    aggressive: int = typer.Option(
        None, "--aggressive", "-a", help="Percentage of high-growth assets"
    ),
    risk_per_trade: float = typer.Option(
        None,
        "--risk-per-trade",
        help="Max % of net worth risked per trade plan (default 1.0).",
    ),
    max_position: float = typer.Option(
        None,
        "--max-position",
        help="Max % of net worth in a single position (default 10).",
    ),
    max_sector: float = typer.Option(
        None,
        "--max-sector",
        help="Max % of net worth in one sector (default 25).",
    ),
    min_cash: float = typer.Option(
        None,
        "--min-cash",
        help="Minimum % of net worth kept in cash (default 5).",
    ),
    min_rr: float = typer.Option(
        None,
        "--min-rr",
        help="Minimum reward:risk ratio for trade plans (default 2).",
    ),
    earnings_warn_days: Optional[int] = typer.Option(
        None,
        "--earnings-warn-days",
        help="Days before earnings to print the event-risk warning (default 7).",
    ),
    earnings_block_days: Optional[float] = typer.Option(
        None,
        "--earnings-block-days",
        help="Block new buys within N days of earnings; 0 disables (default 0).",
    ),
    max_top5: float = typer.Option(
        None,
        "--max-top5",
        help="Max %% of net worth in the top 5 positions (default 60).",
    ),
    max_currency: float = typer.Option(
        None,
        "--max-currency",
        help="Max %% of net worth in one currency, cash included (default 90).",
    ),
    max_cluster: float = typer.Option(
        None,
        "--max-cluster",
        help="Max %% of net worth in one correlated cluster (default 35).",
    ),
    max_beta: float = typer.Option(
        None,
        "--max-beta",
        help="Max portfolio beta vs benchmark (default 1.5).",
    ),
    max_drawdown: float = typer.Option(
        None,
        "--max-drawdown",
        help="Max %% raw snapshot drawdown before warning (default 25).",
    ),
    var_95_limit: float = typer.Option(
        None,
        "--var-95-limit",
        help="Max 95%% daily VaR loss %% of net worth before warning (default 5).",
    ),
    cluster_correlation: float = typer.Option(
        None,
        "--cluster-correlation",
        help="Correlation threshold used to form clusters (default 0.70).",
    ),
):
    """View or update your advisor risk allocation and trade-plan risk limits."""
    current = config.load_settings()
    current_alloc = current.get("risk_allocation", {})

    if any(x is not None for x in [conservative, moderate, aggressive]):
        c = conservative if conservative is not None else current_alloc.get("conservative", 0)
        m = moderate if moderate is not None else current_alloc.get("moderate", 100)
        a = aggressive if aggressive is not None else current_alloc.get("aggressive", 0)

        specified = sum(1 for x in [conservative, moderate, aggressive] if x is not None)
        if specified == 2:
            if conservative is None:
                c = 100 - m - a
            elif moderate is None:
                m = 100 - c - a
            else:
                a = 100 - c - m
        elif specified == 1:
            user_val = (
                conservative
                if conservative is not None
                else moderate
                if moderate is not None
                else aggressive
            )
            remaining = 100 - user_val
            split = remaining // 2
            if conservative is None:
                c = split
            if moderate is None:
                m = split
            if aggressive is None:
                a = remaining - split

        total = c + m + a
        if total != 100:
            console.print(
                f"[red]Error: Your allocation totals {total}%. It must equal exactly 100%.[/red]"
            )
            raise typer.Exit(code=1)

        config.update_allocation(c, m, a)
        console.print("[bold green]Risk allocation successfully updated![/bold green]")

    alloc = current_alloc

    table = Table(title="Current Risk Allocation")
    table.add_column("Category", style="cyan")
    table.add_column("Target Allocation", justify="right", style="green")

    table.add_row("Conservative", f"{alloc.get('conservative', 0)}%")
    table.add_row("Moderate", f"{alloc.get('moderate', 100)}%")
    table.add_row("Aggressive", f"{alloc.get('aggressive', 0)}%")

    console.print(table)

    risk_updates = {
        "risk_per_trade_pct": risk_per_trade,
        "max_position_pct": max_position,
        "max_sector_pct": max_sector,
        "min_cash_pct": min_cash,
        "min_rr": min_rr,
        "earnings_warn_days": earnings_warn_days,
        "earnings_block_days": earnings_block_days,
        "max_top5_pct": max_top5,
        "max_currency_pct": max_currency,
        "max_cluster_pct": max_cluster,
        "max_beta": max_beta,
        "max_drawdown_pct": max_drawdown,
        "var_95_limit_pct": var_95_limit,
        "cluster_correlation": cluster_correlation,
    }
    risk_updates = {k: v for k, v in risk_updates.items() if v is not None}
    if risk_updates:
        try:
            config.update_risk_settings(risk_updates)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1)
        console.print("[bold green]Risk limits updated.[/bold green]")

    limits = config.load_risk_settings()
    risk_table = Table(title="Trade Plan Risk Limits")
    risk_table.add_column("Setting", style="cyan")
    risk_table.add_column("Value", justify="right", style="green")
    risk_table.add_row("Risk per trade", f"{limits['risk_per_trade_pct']:g}% of net worth")
    risk_table.add_row("Max single position", f"{limits['max_position_pct']:g}% of net worth")
    risk_table.add_row("Max sector", f"{limits['max_sector_pct']:g}% of net worth")
    risk_table.add_row("Min cash reserve", f"{limits['min_cash_pct']:g}% of net worth")
    risk_table.add_row("Min reward:risk", f"{limits['min_rr']:g}:1")
    risk_table.add_row(
        "Earnings warning window",
        f"{int(limits.get('earnings_warn_days', 7))}d before earnings",
    )
    block_days = float(limits.get("earnings_block_days", 0.0) or 0.0)
    risk_table.add_row(
        "Earnings buy block",
        "disabled"
        if block_days <= 0
        else f"{block_days:g}d before earnings (override: plan --ignore-earnings)",
    )
    console.print(risk_table)

    portfolio_table = Table(title="Portfolio Risk Limits (risk-report --check)")
    portfolio_table.add_column("Setting", style="cyan")
    portfolio_table.add_column("Value", justify="right", style="green")
    portfolio_table.add_row(
        "Max top 5 positions", f"{limits['max_top5_pct']:g}% of net worth"
    )
    portfolio_table.add_row(
        "Max currency exposure", f"{limits['max_currency_pct']:g}% of net worth"
    )
    portfolio_table.add_row(
        "Max correlated cluster", f"{limits['max_cluster_pct']:g}% of net worth"
    )
    portfolio_table.add_row(
        "Cluster correlation threshold", f"{limits['cluster_correlation']:g}"
    )
    portfolio_table.add_row("Max portfolio beta", f"{limits['max_beta']:g}")
    portfolio_table.add_row(
        "Max raw snapshot drawdown", f"{limits['max_drawdown_pct']:g}%"
    )
    portfolio_table.add_row(
        "Max 95% daily VaR loss", f"{limits['var_95_limit_pct']:g}% of net worth"
    )
    console.print(portfolio_table)


@app.command()
def research(ticker: str):
    """Get a deep-dive analyst report and action plan for a specific stock."""
    current_portfolio = portfolio.load()
    with console.status(
        f"[bold cyan]Performing Ultimate Deep-Dive for {ticker.upper()}...[/bold cyan]"
    ):
        data_md, report_md = advisor.generate_stock_report(ticker, current_portfolio)

    console.print(
        Panel(
            Markdown(data_md),
            title=f"📊 Data: {ticker.upper()}",
            border_style="cyan",
        )
    )
    console.print(
        Panel(
            Markdown(report_md),
            title=f"📈 Senior Analyst Report: {ticker.upper()}",
            border_style="bright_magenta",
        )
    )


# ---------------------------------------------------------------------------
# Commands – New Features (P3)
# ---------------------------------------------------------------------------


@app.command()
def export(
    account: str = typer.Option("ALL", "--account", "-a", help="Account to export"),
    transactions: bool = typer.Option(
        False, "--transactions", help="Export the ledger transactions instead of holdings."
    ),
    lots: bool = typer.Option(
        False, "--lots", help="Export tax lots instead of holdings."
    ),
    include_paper: bool = typer.Option(
        False,
        "--include-paper",
        help="Include active paper/shadow accounts when --account is ALL.",
    ),
):
    """Export holdings, transactions or lots to CSV."""
    ledger = Ledger()
    account_all = account.upper() == "ALL"
    account_filter = None if account_all else account
    output = io.StringIO()
    writer = csv.writer(output)

    if transactions:
        writer.writerow(
            ["Date", "Account", "Type", "Ticker", "Quantity", "Price", "Fee", "Cash Delta", "Currency"]
        )
        rows = ledger.get_transactions(
            account_filter, include_paper=include_paper
        )
        for txn in rows:
            writer.writerow(
                [
                    txn.trade_date,
                    txn.account.name,
                    txn.type,
                    txn.instrument.symbol if txn.instrument else "",
                    float(from_micros(txn.quantity_micros)),
                    float(from_cents(txn.price_cents)),
                    float(from_cents(txn.fee_cents)),
                    float(from_cents(txn.cash_delta_cents)),
                    txn.currency,
                ]
            )
    elif lots:
        writer.writerow(
            [
                "Account",
                "Ticker",
                "Acquired",
                "Original Qty",
                "Remaining Qty",
                "Cost/Share",
                "Cost Basis",
                "Currency",
                "Source",
                "Estimated",
            ]
        )
        rows = ledger.get_lots(
            account_filter, open_only=False, include_paper=include_paper
        )
        for lot in rows:
            writer.writerow(
                [
                    lot.account.name,
                    lot.instrument.symbol,
                    lot.acquired_date,
                    float(from_micros(lot.original_quantity_micros)),
                    float(from_micros(lot.remaining_quantity_micros)),
                    float(from_cents(lot.cost_per_share_cents)),
                    float(from_cents(lot.remaining_cost_basis_account_cents)),
                    lot.cost_currency,
                    lot.source,
                    lot.is_estimated,
                ]
            )
    else:
        current_portfolio = portfolio.load(
            include_paper=include_paper if account_all else True
        )
        accounts = current_portfolio.get("accounts", {})
        if account_all:
            if include_paper:
                accs = list(accounts.keys())
            else:
                allowed = {acc.name for acc in paper.real_accounts()}
                accs = [name for name in accounts if name in allowed]
        else:
            accs = [account.upper()]
        writer.writerow(["Account", "Ticker", "Shares", "Avg Price"])
        for acc_name in accs:
            for ticker, data in accounts.get(acc_name, {}).get("holdings", {}).items():
                writer.writerow([acc_name, ticker, data["shares"], data["avg_price"]])

    console.print(output.getvalue())
    console.print("[green]Exported CSV above.[/green]")


@app.command()
def dividends():
    """Show projected annual dividend income (see `dividend list` for actuals)."""
    current_portfolio = portfolio.load()
    total_projected = 0.0
    table = Table(title="Projected Annual Dividend Income")
    table.add_column("Ticker", style="cyan")
    table.add_column("Shares", justify="right")
    table.add_column("Div/Yield", justify="right")
    table.add_column("Annual Income", justify="right")

    with console.status("[bold green]Fetching dividend data...[/bold green]"):
        for acc in current_portfolio.get("accounts", {}).values():
            for ticker, data in acc.get("holdings", {}).items():
                info = data_client.get_ticker_info(ticker)
                div_yield = info.get("dividendYield", 0) or 0
                div = info.get("dividendRate", 0) or 0

                if div > 0:
                    annual = div * data["shares"]
                    total_projected += annual
                    table.add_row(
                        ticker,
                        str(data["shares"]),
                        f"{div_yield * 100:.2f}%" if div_yield else "N/A",
                        f"${annual:,.2f}",
                    )

    console.print(table)
    console.print(
        f"\n[bold]Total Projected Annual Income:[/bold] [green]${total_projected:,.2f}[/green]"
    )
    console.print(
        "[dim]Use `dividend add` to record an actual dividend and `dividend list` to review them.[/dim]"
    )


# ---------------------------------------------------------------------------
# Commands – Ledger history
# ---------------------------------------------------------------------------


def _year_range(year: int | None) -> tuple[str | None, str | None]:
    if not year:
        return None, None
    return f"{year}-01-01", f"{year}-12-31"


@app.command()
def history(
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Account to show (default: all)."
    ),
    ticker: str = typer.Option(
        None, "--ticker", "-t", help="Filter by ticker symbol."
    ),
    start: Optional[str] = typer.Option(
        None, "--from", help="Start date (YYYY-MM-DD, inclusive)."
    ),
    end: Optional[str] = typer.Option(
        None, "--to", help="End date (YYYY-MM-DD, inclusive)."
    ),
    include_paper: bool = typer.Option(
        False,
        "--include-paper",
        help="Include paper/shadow accounts when --account is ALL.",
    ),
):
    """List ledger transactions (date, type, symbol, qty, price, fee, cash delta)."""
    init_db()
    account_filter = None if account.upper() == "ALL" else account
    transactions = Ledger().get_transactions(
        account_filter,
        start=start,
        end=end,
        symbol=ticker,
        include_paper=include_paper,
    )
    if not transactions:
        console.print("[yellow]No transactions found.[/yellow]")
        return

    table = Table(title="Ledger Transactions")
    for column in ("Date", "Account", "Type", "Ticker", "Qty", "Price", "Fee", "Cash Δ", "Ccy"):
        table.add_column(column, justify="right" if column not in ("Date", "Account", "Type", "Ticker", "Ccy") else "left")

    for txn in transactions:
        table.add_row(
            txn.trade_date,
            txn.account.name,
            txn.type,
            txn.instrument.symbol if txn.instrument else "",
            f"{float(from_micros(txn.quantity_micros)):,.6f}".rstrip("0").rstrip("."),
            f"{float(from_cents(txn.price_cents)):,.2f}",
            f"{float(from_cents(txn.fee_cents)):,.2f}",
            f"{float(from_cents(txn.cash_delta_cents)):+,.2f}",
            txn.currency,
        )
    console.print(table)


lots_app = typer.Typer(
    help="List tax lots and correct estimated/legacy cost basis.",
    invoke_without_command=True,
)
app.add_typer(lots_app, name="lots")


@lots_app.callback()
def lots(
    ctx: typer.Context,
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Account to show (default: all)."
    ),
    ticker: str = typer.Option(
        None, "--ticker", "-t", help="Filter by ticker symbol."
    ),
    all_lots: bool = typer.Option(
        False, "--all", help="Include fully closed lots (default: open lots only)."
    ),
    include_paper: bool = typer.Option(
        False,
        "--include-paper",
        help="Include paper/shadow accounts when --account is ALL.",
    ),
):
    """Show tax lots with acquired date, remaining quantity and cost basis."""
    if ctx.invoked_subcommand is not None:
        return
    init_db()
    account_filter = None if account.upper() == "ALL" else account
    rows = Ledger().get_lots(
        account_filter,
        symbol=ticker,
        open_only=not all_lots,
        include_paper=include_paper,
    )
    if not rows:
        console.print("[yellow]No lots found.[/yellow]")
        return

    table = Table(title="Tax Lots" + (" (all)" if all_lots else " (open)"))
    for column in (
        "ID",
        "Account",
        "Ticker",
        "Acquired",
        "Original",
        "Remaining",
        "Cost/Share",
        "Cost Basis",
        "Ccy",
        "Source",
        "Est.",
    ):
        table.add_column(column, justify="right" if column in ("ID", "Original", "Remaining", "Cost/Share", "Cost Basis") else "left")

    for lot in rows:
        table.add_row(
            str(lot.id),
            lot.account.name,
            lot.instrument.symbol,
            lot.acquired_date,
            f"{float(from_micros(lot.original_quantity_micros)):,.6f}".rstrip("0").rstrip("."),
            f"{float(from_micros(lot.remaining_quantity_micros)):,.6f}".rstrip("0").rstrip("."),
            f"{float(from_cents(lot.cost_per_share_cents)):,.2f}",
            f"{float(from_cents(lot.remaining_cost_basis_account_cents)):,.2f}",
            lot.cost_currency,
            lot.source,
            "yes" if lot.is_estimated else "",
        )
    console.print(table)


@lots_app.command("edit")
def lots_edit(
    lot_id: int = typer.Argument(..., help="Lot ID from the `lots` table."),
    acquired_date: Optional[str] = typer.Option(
        None, "--date", "-d", help="Corrected acquisition date (YYYY-MM-DD)."
    ),
    cost_per_share: Optional[float] = typer.Option(
        None,
        "--cost",
        "-c",
        help="Corrected cost per share in the lot's cost currency.",
    ),
    total_cost: Optional[float] = typer.Option(
        None,
        "--total-cost",
        help="Corrected total cost basis in the lot's cost currency.",
    ),
    fx_rate: Optional[float] = typer.Option(
        None,
        "--fx-rate",
        help="Corrected acquisition FX rate (account currency per lot currency).",
    ),
    keep_estimated: bool = typer.Option(
        False,
        "--keep-estimated",
        help="Leave the lot marked as estimated after the correction.",
    ),
    note: Optional[str] = typer.Option(
        None, "--note", help="Optional audit note stored on the adjustment."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Apply without asking for confirmation."
    ),
):
    """Correct a lot's acquisition date and/or cost basis.

    Quantity is never changed. Existing disposals are re-priced and an audit
    ``lot_adjustment`` transaction is appended to the ledger.
    """
    init_db()
    ledger = Ledger()
    match = ledger.get_lot(lot_id)
    if match is None:
        console.print(f"[red]Error: Lot {lot_id} not found.[/red]")
        raise typer.Exit(1)

    if match.instrument is None or match.account is None:
        console.print(f"[red]Error: Lot {lot_id} has no account or instrument.[/red]")
        raise typer.Exit(1)

    console.print(
        Panel.fit(
            f"[bold]Lot {match.id}[/bold]\n"
            f"{match.account.name} · {match.instrument.symbol} · "
            f"acquired {match.acquired_date}\n"
            f"Shares: {from_micros(match.remaining_quantity_micros)} of "
            f"{from_micros(match.original_quantity_micros)} remaining\n"
            f"Cost basis: {from_cents(match.original_cost_basis_cents)} "
            f"{match.cost_currency} "
            f"({from_cents(match.cost_per_share_cents)}/share)\n"
            f"FX: {from_e8(match.fx_rate_e8)}"
            + ("  ·  [yellow]estimated[/yellow]" if match.is_estimated else ""),
            title="Current lot",
        )
    )

    if not yes and not _confirm(f"Apply correction to lot {match.id}?"):
        console.print("[yellow]Aborted.[/yellow]")
        raise typer.Exit()

    try:
        updated = ledger.update_lot(
            match.id,
            acquired_date=acquired_date,
            cost_per_share=cost_per_share,
            total_cost=total_cost,
            fx_rate=fx_rate,
            mark_verified=not keep_estimated,
            note=note,
        )
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        f"[bold green]Updated lot {updated.id}:[/bold green] "
        f"acquired {updated.acquired_date}, "
        f"{from_cents(updated.original_cost_basis_cents)} {updated.cost_currency} "
        f"({from_cents(updated.cost_per_share_cents)}/share), "
        f"fx {from_e8(updated.fx_rate_e8)}"
        + ("" if updated.is_estimated else ", verified")
    )


@app.command()
def realized(
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Account to show (default: all)."
    ),
    ticker: str = typer.Option(
        None, "--ticker", "-t", help="Filter by ticker symbol."
    ),
    year: Optional[int] = typer.Option(
        None, "--year", "-y", help="Only disposals in this calendar year."
    ),
    include_paper: bool = typer.Option(
        False,
        "--include-paper",
        help="Include paper/shadow accounts when --account is ALL.",
    ),
):
    """Show realized P&L per lot disposal and totals."""
    init_db()
    start, end = _year_range(year)
    account_filter = None if account.upper() == "ALL" else account
    disposals = Ledger().get_realized_pnl(
        account_filter,
        start=start,
        end=end,
        symbol=ticker,
        include_paper=include_paper,
    )
    if not disposals:
        console.print("[yellow]No realized disposals found.[/yellow]")
        return

    table = Table(title="Realized P&L")
    for column in ("Date", "Account", "Ticker", "Qty", "Proceeds", "Cost Basis", "Realized", "Ccy"):
        table.add_column(column, justify="right" if column not in ("Date", "Account", "Ticker", "Ccy") else "left")

    totals: dict[str, int] = {}
    for disposal in disposals:
        currency = disposal.account.currency
        totals[currency] = totals.get(currency, 0) + disposal.realized_pnl_cents
        table.add_row(
            disposal.realized_at,
            disposal.account.name,
            disposal.instrument.symbol,
            f"{float(from_micros(disposal.quantity_micros)):,.6f}".rstrip("0").rstrip("."),
            f"{float(from_cents(disposal.proceeds_cents)):,.2f}",
            f"{float(from_cents(disposal.cost_basis_cents)):,.2f}",
            f"{float(from_cents(disposal.realized_pnl_cents)):+,.2f}",
            currency,
        )
    console.print(table)
    for currency, cents in sorted(totals.items()):
        console.print(
            f"[bold]Total realized ({currency}):[/bold] "
            f"{_colorize(float(from_cents(cents)), '{:+,.2f}')}"
        )


dividend_app = typer.Typer(help="Record and list actual dividends.")
app.add_typer(dividend_app, name="dividend")


@dividend_app.command("add")
def dividend_add(
    ticker: str,
    shares: float,
    amount_per_share: float,
    account: str = typer.Option("CAD", "--account", "-a", help="Account that received it."),
    pay_date: Optional[str] = typer.Option(
        None, "--pay-date", help="Payment date (YYYY-MM-DD; defaults to today)."
    ),
    withholding: float = typer.Option(
        0.0, "--withholding", help="Total withholding tax in the instrument currency."
    ),
    ex_date: Optional[str] = typer.Option(None, "--ex-date", help="Ex-dividend date."),
    currency: Optional[str] = typer.Option(
        None, "--currency", "-c", help="Dividend currency (defaults to the instrument's)."
    ),
    fx_rate: Optional[float] = typer.Option(
        None, "--fx-rate", help="Override the instrument-to-account FX rate."
    ),
    note: Optional[str] = typer.Option(None, "--note"),
):
    """Record an actual cash dividend."""
    init_db()
    txn, dividend = Ledger().record_dividend(
        account,
        ticker,
        shares,
        amount_per_share,
        currency=currency,
        pay_date=pay_date,
        withholding=withholding,
        ex_date=ex_date,
        fx_rate=fx_rate,
        note=note,
    )
    console.print(
        f"[green]Recorded {ticker.upper()} dividend: gross "
        f"${float(from_cents(dividend.gross_cents)):,.2f} {dividend.currency}, "
        f"net ${float(from_cents(dividend.net_cents)):,.2f} to {account.upper()}.[/green]"
    )


@dividend_app.command("list")
def dividend_list(
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Account to show (default: all)."
    ),
    year: Optional[int] = typer.Option(
        None, "--year", "-y", help="Only dividends paid in this calendar year."
    ),
    include_paper: bool = typer.Option(
        False,
        "--include-paper",
        help="Include paper/shadow accounts when --account is ALL.",
    ),
):
    """List recorded dividends."""
    init_db()
    start, end = _year_range(year)
    account_filter = None if account.upper() == "ALL" else account
    rows = Ledger().get_dividends(
        account_filter,
        start=start,
        end=end,
        include_paper=include_paper,
    )
    if not rows:
        console.print("[yellow]No dividends recorded.[/yellow]")
        return

    table = Table(title="Recorded Dividends")
    for column in (
        "Pay Date",
        "Account",
        "Ticker",
        "Shares",
        "Per Share",
        "Gross",
        "Withholding",
        "Net",
        "Ccy",
    ):
        table.add_column(column, justify="right" if column not in ("Pay Date", "Account", "Ticker", "Ccy") else "left")

    for dividend in rows:
        table.add_row(
            dividend.pay_date,
            dividend.account.name,
            dividend.instrument.symbol,
            f"{float(from_micros(dividend.shares_micros)):,.6f}".rstrip("0").rstrip("."),
            f"{float(from_cents(dividend.amount_per_share_cents)):,.2f}",
            f"{float(from_cents(dividend.gross_cents)):,.2f}",
            f"{float(from_cents(dividend.withholding_cents)):,.2f}",
            f"{float(from_cents(dividend.net_cents)):,.2f}",
            dividend.currency,
        )
    console.print(table)


@app.command()
def transfer(
    amount: float,
    account_from: str = typer.Option(..., "--from", "-f", help="Source account."),
    account_to: str = typer.Option(..., "--to", "-t", help="Destination account."),
    trade_date: Optional[str] = typer.Option(
        None, "--date", help="Transfer date (YYYY-MM-DD; defaults to today)."
    ),
    note: Optional[str] = typer.Option(None, "--note"),
):
    """Move cash between accounts with two linked ledger transactions."""
    init_db()
    out_txn, in_txn = Ledger().transfer(
        account_from, account_to, amount, trade_date=trade_date, note=note
    )
    console.print(
        f"[green]Transferred ${abs(float(from_cents(out_txn.cash_delta_cents))):,.2f} "
        f"{out_txn.account.name} → "
        f"${float(from_cents(in_txn.cash_delta_cents)):,.2f} {in_txn.account.name} "
        f"(group {out_txn.transfer_group_id}).[/green]"
    )


@app.command()
def reconcile(
    account: str = typer.Option(
        "ALL", "--account", "-a", help="Account to reconcile (default: all)."
    ),
):
    """Verify cash, positions and lot integrity against the ledger."""
    init_db()
    account_filter = None if account.upper() == "ALL" else account
    problems = Ledger().reconcile(account_filter)
    if not problems:
        console.print("[bold green]Reconciliation passed: no discrepancies.[/bold green]")
        return
    table = Table(title="Reconciliation Problems", border_style="red")
    table.add_column("Type")
    table.add_column("Account")
    table.add_column("Ticker")
    table.add_column("Message")
    for problem in problems:
        table.add_row(
            problem.get("type", ""),
            problem.get("account", ""),
            problem.get("symbol", ""),
            problem.get("message", ""),
        )
    console.print(table)
    raise typer.Exit(code=1)


@app.command("migrate-db")
def migrate_db(
    drop_legacy: bool = typer.Option(
        False, "--drop-legacy", help="Drop legacy_* tables after reconciliation passes."
    ),
):
    """Apply pending migrations and optionally drop the archived v1 tables."""
    init_db()
    version = db.execute_sql("SELECT MAX(version) FROM schema_version").fetchone()[0]
    console.print(f"[green]Database schema version: {version}[/green]")

    if not drop_legacy:
        return
    problems = Ledger().reconcile()
    if problems:
        console.print("[red]Refusing to drop legacy tables: reconciliation failed.[/red]")
        for problem in problems:
            console.print(f"  - {problem}")
        raise typer.Exit(code=1)
    if not _confirm("Drop all legacy_* tables? This cannot be undone."):
        raise typer.Exit()

    backup = backup_db()
    if backup:
        console.print(f"[dim]Backup written to {backup}[/dim]")
    dropped = drop_legacy_tables(db)
    if dropped:
        console.print(f"[green]Dropped {len(dropped)} legacy table(s).[/green]")
    else:
        console.print("[yellow]No legacy tables found.[/yellow]")


@app.command("purge-date")
def purge_date(
    target: str = typer.Argument(..., help="Run date (YYYY-MM-DD) to remove from Supabase."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show row counts that would be deleted and exit."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt (for CI)."
    ),
):
    """Delete every date-keyed Supabase row written for one run date.

    Removes brief runs, scores, recommendations, market overview, portfolio
    snapshots/items, top-buys, stock-status, predictions, signal outcomes,
    price bars and position performance for TARGET.  Current-state mirrors
    (holdings, accounts, ledger, watchlist) are left untouched.
    """
    try:
        day = date.fromisoformat(target)
    except ValueError:
        console.print(f"[red]Invalid date '{target}' — use YYYY-MM-DD.[/red]")
        raise typer.Exit(code=1)

    try:
        with console.status("[bold yellow]Counting Supabase rows...[/bold yellow]"):
            preview = supabase_maintenance.purge_run_date(day, dry_run=True)
    except supabase_maintenance.SupabaseMaintenanceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    table = Table(
        title=f"[bold]Supabase rows for {day.isoformat()}[/bold]",
        border_style="bright_blue",
    )
    table.add_column("Table", style="bold cyan")
    table.add_column("Rows", justify="right")
    for name, count in preview.items():
        table.add_row(name, str(count))
    total = sum(preview.values())
    table.add_row("[bold]Total[/bold]", f"[bold]{total}[/bold]")
    console.print(table)

    if dry_run:
        console.print("[dim]Dry run — nothing deleted.[/dim]")
        return
    if total == 0:
        console.print("[yellow]Nothing to delete for that date.[/yellow]")
        return
    if not yes and not _confirm(
        f"Delete {total} Supabase row(s) for {day.isoformat()}? This cannot be undone."
    ):
        console.print("[yellow]Aborted.[/yellow]")
        raise typer.Exit()

    try:
        with console.status("[bold red]Deleting Supabase rows...[/bold red]"):
            deleted = supabase_maintenance.purge_run_date(day, dry_run=False)
    except supabase_maintenance.SupabaseMaintenanceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    removed = sum(deleted.values())
    console.print(
        f"[green]Deleted {removed} Supabase row(s) for {day.isoformat()}.[/green]"
    )


@app.command("import-csv")
def import_csv(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    account: str = typer.Option(
        "CAD", "--account", "-a", help="Default account when a row omits it."
    ),
):
    """Import broker transactions from CSV, idempotently via external_id.

    Recognised types: buy, sell, dividend, deposit, withdrawal.  Columns are
    matched case-insensitively: date, type, account, symbol/ticker, quantity/
    shares, price, fee, currency, fx_rate, amount, amount_per_share,
    withholding, external_id, note.
    """
    init_db()
    ledger = Ledger()
    imported = 0
    errors: list[str] = []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for index, raw in enumerate(reader, start=2):
            row = {
                (key or "").strip().lower(): (value or "").strip()
                for key, value in raw.items()
            }
            try:
                txn_type = row.get("type", "").lower()
                row_account = (row.get("account") or account).upper()
                trade_date = row.get("date") or row.get("trade_date") or None
                symbol = row.get("symbol") or row.get("ticker") or ""
                quantity = float(row.get("quantity") or row.get("shares") or 0)
                price = float(row.get("price") or 0)
                fee = float(row.get("fee") or 0)
                currency = row.get("currency") or None
                fx_rate = float(row["fx_rate"]) if row.get("fx_rate") else None
                note = row.get("note") or "Imported from CSV"
                external_id = row.get("external_id")
                if not external_id:
                    digest = hashlib.sha1(
                        "|".join(f"{k}={v}" for k, v in sorted(row.items())).encode()
                    ).hexdigest()[:16]
                    external_id = f"csv:{digest}"

                if txn_type == "buy":
                    ledger.record_buy(
                        row_account,
                        symbol,
                        quantity,
                        price,
                        currency=currency,
                        trade_date=trade_date,
                        fee=fee,
                        fx_rate=fx_rate,
                        external_id=external_id,
                        note=note,
                    )
                elif txn_type == "sell":
                    ledger.record_sell(
                        row_account,
                        symbol,
                        quantity,
                        price,
                        currency=currency,
                        trade_date=trade_date,
                        fee=fee,
                        fx_rate=fx_rate,
                        external_id=external_id,
                        note=note,
                    )
                elif txn_type == "dividend":
                    amount = float(row.get("amount") or 0)
                    per_share = float(row.get("amount_per_share") or 0)
                    if not per_share and quantity:
                        per_share = amount / quantity
                    ledger.record_dividend(
                        row_account,
                        symbol,
                        quantity,
                        per_share,
                        currency=currency,
                        pay_date=trade_date,
                        withholding=float(row.get("withholding") or 0),
                        ex_date=row.get("ex_date") or None,
                        fx_rate=fx_rate,
                        external_id=external_id,
                        note=note,
                    )
                elif txn_type in ("deposit", "withdrawal"):
                    amount = float(row.get("amount") or 0)
                    if txn_type == "deposit":
                        ledger.record_deposit(
                            row_account,
                            amount,
                            currency or row_account,
                            trade_date=trade_date,
                            fx_rate=fx_rate,
                            external_id=external_id,
                            note=note,
                        )
                    else:
                        ledger.record_withdrawal(
                            row_account,
                            amount,
                            currency or row_account,
                            trade_date=trade_date,
                            fx_rate=fx_rate,
                            external_id=external_id,
                            note=note,
                        )
                else:
                    raise ValueError(f"unsupported type '{txn_type or '(missing)'}'")
                imported += 1
            except Exception as exc:  # noqa: BLE001 - report per-row, keep importing
                errors.append(f"row {index}: {exc}")

    console.print(f"[green]Processed {imported} row(s) from {path}.[/green]")
    if errors:
        console.print(f"[red]{len(errors)} row(s) failed:[/red]")
        for message in errors:
            console.print(f"  - {message}")
        raise typer.Exit(code=1)


@app.command()
def rebalance():
    """Get AI-powered rebalancing suggestions for your portfolio."""
    current_portfolio = portfolio.load()
    user_settings = config.load_settings()

    accounts = current_portfolio.get("accounts", {})
    has_assets = any(
        acc_data.get("holdings") or acc_data.get("cash", 0) > 0 for acc_data in accounts.values()
    )
    if not has_assets:
        console.print("[yellow]Your portfolio is empty. Nothing to rebalance.[/yellow]")
        return

    with console.status("[bold cyan]Generating rebalancing suggestions...[/bold cyan]"):
        suggestions = advisor.evaluate_portfolio(current_portfolio, user_settings)

    console.print(Panel(suggestions, title="🧹 Rebalancing Suggestions", border_style="green"))


@app.command("top-buys")
def top_buys(
    universe: str = typer.Option(
        "sp500",
        "--universe",
        "-u",
        help="Universe(s) to screen, comma-separated: sp500, tsx60 (or use --tickers for a custom list).",
    ),
    limit: int = typer.Option(
        10, "--limit", "-l", help="How many top picks to show (default: 10)."
    ),
    tickers: str = typer.Option(
        None,
        "--tickers",
        "-t",
        help="Comma-separated tickers to screen instead of a universe (e.g. MSFT,NVDA,RY.TO).",
    ),
    min_analysts: int = typer.Option(
        3, "--min-analysts", help="Minimum analyst coverage to consider a pick."
    ),
    pool_size: int = typer.Option(
        None,
        "--pool-size",
        help="Finalists to deep-analyze before ranking (default: 6x --limit, min 50).",
    ),
    deep: bool = typer.Option(
        True,
        "--deep/--no-deep",
        help="Generate an AI deep-dive that challenges the screen and builds an investment case.",
    ),
    persist: bool = typer.Option(
        False,
        "--persist",
        "-p",
        help="Persist the screen to Supabase (requires DATABASE_REST_URL + SUPABASE_PUBLISHABLE_KEY).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Persist even if NYSE or TSX is closed today (not recommended).",
    ),
):
    """Investigate buy candidates on quality, valuation, growth, momentum and risk.

    Analyst upside is only one input. The screen first narrows the universe on
    consensus, then researches the finalists on fundamentals, revisions and
    technicals before ranking them.
    """
    # Ensure the local cache tables exist on a fresh runner before screening.
    init_db()
    if persist:
        _require_trading_day_for_persist(force)

    with console.status("[bold green]Fetching universe and analyst coverage...[/bold green]"):
        try:
            picks = screener.screen(
                universe=universe,
                custom=tickers,
                limit=limit,
                min_analysts=min_analysts,
                pool_size=pool_size,
            )
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit()

    if not picks:
        console.print("[yellow]No net-bullish picks found for the current screen.[/yellow]")
        return

    table = Table(
        title=f"[bold]Top Buy Candidates — multi-factor screen ({universe if not tickers else 'custom'})[/bold]",
        border_style="bright_cyan",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("Symbol", style="bold cyan")
    table.add_column("Company", style="white", max_width=20)
    table.add_column("Price", justify="right")
    table.add_column("Upside", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Verdict", justify="center")
    table.add_column("Why", style="white", max_width=30)

    for i, p in enumerate(picks, 1):
        verdict, color = screener.conviction_label(p)
        score = p.get("score", p.get("prelim_score", 0))
        score_color = "green" if score >= 75 else "yellow" if score >= 55 else "red"
        upside = p.get("upside", 0)
        upside_color = "green" if upside >= 0 else "red"
        tags = ", ".join((p.get("tags") or [])[:4]) or "-"
        table.add_row(
            str(i),
            p["symbol"],
            p.get("company") or "-",
            f"${p['current']:,.2f}",
            f"[{upside_color}]{upside * 100:+.0f}%[/{upside_color}]",
            f"[{score_color}]{score:.0f}[/{score_color}]",
            f"[{color}]{verdict}[/{color}]",
            tags,
        )
    console.print(table)

    console.print(
        "\n[dim]Score = analyst conviction 28% + business quality 24% + valuation 18% "
        "+ growth 18% + momentum 12% − risk penalties. "
        "“Underrated” flags quality/valuation that price momentum and consensus have not yet recognized.[/dim]"
    )

    # Even without the AI, show the concrete drivers behind the ranking.
    reason_lines = []
    for p in picks[:5]:
        score = p.get("score", 0)
        verdict, color = screener.conviction_label(p)
        pillars = (
            f"A{p.get('analyst_score', 0):.0f} "
            f"Q{p.get('quality_score', 0):.0f} "
            f"V{p.get('valuation_score', 0):.0f} "
            f"G{p.get('growth_score', 0):.0f} "
            f"M{p.get('momentum_score', 0):.0f}"
        )
        drivers = (p.get("score_reasons") or [])[:3]
        line = (
            f"[bold cyan]{p['symbol']}[/bold cyan] [{color}]{verdict} · {score:.0f}/100[/{color}] "
            f"[dim]({p.get('sector') or 'n/a'}; {pillars}; target ${p['target']:,.2f}, {p.get('upside', 0) * 100:+.0f}%)[/dim]"
        )
        if drivers:
            line += "\n  " + " | ".join(drivers)
        if p.get("risk_flags"):
            line += f"\n  [red]Risk:[/red] {', '.join(p['risk_flags'])}"
        reason_lines.append(line)
    if reason_lines:
        console.print(
            Panel(
                "\n\n".join(reason_lines),
                title="🔎 Why They Rank",
                border_style="cyan",
            )
        )

    if deep:
        with console.status(
            "[bold magenta]Investigating business quality, valuation, growth, momentum and risk...[/bold magenta]"
        ):
            narrative = screener.deep_dive(picks)
        if narrative:
            console.print(
                Panel(
                    narrative,
                    title="🧠 Deep-Dive: Investment Case & Risks",
                    border_style="bright_magenta",
                )
            )
    else:
        narrative = ""

    if persist:
        label = "custom" if tickers else universe
        with console.status("[bold green]Persisting top buys to Supabase...[/bold green]"):
            ok = screener.persist_screen(
                picks,
                universe=label,
                limit=limit,
                min_analysts=min_analysts,
                narrative=narrative or None,
            )
        if ok:
            console.print("[green]Top buys persisted to Supabase.[/green]")
        else:
            console.print(
                "[red]Failed to persist top buys — check DATABASE_REST_URL, "
                "SUPABASE_PUBLISHABLE_KEY and the sql/supabase_brief.sql schema.[/red]"
            )


def _fmt_cap(v: float) -> str:
    if not v:
        return "-"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if v >= div:
            return f"${v / div:,.1f}{unit}"
    return f"${v:,.0f}"


def _fmt_num(v, digits: int = 1) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) and v else "-"


@app.command("stock-status")
def stock_status(
    us: int = typer.Option(15, "--us", help="How many top US companies by market cap."),
    ca: int = typer.Option(5, "--ca", help="How many top Canadian companies by market cap."),
    tickers: str = typer.Option(
        None,
        "--tickers",
        "-t",
        help="Custom comma-separated tickers instead of the top lists.",
    ),
    sort: str = typer.Option(
        "mcap",
        "--sort",
        "-s",
        help="Sort by: mcap, ath (furthest below ATH first), upside, day.",
    ),
    persist: bool = typer.Option(
        False,
        "--persist",
        "-p",
        help="Persist the snapshot to Supabase (requires DATABASE_REST_URL + SUPABASE_PUBLISHABLE_KEY).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Persist even if NYSE or TSX is closed today (not recommended).",
    ),
):
    """Top market-cap companies: price, all-time high, distance from ATH, analyst opinions."""
    init_db()
    if persist:
        _require_trading_day_for_persist(force)
    custom = tickers.replace(" ", ",").split(",") if tickers else None

    with console.status("[bold green]Ranking market leaders and pulling data...[/bold green]"):
        groups = market_leaders.get_market_leaders(us_n=us, ca_n=ca, custom=custom)

    sort_keys = {
        "mcap": (lambda r: r["market_cap"], True),
        "ath": (
            lambda r: r["from_ath_pct"] if r["from_ath_pct"] is not None else 0,
            False,
        ),
        "upside": (
            lambda r: r["upside_pct"] if r["upside_pct"] is not None else -999,
            True,
        ),
        "day": (lambda r: r["day_pct"], True),
    }
    key_fn, reverse = sort_keys.get(sort, sort_keys["mcap"])

    sorted_groups: dict[str, list[dict]] = {}
    for name, rows in groups.items():
        if not rows:
            console.print(f"[yellow]No data for {name}.[/yellow]")
            continue
        rows = sorted(rows, key=key_fn, reverse=reverse)
        sorted_groups[name] = rows

        t = Table(
            title=f"[bold]{name} — Market & All-Time High[/bold]",
            border_style="bright_cyan",
        )
        for col, kw in [
            ("#", {"justify": "right", "style": "dim"}),
            ("Symbol", {"style": "bold cyan"}),
            ("Company", {"max_width": 22}),
            ("Cur", {}),
            ("Price", {"justify": "right"}),
            ("Day", {"justify": "right"}),
            ("Mkt Cap", {"justify": "right"}),
            ("P/E", {"justify": "right"}),
            ("Fwd P/E", {"justify": "right"}),
            ("Div %", {"justify": "right"}),
            ("52w Range", {"justify": "right"}),
            ("All-Time High", {"justify": "right"}),
            ("ATH Date", {}),
            ("From ATH", {"justify": "right"}),
        ]:
            t.add_column(col, **kw)

        for i, r in enumerate(rows, 1):
            dc = _price_color(r["day_pct"])
            fa = r["from_ath_pct"]
            if fa is None:
                fa_str = "-"
            else:
                fa_color = "green" if fa > -5 else "yellow" if fa > -20 else "red"
                fa_str = f"[{fa_color}]{fa:+.1f}%[/{fa_color}]"
            lo, hi = r.get("low_52w"), r.get("high_52w")
            t.add_row(
                str(i),
                r["symbol"],
                r["company"],
                r["currency"],
                f"${r['price']:,.2f}",
                f"[{dc}]{r['day_pct']:+.2f}%[/{dc}]",
                _fmt_cap(r["market_cap"]),
                _fmt_num(r["pe"]),
                _fmt_num(r["fwd_pe"]),
                _fmt_num(r["div_yield"], 2),
                f"{lo:,.0f}–{hi:,.0f}" if lo and hi else "-",
                f"${r['ath']:,.2f}" if r["ath"] else "-",
                r["ath_date"] or "-",
                fa_str,
            )
        console.print(t)

        a = Table(
            title=f"[bold]{name} — Analyst Opinions[/bold]",
            border_style="bright_magenta",
        )
        a.add_column("#", justify="right", style="dim")
        a.add_column("Symbol", style="bold cyan")
        a.add_column("Strong Buy", justify="right", style="bold green")
        a.add_column("Buy", justify="right", style="green")
        a.add_column("Hold", justify="right", style="yellow")
        a.add_column("Sell", justify="right", style="red")
        a.add_column("Strong Sell", justify="right", style="bold red")
        a.add_column("Total", justify="right", style="dim")
        a.add_column("Consensus", justify="center")
        a.add_column("Mean Target", justify="right")
        a.add_column("Upside", justify="right")

        for i, r in enumerate(rows, 1):
            b = r["analysts"]
            label, color = market_leaders.consensus_label(b)
            up = r["upside_pct"]
            up_color = _price_color(up) if up is not None else "dim"
            a.add_row(
                str(i),
                r["symbol"],
                str(b["strong_buy"]),
                str(b["buy"]),
                str(b["hold"]),
                str(b["sell"]),
                str(b["strong_sell"]),
                str(b["total"]),
                f"[{color}]{label}[/{color}]",
                f"${r['target']:,.2f}" if r["target"] else "-",
                f"[{up_color}]{up:+.1f}%[/{up_color}]" if up is not None else "-",
            )
        console.print(a)

    console.print(
        "\n[dim]ATH = highest intraday price on record (split-adjusted, not dividend-adjusted). "
        "Market caps and prices for .TO tickers are in CAD. Analyst data is best-effort from Yahoo Finance.[/dim]"
    )

    if persist:
        with console.status(
            "[bold green]Persisting stock status to Supabase...[/bold green]"
        ):
            ok = market_leaders.persist_snapshot(
                sorted_groups,
                us_n=us,
                ca_n=ca,
                custom=custom,
                sort=sort,
            )
        if ok:
            console.print("[green]Stock status persisted to Supabase.[/green]")
        else:
            console.print(
                "[red]Failed to persist stock status — check DATABASE_REST_URL, "
                "SUPABASE_PUBLISHABLE_KEY and the sql/supabase_brief.sql schema.[/red]"
            )
            raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Commands – Watchlist
# ---------------------------------------------------------------------------


@app.command()
def watchlist(
    action: str = typer.Argument(
        "show", help="show, add, remove, or zones (entry zones)."
    ),
    ticker: str = typer.Option(
        None, "--ticker", "-t", help="Ticker(s) to add/remove, comma-separated"
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON (zones)."
    ),
    persist: bool = typer.Option(
        False,
        "--persist",
        help="Mirror entry zones to Supabase watchlist_zones (zones).",
    ),
    limit: int = typer.Option(
        0, "--limit", help="Maximum watchlist names to show (0 = all)."
    ),
):
    """Manage your watchlist and compute entry zones / buy triggers."""
    action_key = (action or "show").strip().lower().replace("_", "-")
    action_key = {"ls": "show", "zone": "zones", "plan": "zones"}.get(
        action_key, action_key
    )
    if action_key == "add":
        if not ticker:
            console.print("[red]Provide --ticker to add.[/red]")
            raise typer.Exit(code=1)
        for t in ticker.replace(" ", ",").split(","):
            t = t.strip()
            if not t:
                continue
            added = add_to_watchlist(t)
            if added:
                console.print(f"[green]Added {t.upper()} to watchlist.[/green]")
            else:
                console.print(f"[yellow]{t.upper()} is already on the watchlist.[/yellow]")

    elif action_key == "remove":
        if not ticker:
            console.print("[red]Provide --ticker to remove.[/red]")
            raise typer.Exit(code=1)
        for t in ticker.replace(" ", ",").split(","):
            t = t.strip()
            if not t:
                continue
            removed = remove_from_watchlist(t)
            if removed:
                console.print(f"[green]Removed {t.upper()} from watchlist.[/green]")
            else:
                console.print(f"[yellow]{t.upper()} is not on the watchlist.[/yellow]")

    elif action_key == "zones":
        if limit < 0:
            console.print("[red]--limit must be zero or positive.[/red]")
            raise typer.Exit(code=1)
        try:
            with console.status(
                "[bold cyan]Building watchlist entry zones...[/bold cyan]"
            ):
                zones = watchlist_zones.build_watchlist_zones(
                    limit=limit or None
                )
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
        if not zones:
            console.print(
                "[yellow]Watchlist is empty. Use 'watchlist add --ticker AAPL'.[/yellow]"
            )
            return
        if persist:
            persisted = watchlist_zones.persist_zones_to_supabase(zones)
            if not as_json:
                if persisted:
                    console.print(
                        "[green]Watchlist zones persisted to Supabase.[/green]"
                    )
                else:
                    console.print(
                        "[yellow]Watchlist zones not persisted "
                        "(Supabase REST not configured or write failed).[/yellow]"
                    )
        if as_json:
            typer.echo(
                json.dumps(
                    [zone.to_dict() for zone in zones],
                    indent=2,
                    default=str,
                )
            )
            return
        table = Table(
            title=f"Watchlist Entry Zones ({len(zones)})",
            border_style="bright_blue",
        )
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Price", justify="right")
        table.add_column("Conviction", justify="right")
        table.add_column("Buy zone", justify="right")
        table.add_column("Stop", justify="right")
        table.add_column("Targets", justify="right")
        table.add_column("What would make me buy this")
        for zone in zones:
            cur = zone.currency or ""
            price_text = (
                f"{zone.price:,.2f} {cur}".strip()
                if zone.price is not None
                else "-"
            )
            conv_text = (
                f"{zone.conviction:+.1f} ({zone.conviction_label})"
                if zone.conviction is not None
                else "n/a"
            )
            zone_text = (
                f"{zone.entry_low:,.2f}–{zone.entry_high:,.2f}"
                if zone.entry_low is not None and zone.entry_high is not None
                else "-"
            )
            stop_text = f"{zone.stop:,.2f}" if zone.stop is not None else "-"
            if zone.target_1 is not None or zone.target_2 is not None:
                targets_text = " / ".join(
                    f"{value:,.2f}"
                    for value in (zone.target_1, zone.target_2)
                    if value is not None
                )
            else:
                targets_text = "-"
            table.add_row(
                zone.ticker,
                price_text,
                conv_text,
                zone_text,
                stop_text,
                targets_text,
                zone.buy_trigger,
            )
        console.print(table)
        console.print(
            "[dim]Entry zones come from deterministic trade plans; conviction "
            "uses the latest stored brief score. Add alerts with "
            "`alerts add --type entry_zone --ticker X` and "
            "`alerts add --type conviction_flip --ticker X`.[/dim]"
        )
        return

    else:
        # show
        init_db()
        wl = get_watchlist()
        if not wl:
            console.print("[yellow]Watchlist is empty. Use 'watchlist add --ticker AAPL'.[/yellow]")
            return

        table = Table(title="Watchlist", border_style="cyan")
        table.add_column("#", justify="right", style="dim")
        table.add_column("Ticker", style="bold cyan")
        for i, t in enumerate(wl, 1):
            table.add_row(str(i), t)
        console.print(table)
        return

    # Keep the Supabase mirror in sync (best-effort; silent if unconfigured).
    _maybe_sync_watchlist()


def _maybe_sync_watchlist() -> None:
    ok = brief.sync_watchlist_to_supabase()
    if ok:
        console.print("[dim]Watchlist synced to Supabase.[/dim]")
    else:
        console.print("[dim]Watchlist not synced (REST not configured or sync failed).[/dim]")


# ---------------------------------------------------------------------------
# Commands – Brief
# ---------------------------------------------------------------------------


@app.command("brief")
def brief_cmd(
    tickers: str = typer.Option(
        None,
        "--tickers",
        "-t",
        help="Comma-separated tickers to score (default: holdings + watchlist).",
    ),
    persist: bool = typer.Option(
        False,
        "--persist",
        "-p",
        help="Persist results to Supabase Postgres (requires DATABASE_URL).",
    ),
    notify: bool = typer.Option(
        False,
        "--notify",
        "-n",
        help="Post summary to webhook (requires NOTIFY_WEBHOOK_URL).",
    ),
    evaluate: bool = typer.Option(
        False,
        "--evaluate",
        "-e",
        help="Evaluate prior signals against stored prices and persist outcomes.",
    ),
    ingest_predictions: str = typer.Option(
        None,
        "--ingest-predictions",
        help="Import a quant-alg prediction snapshot before evaluating.",
    ),
    prediction_lookback_days: int = typer.Option(
        90,
        "--prediction-lookback-days",
        help=(
            "How many days of tracked predictions to re-evaluate so pending "
            "1/7/30d horizons can mature."
        ),
    ),
    source: str = typer.Option(
        "auto",
        "--source",
        help="Outcome storage: auto, supabase, or local.",
    ),
    workers: int = typer.Option(
        5,
        "--workers",
        "-w",
        help="Parallel scoring threads.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Persist even if NYSE or TSX is closed today (not recommended).",
    ),
):
    """Score every holding/watchlist ticker with a conviction score [-100, +100]."""
    source = source.lower()
    if source not in ("auto", "supabase", "local"):
        console.print("[red]--source must be auto, supabase, or local.[/red]")
        raise typer.Exit(code=1)
    if persist:
        _require_trading_day_for_persist(force)
    tickers_list = None
    if tickers:
        tickers_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]

    with console.status("[bold cyan]Running nightly brief...[/bold cyan]"):
        run = brief.run_brief(tickers=tickers_list, workers=workers, fetch_market=True)

    # Log today's local snapshot automatically so performance history (TWR /
    # XIRR curves) grows from the daily brief alone.  Skipped on empty CI
    # databases; failures never block the brief.
    try:
        logged = portfolio.log_daily_snapshot()
        if logged:
            console.print(
                f"[dim]Daily snapshot logged: CAD ${logged['net_worth']:,.2f} "
                f"({run.run_date.isoformat()}).[/dim]"
            )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[dim]Daily snapshot not logged: {exc}[/dim]")

    if not run.scores:
        console.print("[yellow]No tickers to score.[/yellow]")
        return

    # Build results table
    table = Table(
        title=f"[bold]Brief — {run.run_date.isoformat()}[/bold]",
        border_style="bright_blue",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("Ticker", style="bold cyan")
    table.add_column("Composite", justify="right", style="bold")
    table.add_column("Δ", justify="right")
    table.add_column("Sentiment", justify="right")
    table.add_column("Technical", justify="right")
    table.add_column("ML", justify="right")
    table.add_column("Analyst", justify="right")
    table.add_column("Anomaly", justify="center")
    table.add_column("Price", justify="right")
    table.add_column("Pos %", justify="right")

    for i, s in enumerate(run.scores, 1):
        # Color composite by sign
        if s.composite >= 25:
            comp_style = "bold green"
        elif s.composite <= -25:
            comp_style = "bold red"
        else:
            comp_style = "bold yellow"

        anomaly_cell = "[red]YES[/red]" if s.anomaly_flag else "[dim]no[/dim]"

        delta_cell = "[dim]—[/dim]"
        if s.score_delta is not None:
            if abs(s.score_delta) < 0.05:
                delta_cell = f"[dim]{s.score_delta:+.1f}[/dim]"
            elif s.score_delta > 0:
                delta_cell = f"[bold green]{s.score_delta:+.1f}[/bold green]"
            else:
                delta_cell = f"[bold red]{s.score_delta:+.1f}[/bold red]"
        if s.rank_change is not None and s.rank_change != 0:
            arrow = "↑" if s.rank_change > 0 else "↓"
            delta_cell += f" [dim]{arrow}{abs(s.rank_change)}[/dim]"
        new_marker = " [cyan]NEW[/cyan]" if s.new_entrant else ""
        price_cell = f"{s.price:,.2f}" if s.price else "[dim]—[/dim]"
        pos_cell = f"{s.portfolio_weight:.1f}%" if s.portfolio_weight else "[dim]—[/dim]"

        table.add_row(
            str(i),
            s.ticker + new_marker,
            f"[{comp_style}]{s.composite:+.1f}[/{comp_style}]",
            delta_cell,
            f"{s.sentiment:+.1f}",
            f"{s.technical:+.1f}",
            f"{s.ml_pred:+.1f}",
            f"{s.analyst:+.1f}",
            anomaly_cell,
            price_cell,
            pos_cell,
        )

    console.print(table)

    if run.prev_run_date is not None:
        console.print(
            f"[dim]Compared against {run.prev_run_date} · "
            f"{len(run.new_entrants)} new · {len(run.exits)} dropped[/dim]"
        )

    # Show reasoning for top and bottom
    top = run.scores[0]
    bottom = run.scores[-1]
    if len(run.scores) > 1:
        console.print(
            Panel(
                f"[green]{top.ticker}[/green] ({top.composite:+.1f}): {top.reasoning}\n\n"
                f"[red]{bottom.ticker}[/red] ({bottom.composite:+.1f}): {bottom.reasoning}",
                title="Top & Bottom Scores",
                border_style="bright_blue",
            )
        )

    # Highlight the biggest movers vs the previous run
    if run.biggest_movers:
        mover_lines = []
        for s in run.biggest_movers:
            mover_lines.append(
                f"  {s.ticker}: {s.composite:+.1f} "
                f"([bold]{s.score_delta:+.1f}[/bold] vs {run.prev_run_date})"
            )
        console.print(
            Panel(
                "\n".join(mover_lines),
                title="Biggest Movers",
                border_style="bright_blue",
            )
        )

    # Anomaly flips + new entrants/exits
    change_lines = []
    if run.anomaly_flips:
        change_lines.append(
            "Newly flagged anomalies: "
            + ", ".join(f"[red]{f['ticker']}[/red]" for f in run.anomaly_flips)
        )
    if run.new_entrants:
        change_lines.append(
            "New tickers: " + ", ".join(f"[cyan]{t}[/cyan]" for t in run.new_entrants)
        )
    if run.exits:
        change_lines.append(
            "Dropped since last run: " + ", ".join(f"[dim]{t}[/dim]" for t in run.exits)
        )
    if change_lines:
        console.print(Panel("\n".join(change_lines), title="Changes", border_style="bright_blue"))

    # Portfolio summary
    if run.portfolio_total_value:
        console.print(f"[dim]Portfolio value (CAD): ${run.portfolio_total_value:,.2f}[/dim]")

    # Data coverage footer
    n = len(run.scores)
    if n:
        sent = sum(1 for s in run.scores if "No news found" not in s.reasoning)
        tech = sum(1 for s in run.scores if s.technical != 0.0)
        ml = sum(1 for s in run.scores if s.ml_pred != 0.0)
        ana = sum(1 for s in run.scores if "No analyst coverage" not in s.reasoning)
        console.print(
            f"[dim]Coverage: sentiment {sent}/{n} · technical {tech}/{n} · "
            f"ML {ml}/{n} · analyst {ana}/{n} · anomalies "
            f"{sum(s.anomaly_flag for s in run.scores)}[/dim]"
        )

    # Upcoming event flags (earnings / ex-dividend / macro) from the calendar.
    run_events = getattr(run, "events", None) or []
    if run_events:
        events_table = Table(title="Upcoming Events", border_style="bright_blue")
        events_table.add_column("Date", style="cyan")
        events_table.add_column("Days", justify="right")
        events_table.add_column("Type")
        events_table.add_column("Ticker", style="bold cyan")
        events_table.add_column("Flag")
        events_table.add_column("Detail")
        for event in run_events:
            events_table.add_row(
                str(event.get("date") or ""),
                f"{int(event.get('days_away', 0))}d",
                str(event.get("label") or ""),
                str(event.get("ticker") or "Macro"),
                str(event.get("flag") or ""),
                str(event.get("detail") or ""),
            )
        console.print(events_table)
    for warning in getattr(run, "calendar_warnings", None) or []:
        console.print(f"[yellow]! {warning}[/yellow]")

    # Compact trade-plan block: entry / stop / target / size for the most
    # actionable names. Best-effort; a missing price never blocks the brief.
    try:
        plans = planning.plans_for_brief(run, limit=5)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[dim]Trade plans unavailable: {exc}[/dim]")
        plans = []
    if plans:
        _render_plan_table(plans)
        for p in plans:
            for warning in p.warnings:
                console.print(f"[yellow]{p.ticker}: {warning}[/yellow]")

    # Persist
    if persist:
        with console.status("[bold green]Persisting to Supabase...[/bold green]"):
            ok = brief.persist_to_supabase(run, plans=plans or None)
        if ok:
            console.print("[green]Brief persisted to Supabase.[/green]")
            brief.sync_watchlist_to_supabase()
        else:
            console.print(
                "[red]Failed to persist — check DATABASE_REST_URL and SUPABASE_PUBLISHABLE_KEY.[/red]"
            )

    # Notify
    if notify:
        ok = brief.notify_webhook(run)
        if ok:
            console.print("[green]Webhook notification sent.[/green]")
        else:
            console.print(
                "[yellow]Webhook notification failed or NOTIFY_WEBHOOK_URL not set.[/yellow]"
            )

    # Optional imported predictions. Ingest is isolated from the composite path:
    # a missing or invalid snapshot must never block the nightly brief.
    ingested = None
    if ingest_predictions:
        with console.status("[bold cyan]Importing prediction snapshot...[/bold cyan]"):
            try:
                ingested = predictions.import_snapshot_with_meta(
                    ingest_predictions,
                    persist_supabase=source in ("auto", "supabase"),
                )
            except Exception as exc:  # noqa: BLE001
                console.print(
                    f"[yellow]Prediction ingest failed: {exc}. "
                    "Continuing with the composite track record only.[/yellow]"
                )
        if ingested is not None:
            window = (
                f"{ingested.since}..{ingested.until}"
                if ingested.since and ingested.until
                else "no rows"
            )
            mirror = (
                f", supabase={ingested.supabase_written}"
                if source in ("auto", "supabase")
                else ""
            )
            console.print(
                f"[green]Imported {ingested.written} prediction rows[/green] "
                f"[dim]({ingested.snapshot_id}, {window}, "
                f"{len(ingested.predictors)} predictor(s){mirror}).[/dim]"
            )

    # Outcome evaluation (track record). Runs after the new signals are stored
    # so prior recommendations get scored against the prices now available.
    if evaluate:
        with console.status("[bold cyan]Evaluating prior signals...[/bold cyan]"):
            outcomes = track_record.evaluate_and_store(
                since=date.today() - timedelta(days=365), source=source
            )
        if outcomes:
            console.print(
                f"[green]Track record: {len(outcomes)} outcomes evaluated and stored.[/green]"
            )
        else:
            console.print("[dim]Track record: no signals with enough price history yet.[/dim]")

        if ingested is not None and ingested.written and ingested.since:
            try:
                effective_since = date.today() - timedelta(
                    days=max(int(prediction_lookback_days), 1)
                )
                if ingested.since < effective_since:
                    effective_since = ingested.since
                signals = predictions.signals_from_source(
                    since=effective_since,
                    predictors=ingested.predictors,
                    source=source,
                )
                imported = track_record.evaluate_and_store(
                    since=effective_since,
                    signals=signals,
                    source=source,
                )
                console.print(
                    f"[green]Prediction track record: {len(imported)} imported "
                    "outcomes evaluated and stored.[/green]"
                )
            except Exception as exc:  # noqa: BLE001
                console.print(
                    f"[yellow]Imported-prediction evaluation failed: {exc}. "
                    "The composite track record is unaffected.[/yellow]"
                )


# ---------------------------------------------------------------------------
# Commands – Brief Weights
# ---------------------------------------------------------------------------


@app.command()
def brief_weights(
    sentiment: float = typer.Option(None, "--sentiment", "-s"),
    technical: float = typer.Option(None, "--technical", "-t"),
    ml_pred: float = typer.Option(None, "--ml", "-m"),
    analyst: float = typer.Option(None, "--analyst", "-a"),
):
    """View or update conviction scoring weights."""
    current = config.load_brief_weights()

    if any(x is not None for x in [sentiment, technical, ml_pred, analyst]):
        new = dict(current)
        if sentiment is not None:
            new["sentiment"] = sentiment
        if technical is not None:
            new["technical"] = technical
        if ml_pred is not None:
            new["ml_pred"] = ml_pred
        if analyst is not None:
            new["analyst"] = analyst

        total = sum(new.values())
        if abs(total - 1.0) > 0.01:
            console.print(f"[red]Weights must sum to 1.0 (got {total:.3f}).[/red]")
            raise typer.Exit(code=1)

        config.update_brief_weights(new)
        console.print("[green]Brief weights updated.[/green]")
        current = new

    table = Table(title="Conviction Scoring Weights", border_style="cyan")
    table.add_column("Component", style="cyan")
    table.add_column("Weight", justify="right", style="green")
    for k, v in current.items():
        table.add_row(k, f"{v:.2f}")
    console.print(table)


# ---------------------------------------------------------------------------
# Commands – Track record / outcome evaluation
# ---------------------------------------------------------------------------


def _fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "[dim]—[/dim]"
    return f"{value:+.{digits}f}%"


@app.command("import-predictions")
def import_predictions_cmd(
    path: str = typer.Argument(..., help="Snapshot directory from quant-alg."),
    predictor: str = typer.Option(
        None,
        "--predictor",
        "-p",
        help="Import only these predictor IDs (comma-separated).",
    ),
    horizon: str = typer.Option(
        None,
        "--horizon",
        "-h",
        help="Import only these horizons (comma-separated trading days).",
    ),
    since: str = typer.Option(None, "--since", help="Earliest run_date to import."),
    until: str = typer.Option(None, "--until", help="Latest run_date to import."),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Recompute the JSONL content hash and fail on mismatch.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Import a quant-alg prediction snapshot into the local prediction table.

    The importer is idempotent: rows are upserted on
    ``(run_date, ticker, horizon_days, predictor)``, so re-running a snapshot
    never duplicates or clobbers previously evaluated outcomes.
    """
    try:
        manifest = predictions.read_manifest(path)
    except predictions.SnapshotError as exc:
        console.print(f"[red]Invalid snapshot: {exc}[/red]")
        raise typer.Exit(code=1)

    pred_ids = [p.strip() for p in predictor.split(",") if p.strip()] if predictor else None
    horizons = [int(h.strip()) for h in horizon.split(",") if h.strip()] if horizon else None
    since_date = date.fromisoformat(since) if since else None
    until_date = date.fromisoformat(until) if until else None

    written = predictions.import_snapshot(
        path,
        predictors=pred_ids,
        horizons=horizons,
        since=since_date,
        until=until_date,
        verify_content=verify,
    )
    payload = {
        "snapshot_id": manifest["snapshot_id"],
        "predictors": manifest["predictors"],
        "horizons": manifest["horizons"],
        "rows_imported": written,
        "as_of_bar": manifest["as_of_bar"],
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    console.print(
        f"[green]Imported {written} prediction rows[/green] from "
        f"{payload['snapshot_id']} (as of {payload['as_of_bar']})."
    )
    console.print(
        "Evaluate with: [bold]track-record --compare --since "
        f"{manifest['source_window'].split('..')[0]}[/bold]"
    )


@app.command("sync-predictions")
def sync_predictions_cmd(
    path: str = typer.Argument(..., help="Snapshot directory from quant-alg."),
    source: str = typer.Option(
        "auto",
        "--source",
        help="Where to mirror/evaluate: auto, supabase, or local.",
    ),
    lookback_days: int = typer.Option(
        90,
        "--lookback-days",
        help="Rolling calendar-day window of tracked predictions to evaluate.",
    ),
    since: str = typer.Option(
        None,
        "--since",
        help="Override the earliest run_date to evaluate (ISO date).",
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help="Recompute the JSONL content hash and fail on mismatch.",
    ),
    require_supabase: bool = typer.Option(
        False,
        "--require-supabase",
        help="Fail if prediction rows could not be mirrored to Supabase (CI).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Import a snapshot, mirror it to Supabase, and mature tracked horizons.

    Unlike a one-day import this evaluates every tracked prediction for the
    snapshot's predictor(s) and horizons across the rolling lookback window.
    That keeps pending 7d/30d rows alive across ephemeral CI runs, updates their
    progress counters, and closes them when the exit bar arrives.
    """
    source = source.lower()
    if source not in ("auto", "supabase", "local"):
        console.print("[red]--source must be auto, supabase or local.[/red]")
        raise typer.Exit(code=1)
    try:
        since_date = date.fromisoformat(since) if since else None
    except ValueError:
        console.print(f"[red]Invalid --since date: {since}[/red]")
        raise typer.Exit(code=1)
    if require_supabase and source == "local":
        console.print("[red]--require-supabase cannot be used with --source local.[/red]")
        raise typer.Exit(code=1)

    try:
        result = predictions.sync_predictions_and_evaluate(
            path,
            source=source,
            lookback_days=lookback_days,
            since=since_date,
            verify_content=verify,
        )
    except (predictions.SnapshotError, ValueError) as exc:
        console.print(f"[red]Prediction sync failed: {exc}[/red]")
        raise typer.Exit(code=1)

    payload = {
        "snapshot_id": result.imported.snapshot_id,
        "run_date": (
            result.imported.until.isoformat() if result.imported.until else None
        ),
        "imported_rows": result.imported.written,
        "supabase_predictions_written": result.supabase_predictions_written,
        "signals_evaluated": result.signals_evaluated,
        "outcomes_complete": result.outcomes_complete,
        "effective_since": result.effective_since.isoformat(),
        "horizons": result.horizons,
        "predictors": result.imported.predictors,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        console.print(
            f"[green]Synced {result.imported.written} prediction rows[/green] "
            f"from {result.imported.snapshot_id} "
            f"(supabase={result.supabase_predictions_written}, "
            f"signals={result.signals_evaluated}, "
            f"complete={result.outcomes_complete}, "
            f"since={result.effective_since.isoformat()})."
        )

    if require_supabase and (
        result.supabase_predictions_written < result.imported.written
    ):
        console.print(
            "[red]Supabase prediction mirror is incomplete; check "
            "DATABASE_REST_URL and SUPABASE_PUBLISHABLE_KEY.[/red]"
        )
        raise typer.Exit(code=1)


@app.command("track-record")
def track_record_cmd(
    since: str = typer.Option(
        None,
        "--since",
        help="ISO start date for signals (default: 365 days ago).",
    ),
    until: str = typer.Option(
        None,
        "--until",
        help="ISO end date for imported predictions (inclusive).",
    ),
    horizon: str = typer.Option(
        "1,7,30",
        "--horizon",
        "-h",
        help="Comma-separated forward horizons in trading days.",
    ),
    group: str = typer.Option(
        None,
        "--group",
        "-g",
        help="Group results by: action, horizon, ticker, benchmark, predictor or tier.",
    ),
    predictor: str = typer.Option(
        None,
        "--predictor",
        "-p",
        help=(
            "Evaluate imported predictions (comma-separated predictor IDs) instead "
            "of the composite recommendations."
        ),
    ),
    compare: bool = typer.Option(
        False,
        "--compare",
        help="Evaluate every imported predictor and group the report by predictor.",
    ),
    ticker: str = typer.Option(
        None,
        "--ticker",
        "-t",
        help="Limit evaluation/report to one ticker.",
    ),
    benchmark: str = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Override benchmark (e.g. SPY, QQQ, XIU.TO, VFV.TO).",
    ),
    source: str = typer.Option(
        "auto",
        "--source",
        help="Signal/price source: auto, supabase or local.",
    ),
    persist: bool = typer.Option(
        True,
        "--persist/--no-persist",
        help="Store evaluated outcomes (SQLite + Supabase when configured).",
    ),
    evaluate: bool = typer.Option(
        True,
        "--evaluate/--no-evaluate",
        help="Evaluate signals from stored prices before reporting.",
    ),
    allow_live: bool = typer.Option(
        True,
        "--live/--no-live",
        help="Allow a live price fallback when stored bars are missing.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Measure whether the advice was right: hit rate, excess return and IC.

    Evaluates every stored conviction signal against a benchmark over 1, 7 and
    30 trading days.  Entry is the first close *after* the signal date, so the
    report cannot use lookahead.  Missing prices are skipped and logged.
    """
    if since:
        try:
            since_date = date.fromisoformat(since)
        except ValueError:
            console.print(f"[red]Invalid --since date: {since}[/red]")
            raise typer.Exit(code=1)
    else:
        since_date = date.today() - timedelta(days=365)
    if until:
        try:
            until_date = date.fromisoformat(until)
        except ValueError:
            console.print(f"[red]Invalid --until date: {until}[/red]")
            raise typer.Exit(code=1)
    else:
        until_date = None

    try:
        horizons = [int(x.strip()) for x in horizon.split(",") if x.strip()]
    except ValueError:
        console.print("[red]--horizon must be comma-separated integers.[/red]")
        raise typer.Exit(code=1)
    if not horizons or any(h <= 0 for h in horizons):
        console.print("[red]Horizons must be positive trading-day counts.[/red]")
        raise typer.Exit(code=1)

    source = source.lower()
    if source not in ("auto", "supabase", "local"):
        console.print("[red]--source must be auto, supabase or local.[/red]")
        raise typer.Exit(code=1)

    if evaluate:
        imported = predictor or compare
        pred_ids = (
            [p.strip() for p in predictor.split(",") if p.strip()]
            if predictor
            else None
        )
        with console.status("[bold cyan]Evaluating signals...[/bold cyan]"):
            if imported:
                signals = predictions.signals_from_source(
                    since=since_date,
                    until=until_date,
                    ticker=ticker,
                    predictors=pred_ids,
                    source=source,
                )
                outcomes = track_record.evaluate_and_store(
                    since=since_date,
                    until=until_date,
                    ticker=ticker,
                    horizons=horizons,
                    benchmark=benchmark,
                    source=source,
                    allow_live=allow_live,
                    persist=persist,
                    signals=signals,
                    predictors=pred_ids,
                )
            else:
                outcomes = track_record.evaluate_and_store(
                    since=since_date,
                    until=until_date,
                    ticker=ticker,
                    horizons=horizons,
                    benchmark=benchmark,
                    source=source,
                    allow_live=allow_live,
                    persist=persist,
                )
    else:
        outcomes = track_record.fetch_outcomes(
            since=since_date, ticker=ticker, source=source
        )
    if compare and not group:
        group = "predictor_horizon"

    pending = [o for o in outcomes if not o.is_complete]
    outcomes = [o for o in outcomes if o.is_complete]

    if not outcomes:
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "since": since_date.isoformat(),
                        "horizons": horizons,
                        "group": group,
                        "observations": 0,
                        "pending": len(pending),
                        "summaries": [],
                        "model_ic": [],
                    },
                    indent=2,
                )
            )
            return
        if pending:
            console.print(
                f"[yellow]No horizons have matured yet; {len(pending)} are in "
                "progress (see the dashboard Track Record tab).[/yellow]"
            )
        else:
            console.print(
                "[yellow]No evaluated signals yet. Run the nightly brief with "
                "--evaluate, or `track-record --since <date>` after price bars "
                "have been stored.[/yellow]"
            )
        return

    if pending and not as_json:
        console.print(
            f"[dim]{len(pending)} horizon(s) still in progress (stored as "
            "pending; see the dashboard for day X/Y).[/dim]"
        )

    summaries = track_record.summarize(outcomes, group_by=group)
    ic_rows = []
    if group is None:
        for h in sorted({o.horizon_days for o in outcomes}):
            for row in track_record.model_ic(outcomes, horizon=h):
                ic_rows.append({"horizon": h, **row})

    if as_json:
        payload = {
            "since": since_date.isoformat(),
            "horizons": horizons,
            "group": group,
            "observations": len(outcomes),
            "pending": len(pending),
            "summaries": [
                {
                    k: v
                    for k, v in s.items()
                    if k not in ("best", "worst")
                }
                for s in summaries
            ],
            "model_ic": ic_rows,
        }
        typer.echo(json.dumps(payload, indent=2, default=str))
        return

    title = f"Track Record — since {since_date.isoformat()}"
    if ticker:
        title += f" · {ticker.upper()}"
    table = Table(title=title, border_style="bright_blue")
    table.add_column("Group", style="bold cyan")
    table.add_column("Obs", justify="right")
    table.add_column("Hit%", justify="right")
    table.add_column("Avg Ret", justify="right")
    table.add_column("Med Ret", justify="right")
    table.add_column("Avg Exc", justify="right")
    table.add_column("Dir Exc", justify="right")
    table.add_column("Med Exc", justify="right")
    table.add_column("MAE", justify="right")
    table.add_column("IC", justify="right")
    table.add_column("IC/day", justify="right")
    table.add_column("D1-D10", justify="right")
    table.add_column("N?", justify="center")

    for s in summaries:
        hit = "—" if s["hit_rate"] is None else f"{s['hit_rate']:.1f}%"
        ic = "—" if s["ic"] is None else f"{s['ic']:+.3f}"
        daily_ic = "—" if s["daily_ic"] is None else f"{s['daily_ic']:+.3f}"
        decile = _fmt_pct(s["decile_spread_pct"])
        sample = "[yellow]LOW[/yellow]" if s["sample_warning"] else "[green]OK[/green]"
        table.add_row(
            s["group"],
            str(s["observations"]),
            hit,
            _fmt_pct(s["mean_return_pct"]),
            _fmt_pct(s["median_return_pct"]),
            _fmt_pct(s["mean_excess_pct"]),
            _fmt_pct(s["mean_strategy_excess_pct"]),
            _fmt_pct(s["median_excess_pct"]),
            _fmt_pct(s["mean_mae_pct"]),
            ic,
            daily_ic,
            decile,
            sample,
        )
    console.print(table)

    if any(s["sample_warning"] for s in summaries):
        console.print(
            f"[yellow]Warning: fewer than {track_record.MIN_OBSERVATIONS} "
            "observations in at least one group. Treat these numbers as "
            "anecdotal, not statistically meaningful.[/yellow]"
        )

    if ic_rows:
        ic_table = Table(title="Model information coefficient (score vs forward return)")
        ic_table.add_column("Horizon", justify="right", style="cyan")
        ic_table.add_column("Model", style="bold")
        ic_table.add_column("Obs", justify="right")
        ic_table.add_column("IC", justify="right")
        for row in ic_rows:
            ic = "—" if row["ic"] is None else f"{row['ic']:+.3f}"
            ic_table.add_row(f"{row['horizon']}d", row["model"], str(row["observations"]), ic)
        console.print(ic_table)

    best = max(outcomes, key=lambda o: o.excess_return_pct)
    worst = min(outcomes, key=lambda o: o.excess_return_pct)
    console.print(
        Panel(
            f"[green]Best[/green]  {best.ticker} {best.horizon_days}d "
            f"({best.run_date}): {_fmt_pct(best.excess_return_pct)} excess\n"
            f"[red]Worst[/red] {worst.ticker} {worst.horizon_days}d "
            f"({worst.run_date}): {_fmt_pct(worst.excess_return_pct)} excess",
            title="Best & Worst Calls",
            border_style="bright_blue",
        )
    )


# ---------------------------------------------------------------------------
# Commands – Performance & Attribution
# ---------------------------------------------------------------------------


def _fmt_signed_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "[dim]—[/dim]"
    color = "green" if value >= 0 else "red"
    return f"[{color}]{value:+.{digits}f}%[/{color}]"


def _fmt_money(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "[dim]—[/dim]"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{digits}f}"


@app.command("performance")
def performance_cmd(
    since: str = typer.Option(
        None,
        "--since",
        help="ISO start date (inclusive), e.g. 2026-01-01.",
    ),
    period: str = typer.Option(
        None,
        "--period",
        "-p",
        help="Lookback window: 30d, 6m, 1y, ytd or max (default: all history).",
    ),
    benchmark: str = typer.Option(
        None,
        "--benchmark",
        "-b",
        help=(
            "Benchmark ticker (SPY, VFV.TO, XIU.TO, XIC.TO, ...). Default: "
            "blend of US and Canadian benchmarks weighted by currency exposure."
        ),
    ),
    until: str = typer.Option(
        None,
        "--until",
        help="ISO end date (inclusive).",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
):
    """Portfolio XIRR, true TWR and currency-adjusted benchmark comparison.

    Deposits and withdrawals are treated as external cash flows: they do not
    inflate TWR, while XIRR reflects the money-weighted return of the invested
    cash. P&L is decomposed into realized + unrealized + dividends - fees and
    reconciled to the ledger.
    """
    from src import performance_report

    since_date = None
    until_date = None
    try:
        if since:
            since_date = date.fromisoformat(since)
        if until:
            until_date = date.fromisoformat(until)
    except ValueError:
        console.print(
            "[red]Invalid date. Use ISO format (YYYY-MM-DD).[/red]"
        )
        raise typer.Exit(code=1)

    if period:
        try:
            performance_report.parse_period(period)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1)

    with console.status("[bold cyan]Computing performance...[/bold cyan]"):
        report = performance_report.build_performance_report(
            since=since_date,
            period=period,
            benchmark=benchmark,
            until=until_date,
        )

    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str))
        return

    curve = report.get("equity_curve") or []
    final_value = curve[-1]["net_worth_cad"] if curve else None
    bench = report.get("benchmark") or {}
    bench_label = bench.get("label") or "—"
    if bench.get("symbols"):
        bench_label += f" ({', '.join(bench['symbols'])})"
    if bench.get("blended"):
        bench_label += " · blended by currency exposure"
    if bench.get("currency_adjusted"):
        bench_label += " · CAD-adjusted"

    table = Table(
        title=f"Performance — {report['start']} to {report['end']}",
        border_style="bright_blue",
    )
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    table.add_row("Portfolio value (CAD)", _fmt_money(final_value))
    table.add_row("Window (days)", str(report.get("days", 0)))
    table.add_row(
        "XIRR (money-weighted, annualized)",
        _fmt_signed_pct(
            report["xirr"] * 100.0 if report.get("xirr") is not None else None
        ),
    )
    table.add_row(
        "TWR (time-weighted, cumulative)",
        _fmt_signed_pct(report["twr"] * 100.0),
    )
    table.add_row(
        "TWR annualized",
        _fmt_signed_pct(
            report["twr_annualized"] * 100.0
            if report.get("twr_annualized") is not None
            else None
        ),
    )
    table.add_row(
        "Max drawdown (TWR)",
        _fmt_signed_pct(report["max_drawdown"] * 100.0),
    )
    table.add_row(f"Benchmark — {bench_label}", "")
    table.add_row(
        "Benchmark return (CAD)",
        _fmt_signed_pct(
            bench["total_return"] * 100.0
            if bench.get("total_return") is not None
            else None
        ),
    )
    table.add_row(
        "Excess return vs benchmark",
        _fmt_signed_pct(
            bench["excess_return"] * 100.0
            if bench.get("excess_return") is not None
            else None
        ),
    )
    table.add_row(
        "Benchmark max drawdown",
        _fmt_signed_pct(
            bench["max_drawdown"] * 100.0
            if bench.get("max_drawdown") is not None
            else None
        ),
    )
    console.print(table)

    exposure = report.get("exposure_weights") or {}
    if exposure:
        parts = [
            f"{currency} {weight * 100:.1f}%"
            for currency, weight in sorted(exposure.items())
        ]
        console.print(
            "[dim]Currency exposure used for benchmark blend: "
            + ", ".join(parts)
            + "[/dim]"
        )

    pnl = report.get("pnl") or {}
    if pnl and "error" not in pnl:
        pnl_table = Table(
            title="P&L decomposition (CAD)",
            border_style="bright_blue",
        )
        pnl_table.add_column("Component", style="bold cyan")
        pnl_table.add_column("Amount", justify="right")
        pnl_table.add_row(
            "Realized P&L (gross)",
            _fmt_money(pnl.get("gross_realized_pnl_cad", pnl.get("realized_pnl_cad"))),
        )
        pnl_table.add_row(
            "Unrealized P&L (gross)",
            _fmt_money(
                pnl.get("gross_unrealized_pnl_cad", pnl.get("unrealized_pnl_cad"))
            ),
        )
        pnl_table.add_row("Dividends (net)", _fmt_money(pnl.get("dividends_cad")))
        pnl_table.add_row("Fees", _fmt_money(-(pnl.get("fees_cad") or 0.0)))
        pnl_table.add_row("Total P&L", _fmt_money(pnl.get("total_pnl_cad")))
        reconcile = (
            "[green]reconciles[/green]"
            if pnl.get("reconciles")
            else "[yellow]check[/yellow]"
        )
        pnl_table.add_row(
            f"Reconciles to ledger ({pnl.get('difference_cad', 0.0):+.2f})",
            reconcile,
        )
        console.print(pnl_table)

    for warning in report.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")


@app.command("attribution")
def attribution_cmd(
    period: str = typer.Option(
        "1y",
        "--period",
        "-p",
        help="Lookback window: 30d, 6m, 1y, ytd or max (default: 1y).",
    ),
    since: str = typer.Option(
        None,
        "--since",
        help="Explicit ISO start date (overrides --period).",
    ),
    benchmark: str = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Benchmark ticker; default blends US/CA benchmarks by currency exposure.",
    ),
    until: str = typer.Option(
        None,
        "--until",
        help="ISO end date (inclusive).",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
):
    """Attribute returns by holding, sector, FX and cash drag."""
    from src import performance_report

    since_date = None
    until_date = None
    try:
        if since:
            since_date = date.fromisoformat(since)
        if until:
            until_date = date.fromisoformat(until)
    except ValueError:
        console.print(
            "[red]Invalid date. Use ISO format (YYYY-MM-DD).[/red]"
        )
        raise typer.Exit(code=1)
    if not since:
        try:
            performance_report.parse_period(period)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1)

    with console.status("[bold cyan]Computing attribution...[/bold cyan]"):
        report = performance_report.build_attribution_report(
            since=since_date,
            period=None if since else period,
            benchmark=benchmark,
            until=until_date,
        )

    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str))
        return

    console.print(
        f"[bold]Attribution — {report['start']} to {report['end']}[/bold]"
    )
    summary = Table(
        title="Summary",
        border_style="bright_blue",
    )
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    basis = report.get("return_basis", "")
    summary.add_row(
        f"Total return ({basis})",
        _fmt_signed_pct(report.get("total_return_pct")),
    )
    summary.add_row(
        "Benchmark return (CAD)",
        _fmt_signed_pct(report.get("benchmark_return_pct")),
    )
    summary.add_row(
        "Excess return", _fmt_signed_pct(report.get("excess_return_pct"))
    )
    bench_label = (report.get("benchmark") or {}).get("label") or "—"
    summary.add_row("Benchmark", bench_label)
    console.print(summary)

    holdings = report.get("holdings") or []
    if holdings:
        h_table = Table(
            title="Contribution by holding",
            border_style="bright_blue",
        )
        h_table.add_column("Ticker", style="bold")
        h_table.add_column("Weight", justify="right")
        h_table.add_column("Return", justify="right")
        h_table.add_column("Contribution", justify="right")
        for row in holdings:
            h_table.add_row(
                row["ticker"],
                f"{row.get('weight_pct', 0.0):.1f}%",
                _fmt_signed_pct(row.get("return_pct")),
                _fmt_signed_pct(row.get("contribution_pct")),
            )
        console.print(h_table)

    sectors = report.get("sectors") or {}
    s_rows = sectors.get("contributions") or []
    if s_rows:
        s_table = Table(
            title="Contribution by sector",
            border_style="bright_blue",
        )
        s_table.add_column("Sector", style="bold")
        s_table.add_column("Weight", justify="right")
        s_table.add_column("Return", justify="right")
        s_table.add_column("Contribution", justify="right")
        for row in s_rows:
            s_table.add_row(
                row["sector"],
                f"{row.get('weight_pct', 0.0):.1f}%",
                _fmt_signed_pct(row.get("return_pct")),
                _fmt_signed_pct(row.get("contribution_pct")),
            )
        console.print(s_table)

    if (
        sectors.get("allocation") is not None
        or sectors.get("selection") is not None
    ):
        console.print(
            Panel(
                f"[green]Allocation[/green] {_fmt_signed_pct(sectors.get('allocation'))}   "
                f"[green]Selection[/green] {_fmt_signed_pct(sectors.get('selection'))}   "
                f"[green]Interaction[/green] {_fmt_signed_pct(sectors.get('interaction'))}\n"
                f"[dim]{sectors.get('note', '')}[/dim]",
                title="Brinson sector attribution",
                border_style="bright_blue",
            )
        )

    currency = report.get("currency") or {}
    cash = report.get("cash") or {}
    if currency or cash:
        extra = Table(title="FX and cash effects", border_style="bright_blue")
        extra.add_column("Factor", style="bold cyan")
        extra.add_column("Value", justify="right")
        extra.add_row(
            "USD exposure",
            f"{currency.get('usd_exposure_pct', 0.0):.1f}%",
        )
        extra.add_row(
            "FX return (USD/CAD)",
            _fmt_signed_pct(currency.get("fx_return_pct")),
        )
        extra.add_row(
            "FX contribution",
            _fmt_signed_pct(currency.get("contribution_pct")),
        )
        extra.add_row(
            "Average cash weight",
            f"{cash.get('cash_weight_pct', 0.0):.1f}%",
        )
        extra.add_row("Cash drag", _fmt_signed_pct(cash.get("drag_pct")))
        console.print(extra)

    for warning in report.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")


def _risk_report_jsonable(report: dict) -> dict:
    """Make the correlation DataFrame JSON-serializable without NaN."""
    import math

    payload = dict(report)
    corr = dict(payload.get("correlation") or {})
    matrix = corr.get("matrix")
    if matrix is not None and hasattr(matrix, "to_dict"):
        as_dict: dict[str, dict[str, float | None]] = {}
        for row in matrix.index:
            as_dict[str(row)] = {}
            for col in matrix.columns:
                try:
                    value = float(matrix.loc[row, col])
                except (TypeError, ValueError):
                    value = float("nan")
                as_dict[str(row)][str(col)] = (
                    None if math.isnan(value) or math.isinf(value) else value
                )
        corr["matrix"] = as_dict
        payload["correlation"] = corr
    return payload


@app.command("risk-report")
def risk_report_cmd(
    period: str = typer.Option(
        "2y",
        "--period",
        "-p",
        help="History window for correlation/beta/VaR: 30d, 6m, 1y, 2y, ytd or max.",
    ),
    benchmark: str = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Benchmark ticker; default blends US/CA benchmarks by currency exposure.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Exit non-zero when any configured risk limit is breached.",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
):
    """Actual-weight concentration, exposure, correlation, beta, VaR and stress limits."""
    from src import performance_report
    from src import risk_report as risk_report_mod

    try:
        performance_report.parse_period(period)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    with console.status("[bold cyan]Computing risk report...[/bold cyan]"):
        report = risk_report_mod.report_with_local_limits(
            period=period, benchmark=benchmark
        )

    breaches = report.get("breaches") or []
    if as_json:
        typer.echo(
            json.dumps(_risk_report_jsonable(report), indent=2, default=str)
        )
        if check and breaches:
            raise typer.Exit(code=1)
        return

    conc = report.get("concentration") or {}
    summary = Table(
        title=f"Risk Report — {report.get('date')}",
        border_style="bright_blue",
    )
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("Net worth (CAD)", _fmt_money(report.get("net_worth_cad")))
    summary.add_row("Invested (CAD)", _fmt_money(report.get("invested_cad")))
    summary.add_row("Cash", _fmt_money(report.get("cash_cad")))
    summary.add_row("Largest position", f"{conc.get('largest_weight_pct', 0.0):.1f}%")
    summary.add_row("Top 1 / 5 / 10", f"{conc.get('top1_pct', 0.0):.1f}% / "
                    f"{conc.get('top5_pct', 0.0):.1f}% / {conc.get('top10_pct', 0.0):.1f}%")
    summary.add_row("HHI / effective holdings", f"{conc.get('hhi', 0.0):.3f} / "
                    f"{conc.get('effective_holdings', 0.0):.1f}")
    summary.add_row("Cash reserve", f"{conc.get('cash_weight_pct', 0.0):.1f}%")
    console.print(summary)

    exposure_table = Table(title="Exposure (CAD)", border_style="bright_blue")
    exposure_table.add_column("Dimension", style="bold cyan")
    exposure_table.add_column("Group")
    exposure_table.add_column("Value", justify="right")
    exposure_table.add_column("Weight", justify="right")
    for dimension in ("sector", "country", "currency", "asset_type"):
        for row in (report.get("exposures") or {}).get(dimension) or []:
            exposure_table.add_row(
                dimension.replace("_", " ").title(),
                str(row.get("group")),
                _fmt_money(row.get("value_cad")),
                f"{row.get('pct', 0.0):.1f}%",
            )
    console.print(exposure_table)

    corr = report.get("correlation") or {}
    if corr.get("available"):
        pairs = corr.get("pairs") or []
        if pairs:
            corr_table = Table(
                title=f"Return correlations (top pairs, {corr.get('observations', 0)} days)",
                border_style="bright_blue",
            )
            corr_table.add_column("Pair", style="bold")
            corr_table.add_column("Correlation", justify="right")
            corr_table.add_column("Observations", justify="right")
            for pair in pairs[:10]:
                corr_table.add_row(
                    f"{pair['a']} / {pair['b']}",
                    f"{pair['correlation']:+.2f}",
                    str(pair.get("observations", 0)),
                )
            console.print(corr_table)
        clusters = corr.get("clusters") or []
        if clusters:
            cluster_table = Table(
                title="Correlated clusters (hidden concentration)",
                border_style="bright_blue",
            )
            cluster_table.add_column("Tickers", style="bold")
            cluster_table.add_column("Combined weight", justify="right")
            cluster_table.add_column("Avg correlation", justify="right")
            for cluster in clusters:
                cluster_table.add_row(
                    ", ".join(cluster.get("tickers") or []),
                    f"{cluster.get('combined_weight_pct', 0.0):.1f}%",
                    f"{cluster.get('avg_correlation', 0.0):.2f}",
                )
            console.print(cluster_table)
    else:
        console.print(
            f"[yellow]Correlation unavailable: {corr.get('reason', 'insufficient data')}[/yellow]"
        )

    beta = report.get("beta") or {}
    var = report.get("risk") or {}
    sensitivity = Table(title="Market sensitivity", border_style="bright_blue")
    sensitivity.add_column("Metric", style="bold cyan")
    sensitivity.add_column("Value", justify="right")
    if beta.get("available") and beta.get("portfolio") is not None:
        beta_note = (
            f" (estimated, {beta.get('source', 'weighted')})"
            if beta.get("estimated")
            else " (regression vs benchmark)"
        )
        sensitivity.add_row(
            f"Portfolio beta vs {beta.get('benchmark', 'benchmark')}",
            f"{beta.get('portfolio'):.2f}{beta_note}",
        )
    else:
        sensitivity.add_row(
            "Portfolio beta",
            f"Unavailable — {beta.get('reason', 'insufficient history')}",
        )
    market_stress = next(
        (
            row
            for row in report.get("stress_tests") or []
            if row.get("key") == "market_minus_10"
        ),
        None,
    )
    if market_stress:
        sensitivity.add_row(
            "Estimated loss for market -10%",
            f"{_fmt_money(market_stress.get('pnl_cad'))} "
            f"({market_stress.get('pnl_pct', 0.0):+.2f}%)",
        )
    if var.get("available"):
        sensitivity.add_row(
            "VaR 95% / CVaR 95% (daily, actual weights)",
            f"{var.get('var_95_pct', 0.0):.2f}% / {var.get('cvar_95_pct', 0.0):.2f}% "
            f"(loss {_fmt_money(var.get('var_95_cad'))} / {_fmt_money(var.get('cvar_95_cad'))})",
        )
        sensitivity.add_row(
            "VaR 99% / CVaR 99% (daily, actual weights)",
            f"{var.get('var_99_pct', 0.0):.2f}% / {var.get('cvar_99_pct', 0.0):.2f}% "
            f"(loss {_fmt_money(var.get('var_99_cad'))} / {_fmt_money(var.get('cvar_99_cad'))})",
        )
        sensitivity.add_row(
            "VaR/CVaR history coverage",
            f"{var.get('coverage_pct', 0.0):.1f}% of net worth "
            f"({var.get('observations', 0)} days)",
        )
    else:
        sensitivity.add_row(
            "VaR / CVaR", f"Unavailable — {var.get('reason', 'insufficient history')}"
        )
    drawdown = report.get("drawdown") or {}
    if drawdown.get("max_drawdown_pct") is not None:
        sensitivity.add_row(
            "Max net-worth drawdown (raw snapshots)",
            f"{drawdown.get('max_drawdown_pct', 0.0):.1f}%",
        )
    console.print(sensitivity)

    stress = report.get("stress_tests") or []
    if stress:
        stress_table = Table(
            title="Stress tests (estimates only)",
            border_style="bright_blue",
        )
        stress_table.add_column("Scenario", style="bold")
        stress_table.add_column("P&L (CAD)", justify="right")
        stress_table.add_column("% net worth", justify="right")
        stress_table.add_column("Assumptions", max_width=70)
        for row in stress:
            stress_table.add_row(
                str(row.get("label", "")),
                _fmt_money(row.get("pnl_cad")),
                f"{row.get('pnl_pct', 0.0):+.2f}%",
                str(row.get("assumptions", "")),
            )
        console.print(stress_table)
        console.print(
            "[dim]Stress figures are estimates with stated assumptions, not "
            "forecasts or guarantees.[/dim]"
        )

    if breaches:
        breach_table = Table(
            title=f"Risk limit breaches ({len(breaches)})",
            border_style="red",
        )
        breach_table.add_column("Severity", style="bold")
        breach_table.add_column("Breach", style="bold cyan")
        breach_table.add_column("Current", justify="right")
        breach_table.add_column("Threshold", justify="right")
        breach_table.add_column("Detail")
        for item in breaches:
            unit = item.get("unit", "")
            current = item.get("current")
            limit = item.get("limit")
            current_str = (
                f"{current:.2f}{unit}" if isinstance(current, (int, float)) else str(current)
            )
            limit_str = (
                f"{limit:.2f}{unit}" if isinstance(limit, (int, float)) else str(limit)
            )
            severity = str(item.get("severity", "warning"))
            color = "red" if severity == "critical" else "yellow"
            breach_table.add_row(
                f"[{color}]{severity}[/{color}]",
                str(item.get("label", item.get("key", ""))),
                current_str,
                limit_str,
                str(item.get("message", "")),
            )
        console.print(breach_table)
    else:
        console.print("[green]No configured risk limits breached.[/green]")

    for warning in report.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")

    if check and breaches:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Commands – Backtesting
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Commands – Alerts & intraday monitor (P0.3)
# ---------------------------------------------------------------------------


@app.command("alerts")
def alerts_cmd(
    action: str = typer.Argument(
        "list",
        help=(
            "Action: add, list, remove, pause, resume, test, check, mute, "
            "unmute, quiet-hours, events."
        ),
    ),
    target: Optional[str] = typer.Argument(
        None, help="Rule id for remove, pause, resume or test."
    ),
    ticker: Optional[str] = typer.Option(
        None, "--ticker", "-t", help="Ticker for add (omit for portfolio rules)."
    ),
    rule_type: Optional[str] = typer.Option(
        None, "--type", help="Alert type such as price_above or stop_hit."
    ),
    threshold: Optional[float] = typer.Option(
        None, "--threshold", help="Threshold value for the rule."
    ),
    severity: Optional[str] = typer.Option(
        None, "--severity", help="Severity: info, warning or critical."
    ),
    cooldown: int = typer.Option(
        60, "--cooldown", help="Minutes before the same rule may fire again."
    ),
    note: str = typer.Option("", "--note", help="Optional note stored with the rule."),
    params_json: Optional[str] = typer.Option(
        None, "--params", help="JSON object with extra rule parameters."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="With pause, re-enable the rule instead."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show what would fire without sending or persisting (check/test).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    pull: bool = typer.Option(
        False, "--pull", help="Pull rules/settings/events from Supabase (check)."
    ),
    persist: bool = typer.Option(
        False, "--persist", help="Mirror fired events and rule state (check)."
    ),
    now: Optional[str] = typer.Option(
        None, "--now", help="Override evaluation timestamp (ISO-8601, check)."
    ),
    active_only: bool = typer.Option(
        False, "--active-only", help="Hide paused rules in the list."
    ),
    limit: int = typer.Option(20, "--limit", help="Number of recent events to show."),
    start: Optional[str] = typer.Option(
        None, "--start", help="Quiet-hours start in HH:MM (quiet-hours)."
    ),
    end: Optional[str] = typer.Option(
        None, "--end", help="Quiet-hours end in HH:MM (quiet-hours)."
    ),
    timezone: Optional[str] = typer.Option(
        None, "--timezone", help="IANA timezone for quiet hours (quiet-hours)."
    ),
    clear: bool = typer.Option(
        False, "--clear", help="Clear configured quiet hours (quiet-hours)."
    ),
):
    """Manage alert rules, test delivery, run the intraday check and control mute/quiet hours."""
    action_key = (action or "list").strip().lower().replace("_", "-")
    aliases = {"ls": "list", "rm": "remove", "enable": "resume"}
    action_key = aliases.get(action_key, action_key)
    valid = {
        "add",
        "list",
        "remove",
        "pause",
        "resume",
        "test",
        "check",
        "mute",
        "unmute",
        "quiet-hours",
        "events",
    }
    if action_key not in valid:
        console.print(
            f"[red]Unknown alerts action {action!r}.[/red] "
            f"Valid actions: {', '.join(sorted(valid))}."
        )
        raise typer.Exit(code=1)

    def _rule_id() -> int:
        if target is None or not str(target).strip():
            console.print(f"[red]Rule id required for alerts {action_key}.[/red]")
            raise typer.Exit(code=1)
        try:
            return int(str(target).strip())
        except ValueError:
            console.print(f"[red]Rule id must be an integer, got {target!r}.[/red]")
            raise typer.Exit(code=1) from None

    try:
        if action_key == "add":
            params = None
            if params_json:
                try:
                    parsed = json.loads(params_json)
                except ValueError as exc:
                    raise ValueError(f"--params is not valid JSON: {exc}") from None
                if not isinstance(parsed, dict):
                    raise ValueError("--params must be a JSON object.")
                params = parsed
            rule = alerts.create_rule(
                kind=rule_type or "",
                ticker=ticker,
                threshold=threshold,
                severity=severity,
                cooldown_minutes=cooldown,
                note=note,
                params=params,
            )
            data = alerts.rule_to_dict(rule)
            if as_json:
                typer.echo(json.dumps(data, indent=2, default=str))
                return
            scope = data["ticker"] or "portfolio"
            console.print(
                f"[green]Added alert rule #{data['id']}:[/green] {scope} "
                f"{data['kind']} (threshold {data['threshold_text']}, "
                f"{data['severity']}, cooldown {data['cooldown_minutes']}m, "
                f"enabled={data['enabled']})."
            )
            return

        if action_key == "list":
            rules = alerts.list_rules(include_disabled=not active_only)
            data = [alerts.rule_to_dict(rule) for rule in rules]
            if as_json:
                typer.echo(json.dumps(data, indent=2, default=str))
                return
            if not data:
                console.print("[yellow]No alert rules configured.[/yellow]")
                console.print(
                    "[dim]Add one with: python main.py alerts add --type price_above "
                    "--ticker AAPL --threshold 200[/dim]"
                )
            else:
                table = Table(
                    title=f"Alert Rules ({len(data)})",
                    border_style="bright_blue",
                )
                table.add_column("ID", justify="right")
                table.add_column("Ticker", style="bold cyan")
                table.add_column("Type")
                table.add_column("Threshold", justify="right")
                table.add_column("Severity")
                table.add_column("Cooldown", justify="right")
                table.add_column("Status")
                table.add_column("Last fired")
                table.add_column("Note")
                for item in data:
                    table.add_row(
                        str(item["id"]),
                        str(item["ticker"] or "portfolio"),
                        str(item["kind"]),
                        str(item["threshold_text"]),
                        str(item["severity"]),
                        f"{item['cooldown_minutes']}m",
                        "active" if item["enabled"] else "paused",
                        str(item["last_fired_at"] or "-"),
                        str(item["note"] or ""),
                    )
                console.print(table)
            settings = alerts.load_alert_settings()
            quiet = (
                f"{settings['quiet_start']}-{settings['quiet_end']} "
                f"({settings['timezone']})"
                if settings.get("quiet_start")
                else "off"
            )
            console.print(
                f"[dim]Mute all: {'on' if settings.get('mute_all') else 'off'} | "
                f"Quiet hours: {quiet}[/dim]"
            )
            return

        if action_key == "remove":
            rule_id = _rule_id()
            removed = alerts.remove_rule(rule_id)
            if not removed:
                console.print(f"[red]Alert rule #{rule_id} not found.[/red]")
                raise typer.Exit(code=1)
            if as_json:
                typer.echo(json.dumps({"removed": rule_id}, indent=2))
                return
            console.print(f"[green]Removed alert rule #{rule_id}.[/green]")
            return

        if action_key in ("pause", "resume"):
            rule_id = _rule_id()
            enabled = action_key == "resume" or bool(resume)
            rule = alerts.set_rule_enabled(rule_id, enabled)
            data = alerts.rule_to_dict(rule)
            if as_json:
                typer.echo(json.dumps(data, indent=2, default=str))
                return
            state = "Resumed" if enabled else "Paused"
            console.print(f"[green]{state} alert rule #{rule_id}.[/green]")
            return

        if action_key == "test":
            rule_id = _rule_id()
            result = alerts.test_rule(rule_id, dry_run=dry_run)
            if as_json:
                typer.echo(json.dumps(result, indent=2, default=str))
            else:
                console.print(result["message"])
                delivery = result.get("delivery") or {}
                if dry_run:
                    console.print(
                        "[yellow]Dry run — no notification was sent.[/yellow]"
                    )
                elif result.get("ok"):
                    channels = ", ".join(delivery.get("channels") or [])
                    console.print(
                        f"[green]Test notification delivered"
                        f"{' via ' + channels if channels else ''}.[/green]"
                    )
                elif not delivery.get("attempted"):
                    console.print(
                        "[yellow]No notification channel configured "
                        "(set NOTIFY_WEBHOOK_URL or SMTP_HOST/SMTP_USER/SMTP_PASSWORD).[/yellow]"
                    )
                else:
                    console.print(
                        "[red]Test notification delivery failed.[/red]"
                    )
            if not dry_run and not result.get("ok"):
                raise typer.Exit(code=1)
            return

        if action_key == "check":
            report = alerts.check_alerts(
                now=now,
                dry_run=dry_run,
                pull=pull,
                persist=persist and not dry_run,
            )
            if as_json:
                typer.echo(json.dumps(report, indent=2, default=str))
                return
            if report.get("suppressed"):
                console.print(
                    f"[yellow]Alert check suppressed: {report['suppressed']}.[/yellow]"
                )
                return
            mode = " (dry run)" if dry_run else ""
            console.print(
                f"[bold]Alert check{mode} — {report['checked_at']}[/bold] "
                f"(rules={report['rules_total']}, evaluated={report['evaluated']}, "
                f"triggered={report['triggered']})"
            )
            if report.get("cooldowns"):
                cooled = ", ".join(
                    f"#{item['rule_id']} {item['remaining_minutes']}m"
                    for item in report["cooldowns"]
                )
                console.print(f"[dim]Cooldown skip: {cooled}[/dim]")
            if report.get("skipped"):
                console.print(
                    f"[dim]Market-closed skips: {len(report['skipped'])}[/dim]"
                )
            rows = report.get("would_fire") if dry_run else report.get("fired")
            if rows:
                table = Table(
                    title=(
                        "Would Fire (dry run)" if dry_run else "Fired Alerts"
                    ),
                    border_style="bright_blue",
                )
                table.add_column("Rule", justify="right")
                table.add_column("Ticker", style="bold cyan")
                table.add_column("Type")
                table.add_column("Severity")
                table.add_column("Price", justify="right")
                if not dry_run:
                    table.add_column("Delivered")
                    table.add_column("Channels")
                table.add_column("Message")
                for item in rows:
                    price = item.get("price")
                    price_text = f"{float(price):,.2f}" if price is not None else "-"
                    row = [
                        str(item.get("rule_id", "")),
                        str(item.get("ticker") or "portfolio"),
                        str(item.get("kind") or ""),
                        str(item.get("severity") or ""),
                        price_text,
                    ]
                    if not dry_run:
                        row.extend(
                            [
                                "yes" if item.get("delivered") else "no",
                                ", ".join(item.get("channels") or []) or "-",
                            ]
                        )
                    row.append(str(item.get("message") or ""))
                    table.add_row(*row)
                console.print(table)
                if dry_run:
                    console.print(
                        "[yellow]Dry run — no alerts were sent or recorded.[/yellow]"
                    )
            elif not report.get("triggered"):
                console.print("[dim]No active alert conditions triggered.[/dim]")
            delivery = report.get("delivery")
            if delivery and not dry_run:
                if delivery.get("delivered"):
                    console.print(
                        "[green]Delivered via "
                        f"{', '.join(delivery.get('channels') or []) or 'notification'}."
                        "[/green]"
                    )
                elif delivery.get("attempted"):
                    console.print("[red]Alert delivery failed.[/red]")
                else:
                    console.print(
                        "[yellow]No notification channel configured "
                        "(set NOTIFY_WEBHOOK_URL or SMTP_HOST/SMTP_USER/SMTP_PASSWORD).[/yellow]"
                    )
            for warning in report.get("warnings") or []:
                console.print(f"[yellow]! {warning}[/yellow]")
            return

        if action_key in ("mute", "unmute"):
            desired = action_key == "mute"
            settings = alerts.update_alert_settings({"mute_all": desired})
            if as_json:
                typer.echo(json.dumps(settings, indent=2, default=str))
                return
            console.print(
                "[green]All alerts muted.[/green]"
                if desired
                else "[green]Alerts unmuted.[/green]"
            )
            return

        if action_key == "quiet-hours":
            if clear:
                updates: dict[str, Any] = {"quiet_start": "", "quiet_end": ""}
                if timezone is not None:
                    updates["timezone"] = timezone
            else:
                if not start or not end:
                    raise ValueError(
                        "Quiet hours require both --start HH:MM and --end HH:MM "
                        "(or pass --clear)."
                    )
                updates = {"quiet_start": start, "quiet_end": end}
                if timezone is not None:
                    updates["timezone"] = timezone
            settings = alerts.update_alert_settings(updates)
            if as_json:
                typer.echo(json.dumps(settings, indent=2, default=str))
                return
            if settings.get("quiet_start"):
                console.print(
                    f"[green]Quiet hours: {settings['quiet_start']}–"
                    f"{settings['quiet_end']} ({settings['timezone']}).[/green]"
                )
            else:
                console.print("[green]Quiet hours cleared.[/green]")
            return

        if action_key == "events":
            events = alerts.recent_events(limit=max(1, int(limit)))
            if as_json:
                typer.echo(json.dumps(events, indent=2, default=str))
                return
            if not events:
                console.print("[yellow]No alert events recorded yet.[/yellow]")
                return
            table = Table(
                title=f"Recent Alert Events ({len(events)})",
                border_style="bright_blue",
            )
            table.add_column("Time", style="cyan")
            table.add_column("Rule", justify="right")
            table.add_column("Ticker", style="bold cyan")
            table.add_column("Type")
            table.add_column("Severity")
            table.add_column("Price", justify="right")
            table.add_column("Delivered")
            table.add_column("Channels")
            table.add_column("Message")
            for item in events:
                price = item.get("price")
                table.add_row(
                    str(item.get("fired_at") or ""),
                    str(item.get("rule_id") or "-"),
                    str(item.get("ticker") or "portfolio"),
                    str(item.get("kind") or ""),
                    str(item.get("severity") or ""),
                    f"{float(price):,.2f}" if price is not None else "-",
                    "yes" if item.get("delivered") else "no",
                    ", ".join(item.get("channels") or []) or "-",
                    str(item.get("message") or ""),
                )
            console.print(table)
            return
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None


# ---------------------------------------------------------------------------
# Commands – Calendar (earnings / dividends / macro)
# ---------------------------------------------------------------------------


@app.command("calendar")
def calendar_cmd(
    days: int = typer.Option(
        14,
        "--days",
        "-d",
        help="Look-ahead window in days (0 = today only).",
    ),
    tickers: Optional[str] = typer.Option(
        None,
        "--tickers",
        "-t",
        help=(
            "Comma-separated tickers (default: holdings + watchlist). "
            "Pass '' for macro events only."
        ),
    ),
    no_macro: bool = typer.Option(
        False,
        "--no-macro",
        help="Exclude the curated FOMC / CPI / GDP / jobs-report schedule.",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
):
    """Earnings, dividend, split and macro event calendar."""
    if days < 0:
        console.print("[red]--days must be zero or positive.[/red]")
        raise typer.Exit(code=1)
    if tickers is not None:
        ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    else:
        ticker_list = event_calendar.default_tickers()

    try:
        with console.status("[bold cyan]Building event calendar...[/bold cyan]"):
            report = event_calendar.build_calendar(
                ticker_list,
                days=days,
                include_macro=not no_macro,
            )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str))
        return

    events = report.get("events") or []
    if events:
        table = Table(
            title=(
                f"Calendar — {report['start']} → {report['end']} "
                f"({days}d, {len(events)} event(s))"
            ),
            border_style="bright_blue",
        )
        table.add_column("Date", style="cyan")
        table.add_column("Days", justify="right")
        table.add_column("Type")
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Flag")
        table.add_column("Detail")
        for event in events:
            table.add_row(
                str(event.get("date") or ""),
                f"{int(event.get('days_away', 0))}d",
                str(event.get("label") or ""),
                str(event.get("ticker") or "Macro"),
                str(event.get("flag") or ""),
                str(event.get("detail") or ""),
            )
        console.print(table)
    else:
        console.print(
            f"[yellow]No events between {report['start']} and {report['end']}.[/yellow]"
        )

    try:
        block_days = float(
            config.load_risk_settings().get("earnings_block_days", 0.0) or 0.0
        )
        if block_days > 0 and not no_macro:
            console.print(
                f"[dim]Earnings buy block active: new buys blocked "
                f"{block_days:g}d before earnings (override: plan --ignore-earnings).[/dim]"
            )
    except Exception:
        pass
    for warning in report.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")
    console.print(
        "[dim]Corporate dates are Yahoo Finance estimates; macro releases follow "
        "the Federal Reserve, BLS and BEA published schedules.[/dim]"
    )


def _fmt_backtest_pct(value: Any, signed: bool = True) -> str:
    if value is None:
        return "N/A"
    number = float(value)
    return f"{number:+.2f}%" if signed else f"{number:.2f}%"


def _fmt_backtest_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


@app.command("backtest")
def backtest_cmd(
    strategy: str = typer.Option(
        "conviction",
        "--strategy",
        "-s",
        help="Signal source: conviction, top-buys or trade-plans.",
    ),
    start: Optional[str] = typer.Option(
        None,
        "--start",
        help="ISO start date (default: 365 days before --end).",
    ),
    end: Optional[str] = typer.Option(
        None,
        "--end",
        help="ISO end date (default: today).",
    ),
    rebalance: str = typer.Option(
        "weekly",
        "--rebalance",
        help="Rebalance cadence: daily, weekly or monthly.",
    ),
    top: int = typer.Option(
        10,
        "--top",
        help="Number of top-ranked signals to hold.",
    ),
    benchmark: Optional[str] = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Benchmark ticker (default: VFV.TO, then SPY, then XIU.TO).",
    ),
    min_score: float = typer.Option(
        0.0,
        "--min-score",
        help="Minimum signal score required for selection.",
    ),
    commission_bps: float = typer.Option(
        10.0,
        "--commission-bps",
        help="Commission in basis points of trade notional.",
    ),
    commission_per_trade: float = typer.Option(
        0.0,
        "--commission-per-trade",
        help="Flat commission per executed trade.",
    ),
    slippage_bps: float = typer.Option(
        5.0,
        "--slippage-bps",
        help="Slippage in basis points per side.",
    ),
    fx_spread_bps: float = typer.Option(
        10.0,
        "--fx-spread-bps",
        help="FX spread in basis points per side on non-CAD tickers.",
    ),
    cash_rate: float = typer.Option(
        0.0,
        "--cash-rate",
        help="Annual cash interest rate (decimal, e.g. 0.03).",
    ),
    risk_free_rate: float = typer.Option(
        0.0,
        "--risk-free-rate",
        help="Annual risk-free rate used for Sharpe/Sortino/alpha.",
    ),
    source: str = typer.Option(
        "auto",
        "--source",
        help="Price/signal source for conviction: auto, supabase or local.",
    ),
    live: bool = typer.Option(
        True,
        "--live/--no-live",
        help="Allow best-effort live yfinance fallback when stored bars are missing.",
    ),
    walk_forward: bool = typer.Option(
        False,
        "--walk-forward",
        help="Rolling train/test parameter selection instead of one fixed top-N.",
    ),
    top_grid: str = typer.Option(
        "5,10,15",
        "--top-grid",
        help="Comma-separated top-N candidates for walk-forward selection.",
    ),
    train_days: int = typer.Option(
        126,
        "--train-days",
        help="Training window in trading days for walk-forward.",
    ),
    test_days: int = typer.Option(
        21,
        "--test-days",
        help="Test window in trading days for walk-forward.",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON."
    ),
):
    """Event-driven long-only backtest with costs, benchmark and walk-forward."""
    from src import backtest as backtest_mod

    if strategy not in backtest_mod.VALID_STRATEGIES:
        console.print(
            f"[red]Unknown strategy '{strategy}'. Choose one of "
            f"{', '.join(backtest_mod.VALID_STRATEGIES)}.[/red]"
        )
        raise typer.Exit(code=1)

    try:
        end_date = date.fromisoformat(end) if end else date.today()
        start_date = (
            date.fromisoformat(start)
            if start
            else end_date - timedelta(days=365)
        )
    except ValueError:
        console.print("[red]Dates must use ISO format YYYY-MM-DD.[/red]")
        raise typer.Exit(code=1)
    if start_date > end_date:
        console.print("[red]--start must be on or before --end.[/red]")
        raise typer.Exit(code=1)

    try:
        grid = tuple(
            int(part.strip()) for part in top_grid.split(",") if part.strip()
        )
    except ValueError:
        console.print("[red]--top-grid must be comma-separated integers.[/red]")
        raise typer.Exit(code=1)
    if walk_forward and (not grid or any(value < 1 for value in grid)):
        console.print("[red]--top-grid must contain positive integers.[/red]")
        raise typer.Exit(code=1)

    try:
        settings = backtest_mod.BacktestConfig(
            top_n=top,
            rebalance=rebalance,
            min_score=min_score,
            commission_bps=commission_bps,
            commission_per_trade=commission_per_trade,
            slippage_bps=slippage_bps,
            fx_spread_bps=fx_spread_bps,
            cash_annual_rate=cash_rate,
            risk_free_rate=risk_free_rate,
        )
        with console.status("[bold cyan]Running backtest...[/bold cyan]"):
            data = backtest_mod.load_backtest_data(
                strategy,
                start_date,
                end_date,
                benchmark=benchmark,
                source=source,
                allow_live=live,
            )
            extra_warnings = list(data.get("warnings") or [])
            if walk_forward:
                report = backtest_mod.walk_forward_backtest(
                    data.get("signals") or [],
                    data.get("prices") or {},
                    data.get("benchmark_bars") or [],
                    start_date,
                    end_date,
                    settings,
                    strategy=strategy,
                    benchmark_symbol=data.get("benchmark") or "",
                    top_grid=grid,
                    train_days=train_days,
                    test_days=test_days,
                    extra_warnings=extra_warnings,
                )
            else:
                report = backtest_mod.run_backtest(
                    data.get("signals") or [],
                    data.get("prices") or {},
                    data.get("benchmark_bars") or [],
                    start_date,
                    end_date,
                    settings,
                    strategy=strategy,
                    benchmark_symbol=data.get("benchmark") or "",
                    extra_warnings=extra_warnings,
                )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    has_curve = bool(report.get("equity_curve"))
    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str))
        if not has_curve:
            raise typer.Exit(code=1)
        return

    metrics = report.get("metrics") or {}
    title = (
        f"Backtest — {report.get('strategy')} | "
        f"{report.get('start')} → {report.get('end')}"
    )
    summary = Table(title=title, border_style="bright_blue")
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("Final value", _fmt_money(metrics.get("final_value")))
    summary.add_row(
        "Total return", _fmt_backtest_pct(metrics.get("total_return_pct"))
    )
    summary.add_row("CAGR", _fmt_backtest_pct(metrics.get("cagr_pct")))
    summary.add_row(
        "Volatility (ann.)",
        _fmt_backtest_pct(metrics.get("volatility_pct"), signed=False),
    )
    summary.add_row("Sharpe", _fmt_backtest_num(metrics.get("sharpe")))
    summary.add_row("Sortino", _fmt_backtest_num(metrics.get("sortino")))
    summary.add_row(
        "Max drawdown",
        _fmt_backtest_pct(metrics.get("max_drawdown_pct")),
    )
    summary.add_row("Calmar", _fmt_backtest_num(metrics.get("calmar")))
    summary.add_row(
        "Hit rate (closed trades)",
        _fmt_backtest_pct(metrics.get("hit_rate_pct"), signed=False),
    )
    summary.add_row(
        "Turnover (ann., one-way)",
        _fmt_backtest_num(metrics.get("turnover")),
    )
    summary.add_row(
        "Average exposure",
        _fmt_backtest_pct(metrics.get("exposure_pct"), signed=False),
    )
    summary.add_row(
        f"Benchmark ({report.get('benchmark') or 'none'})",
        _fmt_backtest_pct(metrics.get("benchmark_return_pct")),
    )
    summary.add_row(
        "Excess return", _fmt_backtest_pct(metrics.get("excess_return_pct"))
    )
    summary.add_row("Alpha (ann.)", _fmt_backtest_pct(metrics.get("alpha_pct")))
    summary.add_row("Beta", _fmt_backtest_num(metrics.get("beta")))
    summary.add_row("Cash return", _fmt_backtest_pct(metrics.get("cash_return_pct")))
    summary.add_row("Fees paid", _fmt_money(metrics.get("fees_paid")))
    summary.add_row(
        "Execution cost (slippage/FX)",
        _fmt_money(metrics.get("execution_cost")),
    )
    summary.add_row("Closed trades", str(metrics.get("closed_trades", 0)))
    summary.add_row("Rebalances", str(metrics.get("rebalances", 0)))
    summary.add_row("Signal dates", str(metrics.get("signal_dates", 0)))
    summary.add_row("Trading days", str(metrics.get("trading_days", 0)))
    console.print(summary)
    console.print(
        f"[dim]${metrics.get('initial_capital', 0):,.2f} initial · "
        f"top {report.get('top_n')} · {report.get('rebalance')} rebalance · "
        f"{len(report.get('trades') or [])} trade(s)[/dim]"
    )

    folds = report.get("folds") or []
    if folds:
        fold_table = Table(
            title="Walk-forward folds (out-of-sample)", border_style="bright_blue"
        )
        fold_table.add_column("Fold", justify="right")
        fold_table.add_column("Train")
        fold_table.add_column("Test")
        fold_table.add_column("Selected top", justify="right")
        fold_table.add_column("Test return", justify="right")
        fold_table.add_column("Test Sharpe", justify="right")
        for fold in folds:
            fold_table.add_row(
                str(fold.get("fold")),
                f"{fold.get('train_start')} → {fold.get('train_end')}",
                f"{fold.get('test_start')} → {fold.get('test_end')}",
                str(fold.get("selected_top_n")),
                _fmt_backtest_pct(fold.get("test_return_pct")),
                _fmt_backtest_num(fold.get("test_sharpe")),
            )
        console.print(fold_table)

    trades = report.get("trades") or []
    if trades:
        trade_table = Table(
            title="Trades (first 25)", border_style="bright_blue"
        )
        trade_table.add_column("Date")
        trade_table.add_column("Ticker", style="bold")
        trade_table.add_column("Side")
        trade_table.add_column("Shares", justify="right")
        trade_table.add_column("Fill", justify="right")
        trade_table.add_column("Fees", justify="right")
        trade_table.add_column("Realized P&L", justify="right")
        for trade in trades[:25]:
            side = str(trade.get("side", ""))
            color = "green" if side == "buy" else "red"
            realized = trade.get("realized_pnl")
            trade_table.add_row(
                str(trade.get("date")),
                str(trade.get("ticker")),
                f"[{color}]{side}[/{color}]",
                f"{float(trade.get('shares', 0.0)):,.4f}",
                f"{float(trade.get('fill_price', 0.0)):,.4f}",
                _fmt_money(trade.get("fees")),
                "—" if realized is None else _fmt_money(realized),
            )
        console.print(trade_table)
        if len(trades) > 25:
            console.print(f"[dim]... {len(trades) - 25} more trade(s) in --json.[/dim]")

    for warning in report.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")
    for assumption in report.get("assumptions") or []:
        console.print(f"[dim]· {assumption}[/dim]")
    if not has_curve:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Commands – Email Newsletter
# ---------------------------------------------------------------------------


@app.command("newsletter")
def send_newsletter(
    send: bool = typer.Option(
        True,
        "--send/--no-send",
        help="Actually send the email (default). With --no-send, only write the HTML preview.",
    ),
    force_preview: bool = typer.Option(
        False,
        "--preview",
        "-p",
        help="Force writing the HTML preview to data/ even when SMTP is configured.",
    ),
    plan: bool = typer.Option(
        True,
        "--plan/--no-plan",
        help="Include the AI investment plan (uses Gemini; falls back to rules).",
    ),
):
    """Build and email today's daily newsletter.

    Scores every holding/watchlist ticker (same engine as ``brief``), pulls in
    market news, portfolio stats and fundamentals, then sends a professionally
    formatted HTML digest to EMAIL_TO (default 080.abae@gmail.com) via SMTP.
    Requires SMTP_HOST/SMTP_PORT/SMTP_USER/SMTP_PASSWORD in the environment;
    without them the HTML is written to data/newsletter_<date>.html instead.

    The email also includes an AI investment plan built from the live portfolio,
    total combined cash, today's headlines and stock-status distance-from-ATH
    data. Use ``--no-plan`` to skip it.
    """
    with console.status("[bold green]Assembling today's newsletter...[/bold green]"):
        ok = newsletter.run_newsletter(send=send, preview=force_preview, include_plan=plan)
    if not ok:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Commands – AI Chat Advisor
# ---------------------------------------------------------------------------


@app.command(name="advisor-chat")
def advisor_chat(
    ticker: str = typer.Argument(..., help="Ticker to analyze (e.g., VISA.NE, AAPL)"),
    question: str = typer.Option(
        None, "--question", "-q", help="Specific question about the stock"
    ),
):
    """AI chat advisor for buy/sell/hold recommendations on your positions."""
    from src import chat_advisor

    console.print(
        Panel.fit(
            f"[bold cyan]AI Advisor Chat[/bold cyan] | Analyzing [bold]{ticker.upper()}[/bold]",
            border_style="cyan",
        )
    )
    console.print()
    with console.status(
        "[bold cyan]Gathering position data, fundamentals & technicals...[/bold cyan]"
    ):
        advice = chat_advisor.chat_advice(ticker, question)
    console.print(Markdown(advice))
    console.print()
    console.print(
        Panel.fit(
            "[dim]This is not financial advice. Always do your own research and consult a qualified advisor.[/dim]",
            border_style="dim",
        )
    )


# ---------------------------------------------------------------------------
# Commands – Paper trading / shadow portfolio (P2.2)
# ---------------------------------------------------------------------------

paper_app = typer.Typer(
    help=(
        "Paper trading / shadow portfolio: forward-test the same plans, sizing "
        "and alerts without real money. Paper accounts are excluded from real "
        "net worth, snapshots, sync and reports."
    )
)
app.add_typer(paper_app, name="paper")


def _parse_iso_date_option(value: str | None, label: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        console.print(
            f"[red]Invalid {label} date {value!r}. Use ISO format (YYYY-MM-DD).[/red]"
        )
        raise typer.Exit(code=1) from None


@paper_app.command("init")
def paper_init_cmd(
    account: Optional[str] = typer.Option(
        None, "--account", "-a", help="Paper account name (default: PAPER)."
    ),
    cash: Optional[float] = typer.Option(
        None, "--cash", help="Virtual starting cash (default: paper_virtual_cash)."
    ),
    currency: Optional[str] = typer.Option(
        None, "--currency", help="Account currency: CAD or USD."
    ),
    benchmark: Optional[str] = typer.Option(
        None, "--benchmark", "-b", help="Benchmark ticker for comparisons."
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Archive the existing paper account and start a fresh one.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Create the paper account with virtual cash (idempotent unless --reset)."""
    try:
        result = paper.init_paper(
            account=account,
            cash=cash,
            currency=currency,
            benchmark=benchmark,
            reset=reset,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    if result["created"]:
        title = "Paper account created"
        if result.get("archived"):
            title = f"Paper account reset (archived {result['archived']})"
        console.print(
            Panel(
                f"Account: [bold cyan]{result['account']}[/bold cyan]\n"
                f"Virtual cash: {_fmt_money(result['virtual_cash'])} "
                f"{result['currency']}\n"
                f"Benchmark: [bold]{result['benchmark']}[/bold]\n"
                "Paper accounts are excluded from real net worth, snapshots, "
                "sync and performance reports.",
                title=title,
                border_style="green",
            )
        )
        console.print(
            "[dim]Next: 'paper run' to generate and execute the same trade "
            "plans in the shadow account, then 'paper status' / "
            "'paper compare'.[/dim]"
        )
    else:
        console.print(
            f"[yellow]Paper account {result['account']} already exists "
            "(use --reset to archive and start fresh).[/yellow]"
        )


@paper_app.command("status")
def paper_status_cmd(
    account: Optional[str] = typer.Option(
        None, "--account", "-a", help="Paper account name (default: first paper account)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    require_eligible: bool = typer.Option(
        False,
        "--require-eligible",
        help="Exit non-zero unless the promotion gate is met (for automation).",
    ),
):
    """Show paper portfolio value, returns, positions and promotion eligibility."""
    status = paper.paper_status(account=account)
    if as_json:
        typer.echo(json.dumps(status, indent=2, default=str))
        if require_eligible and not status.get("eligible"):
            raise typer.Exit(code=1)
        return
    if not status.get("exists"):
        console.print(
            f"[yellow]No paper account '{status['account']}'. "
            "Run 'paper init' first.[/yellow]"
        )
        if require_eligible:
            raise typer.Exit(code=1)
        return

    summary = Table(
        title=f"Paper Portfolio — {status['account']}",
        border_style="bright_blue",
    )
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("Currency", str(status.get("currency") or "CAD"))
    summary.add_row("Started", str(status.get("start_date") or "—"))
    summary.add_row(
        "Track record",
        f"{status['days']}d / {status['min_days']}d required",
    )
    summary.add_row(
        "Promotion gate",
        "[green]eligible[/green]"
        if status.get("eligible")
        else "[yellow]not yet[/yellow]",
    )
    summary.add_row(
        "Gate checks",
        f"history {'yes' if status.get('days_gate_met') else 'no'} · "
        f"positive return {'yes' if status.get('return_gate_met') else 'no'}",
    )
    summary.add_row("Net worth (CAD)", _fmt_money(status.get("net_worth_cad")))
    summary.add_row("Cash (CAD)", _fmt_money(status.get("cash_cad")))
    summary.add_row("Invested (CAD)", _fmt_money(status.get("invested_cad")))
    summary.add_row(
        "Unrealized P&L",
        f"{_fmt_money(status.get('unrealized_pnl_cad'))} "
        f"({_fmt_signed_pct(status.get('unrealized_pnl_pct'))})",
    )
    summary.add_row(
        "Total return",
        f"{_fmt_money(status.get('total_return_cad'))} "
        f"({_fmt_signed_pct(status.get('total_return_pct'))})",
    )
    summary.add_row("Day change (CAD)", _fmt_money(status.get("day_chg_cad")))
    summary.add_row(
        "Net contributions (CAD)", _fmt_money(status.get("net_contributions_cad"))
    )
    summary.add_row("Benchmark", str(status.get("benchmark") or "—"))
    summary.add_row(
        "Costs",
        f"{status.get('commission_bps', 0):g} bps commission + "
        f"{status.get('slippage_bps', 0):g} bps slippage + "
        f"{status.get('fx_spread_bps', 0):g} bps FX spread (cross-currency)",
    )
    pnl = status.get("pnl") or {}
    if pnl and "error" not in pnl:
        summary.add_row(
            "Ledger P&L reconciles",
            "[green]yes[/green]" if pnl.get("reconciles") else "[yellow]check[/yellow]",
        )
    console.print(summary)

    rows = status.get("positions") or []
    if rows:
        table = Table(title="Paper Holdings", border_style="bright_blue")
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Shares", justify="right")
        table.add_column("Avg price", justify="right")
        table.add_column("Price", justify="right")
        table.add_column("Value (CAD)", justify="right")
        table.add_column("Return (CAD)", justify="right")
        table.add_column("Return %", justify="right")
        for row in rows:
            table.add_row(
                str(row.get("ticker")),
                f"{float(row.get('shares') or 0):g}",
                f"{float(row.get('avg_price') or 0):,.2f}",
                f"{float(row.get('price_account') or row.get('price') or 0):,.2f}",
                _fmt_money(row.get("value_cad")),
                _fmt_money(row.get("return_cad")),
                _fmt_signed_pct(row.get("return_pct")),
            )
        console.print(table)
    else:
        console.print("[dim]No paper holdings yet.[/dim]")

    if not status.get("snapshots_ready"):
        console.print(
            "[dim]Daily paper snapshots are logged by 'paper run'; TWR in "
            "'paper compare' needs at least two days.[/dim]"
        )
    if status.get("eligible"):
        console.print(
            "[green]Paper account meets the forward-test gate "
            "(positive return over the minimum period).[/green]"
        )
    else:
        remaining = status.get("days_remaining")
        suffix = (
            f" ({remaining} day{'s' if remaining != 1 else ''} remaining)"
            if remaining
            else ""
        )
        console.print(
            "[dim]Promotion gate requires a positive total return after "
            f"{status['min_days']} days of paper history{suffix}.[/dim]"
        )
    if require_eligible and not status.get("eligible"):
        console.print("[red]Paper promotion gate is not met.[/red]")
        raise typer.Exit(code=1)


@paper_app.command("run")
def paper_run_cmd(
    account: Optional[str] = typer.Option(
        None,
        "--account",
        "-a",
        help=(
            "Paper account name (default: first paper account for technical; "
            "TRADE_PLAN for trade-plan source; PREDICTIONS for predictions source)."
        ),
    ),
    source: str = typer.Option(
        "technical",
        "--source",
        help=(
            "Plan source: 'technical' builds paper-scoped technical plans; "
            "'trade-plan' mirrors the day's persisted daily brief trade plans; "
            "'predictions' tracks the imported quant-alg prediction consensus."
        ),
    ),
    tickers: Optional[str] = typer.Option(
        None,
        "--tickers",
        "-t",
        help="Comma-separated tickers for technical plans (default: holdings + watchlist).",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help=(
            "Maximum prediction tickers to plan (default: 10, strongest "
            "consensus first)."
        ),
    ),
    watchlist: bool = typer.Option(
        True,
        "--watchlist/--no-watchlist",
        help="Include watchlist tickers in the default plan universe.",
    ),
    remote_watchlist: bool = typer.Option(
        False,
        "--remote-watchlist/--no-remote-watchlist",
        help="Also merge the Supabase-mirrored watchlist (used by CI).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show executions without writing trades."
    ),
    ignore_earnings: bool = typer.Option(
        False,
        "--ignore-earnings",
        help="Override the earnings blackout for shadow buys.",
    ),
    trade_date: Optional[str] = typer.Option(
        None,
        "--date",
        help="Trade date in ISO format (default: today).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Execute a daily paper cycle from technical plans or the daily trade plan."""
    day = _parse_iso_date_option(trade_date, "--date")
    ticker_list = (
        [part.strip() for part in tickers.split(",") if part.strip()]
        if tickers
        else None
    )
    try:
        with console.status("[bold cyan]Running paper cycle...[/bold cyan]"):
            result = paper.run_paper(
                account=account,
                tickers=ticker_list,
                include_watchlist=watchlist,
                remote_watchlist=remote_watchlist,
                dry_run=dry_run,
                trade_date=day,
                ignore_earnings=ignore_earnings,
                source=source,
                limit=limit,
            )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    is_trade_plan = result.get("source") == paper.RUN_SOURCE_TRADE_PLAN
    is_predictions = result.get("source") == paper.RUN_SOURCE_PREDICTIONS
    mode = " (dry run)" if result.get("dry_run") else ""
    context = result.get("context") or {}
    if is_trade_plan:
        run_label = "Trade-plan paper run"
    elif is_predictions:
        run_label = "Prediction paper run"
    else:
        run_label = "Paper run"
    console.print(
        f"[bold]{run_label}{mode} — {result['account']} · {result['trade_date']}[/bold] "
        f"(net worth {_fmt_money(context.get('net_worth_cad'))}, "
        f"cash {_fmt_money(context.get('cash_cad'))})"
    )
    for warning in result.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")

    plans = result.get("plans") or []
    if plans:
        plan_title = (
            f"Daily Trade Plans ({len(plans)})"
            if is_trade_plan
            else (
                f"Prediction Plans ({len(plans)})"
                if is_predictions
                else f"Shadow Plans ({len(plans)})"
            )
        )
        plan_table = Table(
            title=plan_title,
            border_style="bright_blue",
        )
        plan_table.add_column("Ticker", style="bold cyan")
        plan_table.add_column("Action")
        plan_table.add_column("Price", justify="right")
        plan_table.add_column("Shares", justify="right")
        plan_table.add_column("Accepted")
        for plan in plans:
            action = str(plan.get("action") or "")
            style = _plan_action_style(action)
            price = plan.get("price")
            currency = plan.get("currency") or ""
            plan_table.add_row(
                str(plan.get("ticker") or ""),
                f"[{style}]{action}[/{style}]",
                f"{float(price):,.2f} {currency}" if price is not None else "—",
                str(plan.get("suggested_shares", 0)),
                "yes" if plan.get("accepted") else "no",
            )
            for warning in plan.get("warnings") or []:
                console.print(
                    f"[yellow]! {plan.get('ticker')}: {warning}[/yellow]"
                )
        console.print(plan_table)
    else:
        if is_trade_plan:
            empty_plan_text = "No daily trade plans found for this date."
        elif is_predictions:
            empty_plan_text = "No prediction plans for this date."
        else:
            empty_plan_text = "No plans generated for the paper universe."
        console.print(f"[dim]{empty_plan_text}[/dim]")

    executions = result.get("executions") or []
    if executions:
        if is_trade_plan:
            exec_title = "Trade-plan Executions"
        elif is_predictions:
            exec_title = "Prediction Executions"
        else:
            exec_title = "Shadow Executions"
        exec_table = Table(
            title=exec_title,
            border_style="bright_blue",
        )
        exec_table.add_column("Ticker", style="bold cyan")
        exec_table.add_column("Plan")
        exec_table.add_column("Side")
        exec_table.add_column("Status")
        exec_table.add_column("Shares", justify="right")
        exec_table.add_column("Fill", justify="right")
        exec_table.add_column("Fee", justify="right")
        exec_table.add_column("Notional (CAD)", justify="right")
        exec_table.add_column("Reason")
        status_colors = {
            "executed": "green",
            "would_execute": "cyan",
            "duplicate": "dim",
            "skipped": "yellow",
            "ignored": "dim",
            "error": "red",
        }
        for item in executions:
            status_text = str(item.get("status") or "")
            color = status_colors.get(status_text, "white")
            side = str(item.get("side") or "")
            side_text = (
                f"[{'green' if side == 'buy' else 'red'}]{side}[/]"
                if side
                else "—"
            )
            price = item.get("price")
            exec_table.add_row(
                str(item.get("ticker") or ""),
                str(item.get("action") or ""),
                side_text,
                f"[{color}]{status_text}[/{color}]",
                str(item.get("shares") or 0),
                f"{float(price):,.2f}" if price is not None else "—",
                _fmt_money(item.get("fee")),
                _fmt_money(item.get("notional_account")),
                str(item.get("reason") or ""),
            )
        console.print(exec_table)

    snapshot = result.get("snapshot")
    if snapshot:
        console.print(
            f"[dim]Post-run paper net worth: {_fmt_money(snapshot.get('net_worth'))} CAD · "
            f"cash {_fmt_money(snapshot.get('cash'))} CAD[/dim]"
        )
    elif result.get("dry_run"):
        console.print("[yellow]Dry run — no trades or snapshots were recorded.[/yellow]")


def _fmt_signed_money(value: float | None) -> str:
    if value is None:
        return "[dim]—[/dim]"
    color = "green" if value >= 0 else "red"
    sign = "+" if value >= 0 else "-"
    return f"[{color}]{sign}${abs(value):,.2f}[/{color}]"


def _print_paper_compare_diff(result: dict) -> None:
    diff = result.get("diff")
    if not isinstance(diff, dict):
        return
    if not diff.get("has_previous"):
        captured = result.get("capture") or {}
        if captured.get("captured"):
            console.print(
                f"[dim]Captured first compare snapshot for "
                f"{diff.get('current_captured_on')} — future runs will show "
                "changes since this baseline.[/dim]"
            )
        return
    previous_on = diff.get("previous_captured_on")
    days_between = diff.get("days_between", 0)
    metrics = diff.get("metrics") or {}
    metric_rows = [
        ("paper_twr", "Paper TWR", "pct"),
        ("real_twr", "Real TWR", "pct"),
        ("benchmark_total_return", "Benchmark return", "pct"),
        ("paper_vs_real", "Paper minus real", "pct"),
        ("paper_excess_return", "Paper excess", "pct"),
        ("real_excess_return", "Real excess", "pct"),
        ("paper_max_drawdown", "Paper max drawdown", "pct"),
        ("real_max_drawdown", "Real max drawdown", "pct"),
        ("benchmark_max_drawdown", "Benchmark max drawdown", "pct"),
        ("paper_xirr", "Paper XIRR", "pct"),
        ("real_xirr", "Real XIRR", "pct"),
        ("paper_net_pnl_cad", "Paper net P&L", "money"),
        ("real_net_pnl_cad", "Real net P&L", "money"),
    ]

    def _pct_text(value) -> str:
        if value is None:
            return "[dim]—[/dim]"
        return _fmt_signed_pct(float(value) * 100.0)

    def _pp_text(value) -> str:
        if value is None:
            return "[dim]—[/dim]"
        color = "green" if value >= 0 else "red"
        return f"[{color}]{float(value) * 100.0:+.2f} pp[/{color}]"

    diff_table = Table(
        title=(
            f"Changes since {previous_on} ({days_between} "
            f"day{'s' if days_between != 1 else ''} ago)"
        ),
        border_style="bright_blue",
    )
    diff_table.add_column("Metric", style="bold cyan")
    diff_table.add_column("Previous", justify="right")
    diff_table.add_column("Current", justify="right")
    diff_table.add_column("Change", justify="right")
    added_row = False
    for key, label, kind in metric_rows:
        item = metrics.get(key) or {}
        prev_value = item.get("previous")
        cur_value = item.get("current")
        delta = item.get("delta")
        if prev_value is None and cur_value is None:
            continue
        if kind == "money":
            prev_text = _fmt_money(prev_value)
            cur_text = _fmt_money(cur_value)
            delta_text = _fmt_signed_money(delta)
        else:
            prev_text = _pct_text(prev_value)
            cur_text = _pct_text(cur_value)
            delta_text = _pp_text(delta)
        diff_table.add_row(label, prev_text, cur_text, delta_text)
        added_row = True
    if added_row:
        console.print(diff_table)

    reconcile_parts = []
    for key, label in (
        ("paper_pnl_reconciles", "paper"),
        ("real_pnl_reconciles", "real"),
    ):
        item = metrics.get(key) or {}
        if item.get("current") is not None:
            prev_ok = "yes" if item.get("previous") else "no"
            cur_ok = "yes" if item.get("current") else "no"
            reconcile_parts.append(f"{label} {prev_ok}→{cur_ok}")
    if reconcile_parts:
        console.print(f"[dim]P&L reconciles: {', '.join(reconcile_parts)}[/dim]")

    holdings_rows: list[tuple[str, str, str, str, str, str]] = []
    holdings = diff.get("holdings") or {}
    for side, label in (("paper", "Paper"), ("real", "Real")):
        change = holdings.get(side) or {}
        for item in change.get("added") or []:
            shares = float(item.get("shares") or 0)
            holdings_rows.append(
                (
                    label,
                    str(item.get("ticker") or ""),
                    "[green]added[/green]",
                    "[dim]—[/dim]",
                    f"{shares:g}",
                    f"[green]+{shares:g}[/green]",
                )
            )
        for item in change.get("removed") or []:
            shares = float(item.get("shares") or 0)
            holdings_rows.append(
                (
                    label,
                    str(item.get("ticker") or ""),
                    "[red]removed[/red]",
                    f"{shares:g}",
                    "[dim]—[/dim]",
                    f"[red]-{shares:g}[/red]",
                )
            )
        for item in change.get("changed") or []:
            prev_shares = float(item.get("previous_shares") or 0)
            cur_shares = float(item.get("current_shares") or 0)
            delta = float(item.get("delta_shares") or 0)
            color = "green" if delta >= 0 else "red"
            holdings_rows.append(
                (
                    label,
                    str(item.get("ticker") or ""),
                    "changed",
                    f"{prev_shares:g}",
                    f"{cur_shares:g}",
                    f"[{color}]{delta:+g}[/{color}]",
                )
            )
    if holdings_rows:
        holdings_table = Table(
            title=f"Holdings changes since {previous_on}",
            border_style="bright_blue",
        )
        holdings_table.add_column("Side", style="bold cyan")
        holdings_table.add_column("Ticker", style="bold cyan")
        holdings_table.add_column("Change")
        holdings_table.add_column("Previous", justify="right")
        holdings_table.add_column("Current", justify="right")
        holdings_table.add_column("Delta", justify="right")
        for row in holdings_rows:
            holdings_table.add_row(*row)
        console.print(holdings_table)
    if (result.get("capture") or {}).get("captured") is False:
        console.print("[dim]Diff only — compare snapshot not saved.[/dim]")


@paper_app.command("compare")
def paper_compare_cmd(
    account: Optional[str] = typer.Option(
        None, "--account", "-a", help="Paper account name (default: first paper account)."
    ),
    since: Optional[str] = typer.Option(
        None, "--since", help="ISO start date (inclusive)."
    ),
    period: str = typer.Option(
        "1y", "--period", "-p", help="Lookback window: 30d, 6m, 1y, ytd or max."
    ),
    benchmark: Optional[str] = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Benchmark ticker (default: configured paper_benchmark).",
    ),
    until: Optional[str] = typer.Option(
        None, "--until", help="ISO end date (inclusive)."
    ),
    capture: bool = typer.Option(
        True,
        "--capture/--no-capture",
        help="Save this compare snapshot and diff against the previous capture.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Compare paper performance with the real portfolio and benchmark."""
    from src import performance_report

    since_date = _parse_iso_date_option(since, "--since")
    until_date = _parse_iso_date_option(until, "--until")
    if period:
        try:
            performance_report.parse_period(period)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None

    try:
        with console.status("[bold cyan]Comparing paper, real and benchmark...[/bold cyan]"):
            result = paper.compare_paper(
                account=account,
                since=since_date,
                period=period,
                benchmark=benchmark,
                until=until_date,
                capture=capture,
            )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    comp = result.get("comparison") or {}
    paper_report = result.get("paper") or {}
    real_report = result.get("real") or {}
    paper_pnl = paper_report.get("pnl") or {}
    real_pnl = real_report.get("pnl") or {}
    paper_bench = paper_report.get("benchmark") or {}
    bench_return = comp.get("benchmark_total_return")

    table = Table(
        title=(
            f"Paper vs Real vs Benchmark — {result['account']} "
            f"({result.get('start')} to {result.get('end')})"
        ),
        border_style="bright_blue",
    )
    table.add_column("Metric", style="bold cyan")
    table.add_column("Paper", justify="right")
    table.add_column("Real", justify="right")
    table.add_column("Benchmark", justify="right")

    def _pct(value) -> str:
        return _fmt_signed_pct(
            float(value) * 100.0 if value is not None else None
        )

    table.add_row(
        "TWR (cumulative)",
        _pct(comp.get("paper_twr")),
        _pct(comp.get("real_twr")),
        _pct(bench_return),
    )
    table.add_row(
        "XIRR (annualized)",
        _pct(comp.get("paper_xirr")),
        _pct(comp.get("real_xirr")),
        "[dim]—[/dim]",
    )
    table.add_row(
        "Max drawdown",
        _pct(comp.get("paper_max_drawdown")),
        _pct(comp.get("real_max_drawdown")),
        _pct(paper_bench.get("max_drawdown")),
    )
    table.add_row(
        "Net P&L (CAD)",
        _fmt_money(comp.get("paper_net_pnl_cad")),
        _fmt_money(comp.get("real_net_pnl_cad")),
        "[dim]—[/dim]",
    )
    table.add_row(
        "Excess vs benchmark",
        _pct(comp.get("paper_excess_return")),
        _pct(comp.get("real_excess_return")),
        "[dim]—[/dim]",
    )
    table.add_row(
        "P&L reconciles",
        "yes" if comp.get("paper_pnl_reconciles") else "no",
        "yes" if comp.get("real_pnl_reconciles") else "no",
        "[dim]—[/dim]",
    )
    console.print(table)
    console.print(
        f"Paper minus real (TWR): {_pct(comp.get('paper_vs_real'))}  "
        f"[dim]benchmark {result.get('benchmark')} · window aligned to paper "
        f"start · {result.get('days', 0)}d[/dim]"
    )
    seen: set[str] = set()
    for label, report in (("paper", paper_report), ("real", real_report)):
        for warning in report.get("warnings") or []:
            key = f"{label}:{warning}"
            if key in seen:
                continue
            seen.add(key)
            console.print(f"[yellow]! {key}[/yellow]")
    if paper_pnl.get("error"):
        console.print(f"[yellow]! paper P&L: {paper_pnl['error']}[/yellow]")
    if real_pnl.get("error"):
        console.print(f"[yellow]! real P&L: {real_pnl['error']}[/yellow]")
    _print_paper_compare_diff(result)
    console.print(
        "[dim]Shadow portfolios use the same plans and cost settings as the "
        "real planner; paper results are a forward test, not financial advice.[/dim]"
    )


@paper_app.command("compare-all")
def paper_compare_all_cmd(
    accounts: Optional[str] = typer.Option(
        None,
        "--accounts",
        help=(
            "Comma-separated paper accounts to include "
            "(default: all active paper accounts, e.g. PAPER,TRADE_PLAN,PREDICTIONS)."
        ),
    ),
    since: Optional[str] = typer.Option(
        None, "--since", help="ISO start date (inclusive)."
    ),
    period: str = typer.Option(
        "1y", "--period", "-p", help="Lookback window: 30d, 6m, 1y, ytd or max."
    ),
    benchmark: Optional[str] = typer.Option(
        None,
        "--benchmark",
        "-b",
        help="Benchmark ticker (default: configured paper_benchmark).",
    ),
    until: Optional[str] = typer.Option(
        None, "--until", help="ISO end date (inclusive)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Compare all paper strategies, the real portfolio and benchmark side by side."""
    from src import performance_report

    since_date = _parse_iso_date_option(since, "--since")
    until_date = _parse_iso_date_option(until, "--until")
    if period:
        try:
            performance_report.parse_period(period)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None

    try:
        with console.status("[bold cyan]Comparing paper strategies...[/bold cyan]"):
            result = paper.compare_strategies(
                accounts=accounts,
                since=since_date,
                period=period,
                benchmark=benchmark,
                until=until_date,
            )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    warnings = result.get("warnings") or []
    if not result.get("available"):
        console.print("[yellow]Strategy comparison is not available yet.[/yellow]")
        for warning in warnings:
            console.print(f"[yellow]! {warning}[/yellow]")
        return

    console.print(
        f"[bold]Strategy Comparison — {result.get('start')} to "
        f"{result.get('end')} ({result.get('days', 0)}d) · benchmark "
        f"{result.get('benchmark_symbol')}[/bold]"
    )
    if result.get("leader_label"):
        console.print(
            f"[green]Best total return over this window: "
            f"{result.get('leader_label')}[/green]"
        )

    def _pct(value) -> str:
        return _fmt_signed_pct(float(value) * 100.0 if value is not None else None)

    table = Table(border_style="bright_blue")
    table.add_column("Strategy", style="bold cyan")
    table.add_column("TWR", justify="right")
    table.add_column("XIRR", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Excess vs bench", justify="right")
    table.add_column("vs real", justify="right")
    table.add_column("Net P&L (CAD)", justify="right")
    table.add_column("Snapshots", justify="right")
    for row in result.get("strategies") or []:
        table.add_row(
            str(row.get("label") or row.get("key")),
            _pct(row.get("total_return")),
            _pct(row.get("xirr")),
            _pct(row.get("max_drawdown")),
            _pct(row.get("excess_return")),
            _pct(row.get("vs_real")),
            _fmt_money(row.get("net_pnl_cad")),
            str(row.get("data_points") or 0),
        )
    bench = result.get("benchmark") or {}
    if bench:
        table.add_row(
            f"Benchmark ({bench.get('label')})",
            _pct(bench.get("total_return")),
            "[dim]—[/dim]",
            _pct(bench.get("max_drawdown")),
            "[dim]—[/dim]",
            "[dim]—[/dim]",
            "[dim]—[/dim]",
            str(bench.get("data_points") or 0),
        )
    console.print(table)
    for warning in warnings:
        console.print(f"[yellow]! {warning}[/yellow]")
    console.print(
        "[dim]All strategies share one common calendar window; paper results are "
        "a forward test, not financial advice.[/dim]"
    )


@paper_app.command("alerts")
def paper_alerts_cmd(
    account: Optional[str] = typer.Option(
        None, "--account", "-a", help="Paper account name (default: first paper account)."
    ),
    now: Optional[str] = typer.Option(
        None, "--now", help="Override evaluation timestamp (ISO-8601)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Evaluate active alert rules against the paper account (dry run only)."""
    try:
        result = paper.paper_alerts(account=account, now=now)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    if result.get("suppressed"):
        console.print(
            f"[yellow]Paper alert check suppressed: {result['suppressed']}.[/yellow]"
        )
        return

    snap = result.get("snapshot") or {}
    console.print(
        f"[bold]Paper alert check — {result.get('account')} · "
        f"{result.get('checked_at')}[/bold] "
        f"(rules={result.get('rules_total', 0)}, "
        f"evaluated={result.get('evaluated', 0)}, "
        f"triggered={result.get('triggered', 0)}; "
        f"paper net worth {_fmt_money(snap.get('net_worth_cad'))} CAD)"
    )
    if result.get("cooldowns"):
        cooled = ", ".join(
            f"#{item['rule_id']} {item['remaining_minutes']}m"
            for item in result["cooldowns"]
        )
        console.print(f"[dim]Cooldown skip: {cooled}[/dim]")
    if result.get("skipped"):
        console.print(
            f"[dim]Market-closed skips: {len(result['skipped'])}[/dim]"
        )
    rows = result.get("would_fire") or []
    if rows:
        table = Table(
            title="Would Fire Against Paper Portfolio (dry run)",
            border_style="bright_blue",
        )
        table.add_column("Rule", justify="right")
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Type")
        table.add_column("Severity")
        table.add_column("Price", justify="right")
        table.add_column("Message")
        for item in rows:
            price = item.get("price")
            table.add_row(
                str(item.get("rule_id", "")),
                str(item.get("ticker") or "portfolio"),
                str(item.get("kind") or ""),
                str(item.get("severity") or ""),
                f"{float(price):,.2f}" if price is not None else "-",
                str(item.get("message") or ""),
            )
        console.print(table)
    elif not result.get("triggered"):
        console.print("[dim]No active alert conditions triggered for paper.[/dim]")
    for warning in result.get("warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")
    console.print(
        "[yellow]Dry run — paper alerts are evaluated only; no alerts were "
        "sent, recorded, or counted against real rule cooldowns.[/yellow]"
    )


@paper_app.command("sync")
def paper_sync_cmd(
    account: Optional[str] = typer.Option(
        None, "--account", "-a", help="Limit sync to one paper account."
    ),
    pull_only: bool = typer.Option(
        False, "--pull-only", help="Only hydrate local state from Supabase."
    ),
    push_only: bool = typer.Option(
        False, "--push-only", help="Only publish local state to Supabase."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """Sync paper accounts, snapshots and compare captures with Supabase."""
    from src import paper_sync

    if pull_only and push_only:
        console.print("[red]Choose at most one of --pull-only / --push-only.[/red]")
        raise typer.Exit(code=1)
    try:
        if pull_only:
            result = {
                "account": account.strip().upper() if account else None,
                "pulled": paper_sync.pull_paper_state(account=account),
                "pushed": None,
            }
        elif push_only:
            result = {
                "account": account.strip().upper() if account else None,
                "pulled": None,
                "pushed": paper_sync.push_paper_state(account=account),
            }
        else:
            result = paper_sync.sync_paper_state(account=account)
    except Exception as exc:  # noqa: BLE001 - report sync failures cleanly
        console.print(f"[red]Paper sync failed: {exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(result, indent=2, default=str))
        return

    table = Table(title="Paper Sync (Supabase)", border_style="bright_blue")
    table.add_column("Direction", style="bold cyan")
    table.add_column("Enabled")
    table.add_column("Accounts", justify="right")
    table.add_column("Snapshots", justify="right")
    table.add_column("Compares", justify="right")
    table.add_column("Settings", justify="right")
    table.add_column("Notes")
    for label, key in (("Pull", "pulled"), ("Push", "pushed")):
        block = result.get(key)
        if not block:
            continue
        notes = []
        if block.get("reason"):
            notes.append(str(block["reason"]))
        if block.get("kept_local"):
            notes.append("kept local: " + ", ".join(block["kept_local"]))
        for error in block.get("errors") or []:
            notes.append(f"error: {error}")
        table.add_row(
            label,
            "yes" if block.get("enabled") else "no",
            str(block.get("accounts", 0)),
            str(block.get("snapshots", 0)),
            str(block.get("compares", 0)),
            str(block.get("settings", 0)),
            "; ".join(notes) or "—",
        )
    console.print(table)
    if not any(
        (result.get(key) or {}).get("enabled") for key in ("pulled", "pushed")
    ):
        console.print(
            "[dim]Supabase paper sync is disabled or not configured "
            "(DATABASE_REST_URL / SUPABASE_PUBLISHABLE_KEY). Local state is "
            "unchanged.[/dim]"
        )


@paper_app.command("config")
def paper_config_cmd(
    virtual_cash: Optional[float] = typer.Option(
        None, "--virtual-cash", help="Virtual starting cash for new paper accounts."
    ),
    currency: Optional[str] = typer.Option(
        None, "--currency", help="Currency for new paper accounts: CAD or USD."
    ),
    benchmark: Optional[str] = typer.Option(
        None, "--benchmark", "-b", help="Benchmark ticker for comparison."
    ),
    min_days: Optional[int] = typer.Option(
        None, "--min-days", help="Minimum forward-test days before promotion."
    ),
    commission_bps: Optional[float] = typer.Option(
        None, "--commission-bps", help="Commission cost in basis points."
    ),
    slippage_bps: Optional[float] = typer.Option(
        None, "--slippage-bps", help="Slippage cost in basis points."
    ),
    fx_spread_bps: Optional[float] = typer.Option(
        None,
        "--fx-spread-bps",
        help="FX spread cost in basis points on cross-currency trades.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
):
    """View or update paper-trading settings (benchmark, costs, min days)."""
    updates = {
        "paper_virtual_cash": virtual_cash,
        "paper_currency": currency,
        "paper_benchmark": benchmark,
        "paper_min_days": min_days,
        "paper_commission_bps": commission_bps,
        "paper_slippage_bps": slippage_bps,
        "paper_fx_spread_bps": fx_spread_bps,
    }
    updates = {key: value for key, value in updates.items() if value is not None}
    try:
        settings = (
            paper.update_paper_settings(updates)
            if updates
            else paper.load_paper_settings()
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(json.dumps(settings, indent=2, default=str))
        return
    if updates:
        console.print("[green]Paper settings updated.[/green]")
    table = Table(title="Paper Settings", border_style="bright_blue")
    table.add_column("Setting", style="bold cyan")
    table.add_column("Value", justify="right")
    table.add_row("Virtual starting cash", _fmt_money(settings["paper_virtual_cash"]))
    table.add_row("Currency", str(settings["paper_currency"]))
    table.add_row("Benchmark", str(settings["paper_benchmark"]))
    table.add_row("Minimum forward-test days", str(settings["paper_min_days"]))
    table.add_row("Commission (bps)", f"{settings['paper_commission_bps']:g}")
    table.add_row("Slippage (bps)", f"{settings['paper_slippage_bps']:g}")
    table.add_row(
        "FX spread (bps, cross-currency)",
        f"{settings['paper_fx_spread_bps']:g}",
    )
    console.print(table)
    console.print(
        "[dim]Starting cash/currency apply to new or reset paper accounts; "
        "benchmark and costs apply immediately.[/dim]"
    )


if __name__ == "__main__":
    app()
