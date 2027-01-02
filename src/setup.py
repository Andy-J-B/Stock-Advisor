import json
import os
import sys
from pathlib import Path
from rich.console import Console
from rich.prompt import IntPrompt

from src.database import Setting, init_db

console = Console()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"

DEFAULT_RISK_ALLOCATION = {"conservative": 30, "moderate": 40, "aggressive": 30}


def _prompt_risk_allocation() -> dict:
    """Interactively ask for a risk profile that sums to 100%."""
    console.print("\n[bold cyan]Let's configure your advisor risk profile![/bold cyan]")
    console.print(
        "Allocate your portfolio across three categories (must total 100%). \n[Convervative (Safe Assets) /Moderate (Blue chip)/Aggressive (Growth/Tech)]"
    )

    while True:
        cons = IntPrompt.ask(
            "Percentage for [bold green]Conservative[/bold green] (Safe assets)",
            default=0,
        )
        mod = IntPrompt.ask(
            "Percentage for [bold yellow]Moderate[/bold yellow] (Blue-chip stocks)",
            default=100,
        )

        total_so_far = cons + mod
        if total_so_far > 100:
            console.print(
                f"[red]Error: Total is {total_so_far}%. It cannot exceed 100%. Let's try again.[/red]\n"
            )
            continue

        agg = 100 - total_so_far
        console.print(
            f"Remaining allocated to [bold red]Aggressive[/bold red] (Growth/Tech): {agg}%\n"
        )
        return {"conservative": cons, "moderate": mod, "aggressive": agg}


def initialize_app():
    """Create the data directory and seed default settings in SQLite.

    Legacy ``portfolio.json`` / ``settings.json`` files are no longer created;
    the ledger and the ``setting`` table are the source of truth.  Existing
    JSON files are still imported once by ``database._migrate_from_json``.

    In non-interactive runs (CI), setup messages go to stderr so commands run
    with ``--json`` keep stdout machine-readable.
    """
    interactive = sys.stdin.isatty() and not os.environ.get("CI")
    info_console = console if interactive else Console(stderr=True)
    if not DATA_DIR.exists():
        info_console.print(
            "[bold yellow]First time setup: Creating data directories...[/bold yellow]"
        )
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    init_db()

    if Setting.select().where(Setting.key == "risk_allocation").exists():
        return False

    # In CI or any non-interactive shell there is no one to answer the
    # risk-profile prompts, so fall back to a sensible default instead of
    # blocking on stdin (which aborts with EOF in GitHub Actions).
    if interactive:
        risk_allocation = _prompt_risk_allocation()
    else:
        risk_allocation = dict(DEFAULT_RISK_ALLOCATION)
        info_console.print(
            "[yellow]Non-interactive environment: using default risk allocation "
            "(30/40/30). Run `settings` to customize.[/yellow]"
        )

    Setting.get_or_create(
        key="risk_allocation",
        defaults={"value": json.dumps(risk_allocation)},
    )
    Setting.get_or_create(key="currency", defaults={"value": "USD"})

    info_console.print("[bold green]Profile saved successfully![/bold green]\n")
    return True
