"""Intraday alert rules, evaluation, delivery and Supabase mirror (P0.3).

Rules live in local SQLite (``alert_rule``) and are optionally mirrored to
Supabase (``alert_rules``).  :func:`check_alerts` is an idempotent runner:

* it only evaluates a rule while the relevant exchange (NYSE for US tickers,
  TSX for Canadian suffixes; NYSE for portfolio-wide rules) is in its regular
  session;
* the same rule cannot fire twice inside its cooldown window;
* failed / empty quotes or history never produce a false trigger;
* global mute-all and configurable quiet hours suppress delivery;
* delivery goes through ``NOTIFY_WEBHOOK_URL`` and/or SMTP when configured.

All evaluation functions accept injectable data providers so tests stay
hermetic and the CLI only touches the network through ``src.data_client``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from src.money import utc_now_iso

log = logging.getLogger(__name__)

KINDS = (
    "price_above",
    "price_below",
    "pct_move",
    "stop_hit",
    "target_hit",
    "conviction_flip",
    "rsi_overbought",
    "rsi_oversold",
    "volume_spike",
    "earnings_tomorrow",
    "ex_dividend_tomorrow",
    "entry_zone",
    "concentration_breach",
    "drawdown_breach",
)
PORTFOLIO_KINDS = ("concentration_breach", "drawdown_breach")
SEVERITIES = ("info", "warning", "critical")
DEFAULT_SEVERITY = {
    "price_above": "warning",
    "price_below": "warning",
    "pct_move": "warning",
    "stop_hit": "critical",
    "target_hit": "info",
    "conviction_flip": "warning",
    "rsi_overbought": "warning",
    "rsi_oversold": "warning",
    "volume_spike": "info",
    "earnings_tomorrow": "warning",
    "ex_dividend_tomorrow": "info",
    "entry_zone": "warning",
    "concentration_breach": "critical",
    "drawdown_breach": "critical",
}
KIND_LABELS = {
    "price_above": "Price above",
    "price_below": "Price below",
    "pct_move": "Daily move ±%",
    "stop_hit": "Stop hit",
    "target_hit": "Target hit",
    "conviction_flip": "Conviction flip",
    "rsi_overbought": "RSI overbought",
    "rsi_oversold": "RSI oversold",
    "volume_spike": "Volume spike",
    "earnings_tomorrow": "Earnings tomorrow",
    "ex_dividend_tomorrow": "Ex-dividend tomorrow",
    "entry_zone": "Entry zone",
    "concentration_breach": "Concentration breach",
    "drawdown_breach": "Drawdown breach",
}
NEEDS_THRESHOLD = ("price_above", "price_below", "pct_move")
DEFAULT_THRESHOLDS = {
    "conviction_flip": 25.0,
    "rsi_overbought": 70.0,
    "rsi_oversold": 30.0,
    "volume_spike": 3.0,
}

# Setting keys (JSON values are plain strings so generic settings views work).
_SETTING_KEYS = {
    "mute_all": "alerts_mute_all",
    "quiet_start": "alerts_quiet_start",
    "quiet_end": "alerts_quiet_end",
    "timezone": "alerts_timezone",
}
DEFAULT_ALERT_SETTINGS = {
    "mute_all": False,
    "quiet_start": "",
    "quiet_end": "",
    "timezone": "America/Toronto",
}
_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_REMOTE_RULE_TABLE = "alert_rules"
_REMOTE_EVENT_TABLE = "alert_events"
_REMOTE_SETTING_TABLE = "alert_settings"
_US_EASTERN = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Time / coercion helpers
# ---------------------------------------------------------------------------


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_now(value: datetime | str | date | None = None) -> datetime:
    if value is None:
        return _now_utc()
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            return _now_utc()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return _normalize_now(dt).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _normalize_now(value)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return _normalize_now(datetime.fromisoformat(text))
    except ValueError:
        return None


def _parse_iso_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _json_obj(text: Any, default: Any = None) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not text:
        return {} if default is None else default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {} if default is None else default


# ---------------------------------------------------------------------------
# Rule CRUD
# ---------------------------------------------------------------------------


def _format_threshold(kind: str, threshold: float | None) -> str:
    if threshold is None:
        if kind == "concentration_breach":
            return "configured limit"
        if kind == "drawdown_breach":
            return "configured limit"
        if kind == "entry_zone":
            return "plan zone"
        return "-"
    if kind in ("rsi_overbought", "rsi_oversold"):
        return f"{threshold:g}"
    if kind == "pct_move":
        return f"±{threshold:g}%"
    if kind in ("volume_spike",):
        return f"{threshold:g}x"
    if kind in ("concentration_breach", "drawdown_breach"):
        return f"{threshold:g}%"
    return f"{threshold:g}"


def rule_to_dict(rule: Any) -> dict[str, Any]:
    threshold = _to_float(getattr(rule, "threshold", None))
    kind = str(rule.kind)
    return {
        "id": rule.id,
        "ticker": rule.ticker,
        "kind": kind,
        "label": KIND_LABELS.get(kind, kind),
        "threshold": threshold,
        "threshold_text": _format_threshold(kind, threshold),
        "severity": rule.severity,
        "cooldown_minutes": int(rule.cooldown_minutes or 0),
        "enabled": bool(rule.enabled),
        "note": rule.note or "",
        "params": _json_obj(rule.params, {}),
        "remote_id": rule.remote_id,
        "created_at": rule.created_at,
        "last_fired_at": rule.last_fired_at,
    }


def describe_rule(rule: Any) -> str:
    data = rule_to_dict(rule)
    scope = data["ticker"] or "portfolio"
    return (
        f"#{data['id']} {scope} {data['kind']} "
        f"(threshold {data['threshold_text']}, {data['severity']})"
    )


def resolve_plan_levels(ticker: str) -> dict[str, Any]:
    """Resolve stop/target from a fresh deterministic trade plan."""
    from src import planning

    plan = planning.plan_ticker(ticker, fetch_lots=False)
    return {
        "entry_low": float(plan.entry_low),
        "entry_high": float(plan.entry_high),
        "stop": float(plan.stop),
        "target_1": float(plan.target_1),
        "target_2": float(plan.target_2),
        "rr": float(plan.rr),
        "action": plan.action,
    }


def create_rule(
    *,
    kind: str,
    ticker: str | None = None,
    threshold: float | None = None,
    severity: str | None = None,
    cooldown_minutes: int = 60,
    note: str = "",
    params: Mapping[str, Any] | None = None,
    enabled: bool = True,
    mirror: bool = True,
) -> Any:
    """Validate and persist a new alert rule."""
    from src.database import AlertRule, init_db

    init_db()
    clean_kind = str(kind or "").strip().lower().replace("-", "_")
    if clean_kind not in KINDS:
        raise ValueError(
            f"Unknown alert type {kind!r}. Valid types: {', '.join(KINDS)}."
        )

    clean_ticker = str(ticker or "").strip().upper() or None
    if clean_kind in PORTFOLIO_KINDS:
        if clean_ticker:
            raise ValueError(
                f"{clean_kind} is a portfolio-level rule; omit --ticker."
            )
    elif not clean_ticker:
        raise ValueError(f"--ticker is required for {clean_kind}.")

    number = _to_float(threshold)
    if threshold not in (None, "") and number is None:
        raise ValueError("--threshold must be a number.")

    if clean_kind in NEEDS_THRESHOLD and number is None:
        raise ValueError(f"--threshold is required for {clean_kind}.")
    if clean_kind in DEFAULT_THRESHOLDS and number is None:
        number = DEFAULT_THRESHOLDS[clean_kind]
    if clean_kind in ("stop_hit", "target_hit") and number is None:
        try:
            levels = resolve_plan_levels(clean_ticker or "")
        except Exception as exc:  # noqa: BLE001 - surface a useful message
            raise ValueError(
                f"--threshold is required for {clean_kind} "
                f"(could not load trade plan for {clean_ticker}: {exc})."
            ) from None
        number = float(
            levels["stop"] if clean_kind == "stop_hit" else levels["target_1"]
        )
    if clean_kind in ("earnings_tomorrow", "ex_dividend_tomorrow", "entry_zone"):
        number = None

    if number is not None:
        if clean_kind in ("rsi_overbought", "rsi_oversold"):
            if not 0 < number < 100:
                raise ValueError("RSI thresholds must be between 0 and 100.")
        elif clean_kind in ("concentration_breach", "drawdown_breach"):
            if not 0 < number <= 100:
                raise ValueError(
                    f"{clean_kind} threshold must be between 0 and 100 percent."
                )
        elif number <= 0:
            raise ValueError("--threshold must be positive.")

    clean_severity = (
        str(severity or DEFAULT_SEVERITY.get(clean_kind, "warning"))
        .strip()
        .lower()
    )
    if clean_severity not in SEVERITIES:
        raise ValueError(
            f"Invalid severity {severity!r}; use one of {', '.join(SEVERITIES)}."
        )
    try:
        cooldown = int(cooldown_minutes)
    except (TypeError, ValueError):
        raise ValueError("--cooldown must be an integer number of minutes.") from None
    if cooldown < 0:
        raise ValueError("--cooldown must be zero or positive.")

    params_json = json.dumps(dict(params)) if params else None
    rule = AlertRule.create(
        ticker=clean_ticker,
        kind=clean_kind,
        threshold=number,
        severity=clean_severity,
        cooldown_minutes=cooldown,
        enabled=bool(enabled),
        note=str(note or "").strip() or None,
        params=params_json,
    )
    if mirror:
        try:
            mirror_rule_to_supabase(rule)
        except Exception as exc:  # noqa: BLE001 - mirroring is best-effort
            log.debug("Alert rule mirror skipped: %s", exc)
    return rule


def list_rules(include_disabled: bool = True) -> list[Any]:
    from src.database import AlertRule, init_db

    init_db()
    query = AlertRule.select().order_by(AlertRule.id.asc())
    if not include_disabled:
        query = query.where(AlertRule.enabled == True)  # noqa: E712
    return list(query)


def get_rule(rule_id: int) -> Any:
    from src.database import AlertRule, init_db

    init_db()
    try:
        return AlertRule.get(AlertRule.id == int(rule_id))
    except Exception:
        raise ValueError(f"Alert rule #{rule_id} not found.") from None


def set_rule_enabled(rule_id: int, enabled: bool) -> Any:
    rule = get_rule(rule_id)
    rule.enabled = bool(enabled)
    rule.save()
    try:
        mirror_rule_to_supabase(rule)
    except Exception as exc:  # noqa: BLE001
        log.debug("Alert rule mirror skipped: %s", exc)
    return rule


def remove_rule(rule_id: int) -> bool:
    from src.database import AlertEvent, init_db

    init_db()
    try:
        rule = get_rule(rule_id)
    except ValueError:
        return False
    try:
        delete_remote_rule(rule)
    except Exception as exc:  # noqa: BLE001
        log.debug("Remote alert delete skipped: %s", exc)
    # Keep past events for audit, detach them from the deleted rule.
    AlertEvent.update(rule=None).where(AlertEvent.rule == rule).execute()
    rule.delete_instance()
    return True


# ---------------------------------------------------------------------------
# Alert settings: mute-all, quiet hours, timezone
# ---------------------------------------------------------------------------


def _setting_get(key: str) -> str | None:
    from src.database import Setting, init_db

    init_db()
    row = Setting.get_or_none(Setting.key == key)
    return None if row is None else row.value


def _setting_set(key: str, value: str) -> None:
    from src.database import Setting, init_db

    init_db()
    Setting.replace(key=key, value=str(value)).execute()


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return default


def load_alert_settings() -> dict[str, Any]:
    """Load local alert preferences with safe defaults."""
    settings = dict(DEFAULT_ALERT_SETTINGS)
    raw_mute = _setting_get(_SETTING_KEYS["mute_all"])
    if raw_mute is not None:
        settings["mute_all"] = _as_bool(raw_mute, False)
    for short in ("quiet_start", "quiet_end", "timezone"):
        raw = _setting_get(_SETTING_KEYS[short])
        if raw is not None:
            settings[short] = str(raw).strip()
    if not settings["timezone"]:
        settings["timezone"] = DEFAULT_ALERT_SETTINGS["timezone"]
    try:
        ZoneInfo(settings["timezone"])
    except (ZoneInfoNotFoundError, ValueError):
        log.warning(
            "Unknown alert timezone %r; using %s",
            settings["timezone"],
            DEFAULT_ALERT_SETTINGS["timezone"],
        )
        settings["timezone"] = DEFAULT_ALERT_SETTINGS["timezone"]
    start, end = settings["quiet_start"], settings["quiet_end"]
    if not (
        start
        and end
        and _TIME_RE.match(start)
        and _TIME_RE.match(end)
    ):
        settings["quiet_start"] = ""
        settings["quiet_end"] = ""
    return settings


def update_alert_settings(updates: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and persist a partial alert-settings update."""
    current = load_alert_settings()
    merged = dict(current)
    for key, value in updates.items():
        clean_key = str(key).strip()
        if clean_key.startswith("alerts_"):
            clean_key = clean_key[len("alerts_") :]
        if clean_key not in _SETTING_KEYS:
            raise ValueError(f"Unknown alert setting: {key}")
        if clean_key == "mute_all":
            merged["mute_all"] = _as_bool(value, False)
        else:
            merged[clean_key] = "" if value is None else str(value).strip()

    if not merged["timezone"]:
        merged["timezone"] = DEFAULT_ALERT_SETTINGS["timezone"]
    try:
        ZoneInfo(merged["timezone"])
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(
            f"Unknown timezone {merged['timezone']!r}; use an IANA name such as "
            "America/Toronto."
        ) from None

    start, end = merged["quiet_start"], merged["quiet_end"]
    if bool(start) != bool(end):
        raise ValueError("Quiet hours require both --start and --end (HH:MM).")
    if start and end:
        if not _TIME_RE.match(start) or not _TIME_RE.match(end):
            raise ValueError("Quiet hours must use HH:MM (24-hour) format.")
    merged["quiet_start"] = start
    merged["quiet_end"] = end

    _setting_set(_SETTING_KEYS["mute_all"], "true" if merged["mute_all"] else "false")
    _setting_set(_SETTING_KEYS["quiet_start"], merged["quiet_start"])
    _setting_set(_SETTING_KEYS["quiet_end"], merged["quiet_end"])
    _setting_set(_SETTING_KEYS["timezone"], merged["timezone"])
    try:
        mirror_settings_to_supabase(merged)
    except Exception as exc:  # noqa: BLE001
        log.debug("Alert settings mirror skipped: %s", exc)
    return load_alert_settings()


def is_quiet_time(now: datetime, settings: Mapping[str, Any] | None = None) -> bool:
    settings = settings or load_alert_settings()
    start = str(settings.get("quiet_start") or "")
    end = str(settings.get("quiet_end") or "")
    if not start or not end:
        return False
    m_start = _TIME_RE.match(start)
    m_end = _TIME_RE.match(end)
    if not m_start or not m_end:
        return False
    try:
        tz = ZoneInfo(str(settings.get("timezone") or "America/Toronto"))
    except (ZoneInfoNotFoundError, ValueError):
        tz = ZoneInfo("America/Toronto")
    local = _normalize_now(now).astimezone(tz)
    current_min = local.hour * 60 + local.minute
    start_min = int(m_start.group(1)) * 60 + int(m_start.group(2))
    end_min = int(m_end.group(1)) * 60 + int(m_end.group(2))
    if start_min == end_min:
        return False
    if start_min < end_min:
        return start_min <= current_min < end_min
    return current_min >= start_min or current_min < end_min


def suppression_reason(
    now: datetime, settings: Mapping[str, Any] | None = None
) -> str | None:
    settings = settings or load_alert_settings()
    if _as_bool(settings.get("mute_all"), False):
        return "all alerts are muted"
    if is_quiet_time(now, settings):
        return (
            "quiet hours "
            f"{settings.get('quiet_start')}–{settings.get('quiet_end')} "
            f"({settings.get('timezone')})"
        )
    return None


# ---------------------------------------------------------------------------
# Market hours
# ---------------------------------------------------------------------------


def _market_for_ticker(ticker: str | None) -> str:
    from src.instruments import infer_exchange

    suffix = infer_exchange(ticker or "")
    if suffix in ("TO", "V", "NE", "CN"):
        return "Canada"
    return "US"


def is_market_open_for_ticker(
    ticker: str | None, now: datetime | None = None
) -> tuple[bool, str]:
    """Return (is_open, reason) for the ticker's regular session.

    US tickers use NYSE sessions, Canadian suffixes use TSX sessions, and
    portfolio-level rules use NYSE hours.  Regular hours are 09:30–16:00
    America/New_York (both exchanges share the same regular clock).
    """
    from src import market_calendar

    now_utc = _normalize_now(now)
    local = now_utc.astimezone(_US_EASTERN)
    market = _market_for_ticker(ticker)
    try:
        status = market_calendar.market_day_status(local.date())
    except Exception as exc:  # noqa: BLE001 - calendar failure means skip safely
        return False, f"market calendar unavailable: {exc}"
    is_session = status.ca_open if market == "Canada" else status.us_open
    if not is_session:
        return False, f"{market} market closed ({local.date().isoformat()})"
    minute = local.hour * 60 + local.minute
    if minute < 9 * 60 + 30 or minute >= 16 * 60:
        return False, "outside regular market hours (09:30–16:00 ET)"
    return True, ""


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def send_webhook(message: str, webhook_url: str | None = None) -> bool:
    url = (
        webhook_url
        or os.getenv("NOTIFY_WEBHOOK_URL", "").strip()
    )
    if not url:
        return False
    payload = (
        {"content": message}
        if "discord" in url.lower()
        else {"text": message}
    )
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("Alert webhook delivery failed: %s", exc)
        return False


def send_email_alert(message: str, subject: str | None = None) -> bool:
    try:
        from src import newsletter

        if not newsletter.is_smtp_configured():
            return False
        import html as html_escape

        body = (
            '<div style="font-family:system-ui,sans-serif;font-size:14px;'
            'line-height:20px;white-space:pre-wrap;">'
            f"{html_escape.escape(message)}</div>"
        )
        return bool(
            newsletter.send_email(body, subject=subject or "Stock Advisor Alert")
        )
    except Exception as exc:  # noqa: BLE001
        log.error("Alert email delivery failed: %s", exc)
        return False


def deliver_alert(message: str, subject: str | None = None) -> dict[str, Any]:
    """Send *message* to every configured channel and report the outcome."""
    result: dict[str, Any] = {
        "webhook": False,
        "email": False,
        "delivered": False,
        "channels": [],
        "attempted": False,
    }
    if os.getenv("NOTIFY_WEBHOOK_URL", "").strip():
        result["attempted"] = True
        ok = send_webhook(message)
        result["webhook"] = bool(ok)
        if ok:
            result["channels"].append("webhook")

    email_enabled = os.getenv("ALERTS_EMAIL", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if email_enabled:
        try:
            from src import newsletter

            smtp_ready = newsletter.is_smtp_configured()
        except Exception:
            smtp_ready = False
        if smtp_ready:
            result["attempted"] = True
            ok = send_email_alert(message, subject=subject)
            result["email"] = bool(ok)
            if ok:
                result["channels"].append("email")

    result["delivered"] = bool(result["webhook"] or result["email"])
    return result


def test_rule(rule_id: int, *, dry_run: bool = False) -> dict[str, Any]:
    rule = get_rule(rule_id)
    message = (
        f"[TEST] Stock Advisor alert {describe_rule(rule)} — "
        "delivery test; no market condition was evaluated."
    )
    subject = f"Stock Advisor alert test: #{rule.id} {rule.kind}"
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "rule": rule_to_dict(rule),
            "message": message,
            "delivery": {"delivered": False, "attempted": False, "channels": []},
        }
    delivery = deliver_alert(message, subject=subject)
    return {
        "ok": bool(delivery.get("delivered")),
        "dry_run": False,
        "rule": rule_to_dict(rule),
        "message": message,
        "delivery": delivery,
    }


# ---------------------------------------------------------------------------
# Remote mirror (Supabase REST)
# ---------------------------------------------------------------------------


def _supabase_config() -> tuple[str, str]:
    rest_url = os.getenv("DATABASE_REST_URL", "").strip().rstrip("/")
    api_key = os.getenv(
        "SUPABASE_PUBLISHABLE_KEY", os.getenv("SUPABASE_ANON_KEY", "")
    ).strip()
    return rest_url, api_key


def _remote_headers(api_key: str, *, upsert: bool = False) -> dict[str, str]:
    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
    }
    if upsert:
        headers["Prefer"] = "resolution=merge-duplicates"
    return headers


def _rule_remote_payload(rule: Any) -> dict[str, Any]:
    return {
        "ticker": rule.ticker,
        "kind": rule.kind,
        "threshold": _to_float(rule.threshold),
        "severity": rule.severity,
        "cooldown_minutes": int(rule.cooldown_minutes or 0),
        "enabled": bool(rule.enabled),
        "note": rule.note or None,
        "params": _json_obj(rule.params, {}),
        "last_fired_at": rule.last_fired_at,
    }


def mirror_rule_to_supabase(rule: Any, *, client: httpx.Client | None = None) -> bool:
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return False
    headers = _remote_headers(api_key)
    payload = _rule_remote_payload(rule)
    owns_client = client is None
    try:
        cli = client or httpx.Client(timeout=15)
        try:
            if rule.remote_id:
                resp = cli.patch(
                    f"{rest_url}/{_REMOTE_RULE_TABLE}?id=eq.{int(rule.remote_id)}",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                return True
            resp = cli.post(
                f"{rest_url}/{_REMOTE_RULE_TABLE}",
                json=payload,
                headers={**headers, "Prefer": "return=representation"},
            )
            resp.raise_for_status()
            rows = resp.json()
            if rows:
                rule.remote_id = int(rows[0]["id"])
                rule.save()
            return True
        finally:
            if owns_client:
                cli.close()
    except Exception as exc:  # noqa: BLE001 - remote mirror is optional
        log.warning("Could not mirror alert rule #%s to Supabase: %s", rule.id, exc)
        return False


def delete_remote_rule(rule: Any, *, client: httpx.Client | None = None) -> bool:
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key or not rule.remote_id:
        return False
    owns_client = client is None
    try:
        cli = client or httpx.Client(timeout=15)
        try:
            resp = cli.delete(
                f"{rest_url}/{_REMOTE_RULE_TABLE}?id=eq.{int(rule.remote_id)}",
                headers=_remote_headers(api_key),
            )
            resp.raise_for_status()
            return True
        finally:
            if owns_client:
                cli.close()
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not delete remote alert rule #%s: %s", rule.id, exc)
        return False


def mirror_settings_to_supabase(
    settings: Mapping[str, Any] | None = None,
) -> bool:
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return False
    current = dict(settings or load_alert_settings())
    rows = []
    now_iso = _iso_utc(_now_utc())
    for short, storage_key in _SETTING_KEYS.items():
        value = current.get(short)
        if short == "mute_all":
            text = "true" if _as_bool(value, False) else "false"
        else:
            text = "" if value is None else str(value)
        rows.append({"key": storage_key, "value": text, "updated_at": now_iso})
    try:
        with httpx.Client(timeout=15) as client:
            for row in rows:
                resp = client.post(
                    f"{rest_url}/{_REMOTE_SETTING_TABLE}",
                    params={"on_conflict": "key"},
                    json=row,
                    headers=_remote_headers(api_key, upsert=True),
                )
                resp.raise_for_status()
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not mirror alert settings to Supabase: %s", exc)
        return False


def persist_event_to_supabase(
    event: Mapping[str, Any], rule: Any = None
) -> int | None:
    """Insert one alert event remotely; return the Supabase row id if known."""
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return None
    remote_rule_id = getattr(rule, "remote_id", None) if rule is not None else None
    if rule is not None and not remote_rule_id:
        try:
            if mirror_rule_to_supabase(rule):
                remote_rule_id = rule.remote_id
        except Exception:
            pass
    payload = {
        "rule_id": int(remote_rule_id) if remote_rule_id else None,
        "ticker": event.get("ticker"),
        "kind": event.get("kind"),
        "fired_at": event.get("fired_at") or utc_now_iso(),
        "severity": event.get("severity"),
        "price": event.get("price"),
        "message": event.get("message") or "",
        "delivered": bool(event.get("delivered")),
        "channels": event.get("channels") or [],
        "details": event.get("context") or {},
    }
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.post(
                f"{rest_url}/{_REMOTE_EVENT_TABLE}",
                json=payload,
                headers={
                    **_remote_headers(api_key),
                    "Prefer": "return=representation",
                },
            )
            resp.raise_for_status()
            rows = resp.json()
        if isinstance(rows, list) and rows:
            try:
                return int(rows[0].get("id"))
            except (TypeError, ValueError, AttributeError):
                return None
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not persist alert event to Supabase: %s", exc)
        return None


def push_to_supabase() -> dict[str, Any]:
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return {
            "ok": False,
            "skipped": True,
            "reason": "Supabase REST not configured",
            "pushed": 0,
            "failed": 0,
            "settings": False,
        }
    pushed = 0
    failed = 0
    for rule in list_rules():
        if mirror_rule_to_supabase(rule):
            pushed += 1
        else:
            failed += 1
    settings_ok = mirror_settings_to_supabase()
    return {
        "ok": failed == 0 and settings_ok,
        "skipped": False,
        "pushed": pushed,
        "failed": failed,
        "settings": settings_ok,
    }


def pull_from_supabase() -> dict[str, Any]:
    """Hydrate local SQLite rules/settings/events from Supabase (fresh CI runners)."""
    from src.database import AlertEvent, AlertRule, Setting, init_db

    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return {
            "ok": False,
            "skipped": True,
            "reason": "Supabase REST not configured",
            "rules": 0,
            "settings": 0,
            "events": 0,
            "warnings": [],
        }
    init_db()
    headers = _remote_headers(api_key)
    warnings: list[str] = []
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/{_REMOTE_RULE_TABLE}?select=*&order=id.asc",
                headers=headers,
            )
            resp.raise_for_status()
            remote_rules = resp.json() or []
            settings_count = 0
            try:
                sresp = client.get(
                    f"{rest_url}/{_REMOTE_SETTING_TABLE}?select=key,value",
                    headers=headers,
                )
                sresp.raise_for_status()
                for row in sresp.json() or []:
                    raw_key = str(row.get("key") or "")
                    short = next(
                        (
                            name
                            for name, storage in _SETTING_KEYS.items()
                            if storage == raw_key or name == raw_key
                        ),
                        None,
                    )
                    if short is None:
                        continue
                    value = str(row.get("value") or "")
                    if short == "mute_all":
                        value = "true" if _as_bool(value, False) else "false"
                    Setting.replace(
                        key=_SETTING_KEYS[short], value=value
                    ).execute()
                    settings_count += 1
            except Exception as exc:  # noqa: BLE001 - settings table may be absent
                warnings.append(f"Could not pull alert settings: {exc}")
            remote_events: list[dict[str, Any]] = []
            try:
                eresp = client.get(
                    f"{rest_url}/{_REMOTE_EVENT_TABLE}"
                    "?select=*&order=fired_at.desc&limit=200",
                    headers=headers,
                )
                eresp.raise_for_status()
                remote_events = eresp.json() or []
            except Exception as exc:  # noqa: BLE001 - events table may be absent
                warnings.append(f"Could not pull alert events: {exc}")

        seen_remote_ids: set[int] = set()
        by_remote_id: dict[int, Any] = {}
        for row in remote_rules:
            try:
                remote_id = int(row.get("id"))
            except (TypeError, ValueError):
                continue
            seen_remote_ids.add(remote_id)
            params = row.get("params")
            params_json = (
                json.dumps(params)
                if isinstance(params, (dict, list))
                else (str(params) if params else None)
            )
            values = {
                "ticker": (str(row.get("ticker")).upper() if row.get("ticker") else None),
                "kind": str(row.get("kind") or "").strip().lower(),
                "threshold": _to_float(row.get("threshold")),
                "severity": str(row.get("severity") or "warning").strip().lower(),
                "cooldown_minutes": int(row.get("cooldown_minutes") or 60),
                "enabled": bool(row.get("enabled", True)),
                "note": row.get("note"),
                "params": params_json,
                "last_fired_at": row.get("last_fired_at"),
            }
            local = AlertRule.get_or_none(AlertRule.remote_id == remote_id)
            if local is None:
                local = AlertRule.create(remote_id=remote_id, **values)
            else:
                for key, value in values.items():
                    setattr(local, key, value)
                local.save()
            by_remote_id[remote_id] = local

        mirrored_rules = list(
            AlertRule.select().where(AlertRule.remote_id.is_null(False))
        )
        stale_ids = [
            rule.id
            for rule in mirrored_rules
            if rule.remote_id not in seen_remote_ids
        ]
        if stale_ids:
            AlertEvent.update(rule=None).where(AlertEvent.rule.in_(stale_ids)).execute()
            AlertRule.delete().where(AlertRule.id.in_(stale_ids)).execute()
            log.info("Removed %d stale local alert rule(s).", len(stale_ids))

        events_count = 0
        for row in remote_events:
            try:
                event_remote_id = int(row.get("id"))
            except (TypeError, ValueError):
                continue
            rule_remote_raw = row.get("rule_id")
            local_rule = None
            if rule_remote_raw is not None:
                try:
                    local_rule = by_remote_id.get(int(rule_remote_raw))
                except (TypeError, ValueError):
                    local_rule = None
            fired_raw = row.get("fired_at")
            fired_dt = _parse_dt(fired_raw)
            fired_at = _iso_utc(fired_dt) if fired_dt else utc_now_iso()
            channels = row.get("channels")
            channels_json = (
                json.dumps(channels)
                if isinstance(channels, (list, dict))
                else (str(channels) if channels else "[]")
            )
            details = row.get("details")
            details_json = (
                json.dumps(details)
                if isinstance(details, (dict, list))
                else (str(details) if details else "{}")
            )
            values = {
                "rule": local_rule,
                "ticker": (
                    str(row.get("ticker")).upper() if row.get("ticker") else None
                ),
                "kind": str(row.get("kind") or ""),
                "fired_at": fired_at,
                "severity": str(row.get("severity") or "warning").strip().lower(),
                "price": _to_float(row.get("price")),
                "message": str(row.get("message") or ""),
                "delivered": _as_bool(row.get("delivered"), False),
                "channels": channels_json,
                "details": details_json,
            }
            local_event = AlertEvent.get_or_none(
                AlertEvent.remote_id == event_remote_id
            )
            if local_event is None and local_rule is not None:
                local_event = AlertEvent.get_or_none(
                    (AlertEvent.rule == local_rule)
                    & (AlertEvent.fired_at == fired_at)
                    & (AlertEvent.kind == values["kind"])
                )
            if local_event is None:
                AlertEvent.create(remote_id=event_remote_id, **values)
            else:
                for key, value in values.items():
                    setattr(local_event, key, value)
                local_event.remote_id = event_remote_id
                local_event.save()
            events_count += 1

        return {
            "ok": True,
            "skipped": False,
            "rules": len(seen_remote_ids),
            "settings": settings_count,
            "events": events_count,
            "warnings": warnings,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "skipped": False,
            "reason": str(exc),
            "rules": 0,
            "settings": 0,
            "events": 0,
            "warnings": warnings + [f"Could not pull alert rules: {exc}"],
        }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _default_quote(ticker: str) -> tuple[float, float]:
    from src import data_client

    return data_client.get_current_price(ticker)


def _default_history(ticker: str):
    from src import data_client

    return data_client.get_price_history(ticker, period="6mo")


def _default_events(ticker: str) -> dict[str, Any]:
    from src import data_client

    return data_client.get_corporate_events(ticker)


def _default_conviction_scores(ticker: str) -> list[float]:
    from src.database import Recommendation, init_db

    init_db()
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        return []
    rows = (
        Recommendation.select()
        .where(Recommendation.ticker == symbol)
        .order_by(Recommendation.run_date.desc(), Recommendation.id.desc())
        .limit(2)
    )
    values = [float(row.score) for row in rows]
    if len(values) >= 2:
        return values

    # Fresh CI runners have no local recommendations; use Supabase history.
    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return values
    from urllib.parse import quote

    headers = _remote_headers(api_key)
    try:
        with httpx.Client(timeout=15) as client:
            runs_resp = client.get(
                f"{rest_url}/brief_runs?select=id,run_date&order=run_date.desc&limit=4",
                headers=headers,
            )
            runs_resp.raise_for_status()
            runs = runs_resp.json() or []
            if not runs:
                return values
            run_dates = {
                int(row["id"]): str(row.get("run_date") or "")
                for row in runs
                if row.get("id") is not None
            }
            ids = ",".join(str(rid) for rid in run_dates)
            scores_resp = client.get(
                f"{rest_url}/ticker_scores"
                f"?select=run_id,composite&ticker=eq.{quote(symbol)}"
                f"&run_id=in.({ids})",
                headers=headers,
            )
            scores_resp.raise_for_status()
            score_rows = scores_resp.json() or []
    except Exception as exc:  # noqa: BLE001 - remote fallback is best-effort
        log.debug("Could not fetch remote conviction scores: %s", exc)
        return values

    remote_scores: dict[str, float] = {}
    for row in score_rows:
        try:
            run_id = int(row.get("run_id"))
        except (TypeError, ValueError):
            continue
        number = _to_float(row.get("composite"))
        if number is None:
            continue
        run_date = run_dates.get(run_id, "")
        if run_date and run_date not in remote_scores:
            remote_scores[run_date] = number
    ordered = [remote_scores[d] for d in sorted(remote_scores, reverse=True)]
    return ordered[:2] if len(ordered) >= 2 else values


def _default_portfolio_snapshot() -> dict[str, Any]:
    from src import portfolio

    snap = portfolio.snapshot()
    if not snap.get("rows") and not snap.get("cash") and not snap.get("invested"):
        # Fresh CI runners have no local ledger; fall back to the last
        # persisted Supabase snapshot (same contract as the newsletter).
        try:
            from src import brief

            remote = brief.fetch_remote_portfolio_snapshot()
        except Exception:
            remote = None
        if remote:
            return remote
    return snap


def _default_equity_curve() -> list[float]:
    from src.database import PortfolioSnapshot, init_db

    init_db()
    rows = (
        PortfolioSnapshot.select()
        .where(PortfolioSnapshot.account.is_null())
        .order_by(PortfolioSnapshot.snapshot_date.asc())
    )
    values = [row.net_worth_cents / 100.0 for row in rows]
    if len(values) >= 2:
        return values

    rest_url, api_key = _supabase_config()
    if not rest_url or not api_key:
        return values
    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(
                f"{rest_url}/portfolio_snapshots"
                "?select=run_date,net_worth_cad&order=run_date.asc",
                headers=_remote_headers(api_key),
            )
            resp.raise_for_status()
            remote_rows = resp.json() or []
    except Exception as exc:  # noqa: BLE001 - remote fallback is best-effort
        log.debug("Could not fetch remote equity curve: %s", exc)
        return values
    remote_values = [
        number
        for number in (
            _to_float(row.get("net_worth_cad")) for row in remote_rows
        )
        if number is not None and number > 0
    ]
    return remote_values if len(remote_values) >= 2 else values


def _default_limits() -> dict[str, Any]:
    from src.config import load_risk_settings

    return load_risk_settings()


def _result(
    triggered: bool = False,
    message: str = "",
    price: float | None = None,
    context: Mapping[str, Any] | None = None,
    warnings: Iterable[str] | None = None,
) -> dict[str, Any]:
    return {
        "triggered": bool(triggered),
        "message": message,
        "price": price,
        "context": dict(context or {}),
        "warnings": list(warnings or []),
    }


def _quote_values(
    ticker: str,
    quote_fn: Callable[[str], Any],
    warnings: list[str],
) -> tuple[float | None, float | None]:
    try:
        quote = quote_fn(ticker)
    except Exception as exc:  # noqa: BLE001 - never trigger on data failure
        warnings.append(f"{ticker}: price fetch failed ({exc}); skipped.")
        return None, None
    if isinstance(quote, Mapping):
        price = _to_float(quote.get("price"))
        prev = _to_float(quote.get("prev_close") or quote.get("previous_close"))
    else:
        try:
            price = _to_float(quote[0])
            prev = _to_float(quote[1]) if len(quote) > 1 else None
        except (TypeError, IndexError):
            warnings.append(f"{ticker}: quote data unavailable; skipped.")
            return None, None
    if price is None or price <= 0:
        warnings.append(f"{ticker}: price unavailable; skipped.")
        return None, None
    if prev is not None and prev <= 0:
        prev = None
    return price, prev


def _history_frame(
    ticker: str,
    history_fn: Callable[[str], Any],
    warnings: list[str],
):
    try:
        frame = history_fn(ticker)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"{ticker}: price history failed ({exc}); skipped.")
        return None
    if frame is None or getattr(frame, "empty", True):
        warnings.append(f"{ticker}: price history unavailable; skipped.")
        return None
    if "Close" not in getattr(frame, "columns", []):
        warnings.append(f"{ticker}: price history missing Close; skipped.")
        return None
    return frame


def _rsi_value(frame: Any, ticker: str, warnings: list[str]) -> float | None:
    try:
        import pandas as pd
        from src import indicators

        calc = frame.copy()
        for col in ("Open", "High", "Low"):
            if col not in calc.columns:
                calc[col] = calc["Close"]
        if "Volume" not in calc.columns:
            calc["Volume"] = 0.0
        computed = indicators.compute_indicators(
            calc[["Open", "High", "Low", "Close", "Volume"]]
        )
        values = pd.to_numeric(computed.get("RSI_14"), errors="coerce").dropna()
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"{ticker}: RSI calculation failed ({exc}); skipped.")
        return None
    if values.empty:
        warnings.append(f"{ticker}: RSI unavailable; skipped.")
        return None
    return float(values.iloc[-1])


def _crossed(prev: float, latest: float, level: float) -> bool:
    return (prev < level <= latest) or (prev > level >= latest)


def _level_value(levels: Any, key: str) -> float | None:
    if isinstance(levels, Mapping):
        return _to_float(levels.get(key))
    return _to_float(getattr(levels, key, None))


def _coerce_equity_values(curve: Any) -> list[float]:
    values: list[float] = []
    if curve is None:
        return values
    for item in curve:
        raw = item[-1] if isinstance(item, (tuple, list)) and item else item
        number = _to_float(raw)
        if number is not None and number > 0:
            values.append(number)
    return values


def evaluate_rule(
    rule: Any,
    *,
    now: datetime | str | date | None = None,
    quote_fn: Callable[[str], Any] | None = None,
    history_fn: Callable[[str], Any] | None = None,
    events_fn: Callable[[str], Any] | None = None,
    conviction_fn: Callable[[str], Any] | None = None,
    portfolio_fn: Callable[[], Any] | None = None,
    equity_fn: Callable[[], Any] | None = None,
    plan_fn: Callable[[str], Any] | None = None,
    limits_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one rule and return a plain result dict (never raises)."""
    now_utc = _normalize_now(now)
    kind = str(rule.kind or "").strip().lower()
    ticker = str(rule.ticker or "").strip().upper() or None
    warnings: list[str] = []
    threshold = _to_float(rule.threshold)

    quote_fn = quote_fn or _default_quote
    history_fn = history_fn or _default_history
    events_fn = events_fn or _default_events
    conviction_fn = conviction_fn or _default_conviction_scores
    portfolio_fn = portfolio_fn or _default_portfolio_snapshot
    equity_fn = equity_fn or _default_equity_curve
    plan_fn = plan_fn or resolve_plan_levels
    limits_fn = limits_fn or _default_limits

    if kind in (
        "price_above",
        "price_below",
        "pct_move",
        "stop_hit",
        "target_hit",
        "entry_zone",
    ):
        price, prev = _quote_values(ticker or "", quote_fn, warnings)
        if price is None:
            return _result(warnings=warnings)
        if kind == "entry_zone":
            try:
                levels = plan_fn(ticker or "")
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    f"{ticker}: trade plan unavailable ({exc}); entry_zone skipped."
                )
                return _result(price=price, warnings=warnings)
            low = _level_value(levels, "entry_low")
            high = _level_value(levels, "entry_high")
            if low is None or high is None or low <= 0 or high <= 0:
                warnings.append(
                    f"{ticker}: entry zone unavailable; entry_zone skipped."
                )
                return _result(price=price, warnings=warnings)
            if low > high:
                low, high = high, low
            triggered = low - 1e-9 <= price <= high + 1e-9
            stop = _level_value(levels, "stop")
            target_1 = _level_value(levels, "target_1")
            msg = (
                f"{ticker} price {price:,.2f} entered buy zone "
                f"{low:,.2f}–{high:,.2f}"
            )
            if stop is not None:
                msg += f" (stop {stop:,.2f})"
            return _result(
                triggered=triggered,
                message=msg if triggered else "",
                price=price,
                context={
                    "price": price,
                    "entry_low": low,
                    "entry_high": high,
                    "stop": stop,
                    "target_1": target_1,
                    "relation": "in_zone",
                },
                warnings=warnings,
            )
        if kind == "price_above":
            if threshold is None:
                warnings.append(f"{ticker}: threshold missing; skipped.")
                return _result(price=price, warnings=warnings)
            triggered = price >= threshold
            msg = f"{ticker} price {price:,.2f} above threshold {threshold:,.2f}"
            return _result(
                triggered=triggered,
                message=msg if triggered else "",
                price=price,
                context={
                    "price": price,
                    "threshold": threshold,
                    "relation": ">=",
                },
                warnings=warnings,
            )
        if kind == "price_below":
            if threshold is None:
                warnings.append(f"{ticker}: threshold missing; skipped.")
                return _result(price=price, warnings=warnings)
            triggered = price <= threshold
            msg = f"{ticker} price {price:,.2f} below threshold {threshold:,.2f}"
            return _result(
                triggered=triggered,
                message=msg if triggered else "",
                price=price,
                context={
                    "price": price,
                    "threshold": threshold,
                    "relation": "<=",
                },
                warnings=warnings,
            )
        if kind == "pct_move":
            if threshold is None:
                warnings.append(f"{ticker}: threshold missing; skipped.")
                return _result(price=price, warnings=warnings)
            if prev is None:
                warnings.append(
                    f"{ticker}: previous close unavailable; pct_move skipped."
                )
                return _result(price=price, warnings=warnings)
            pct = (price - prev) / prev * 100.0
            triggered = abs(pct) >= threshold
            msg = (
                f"{ticker} moved {pct:+.2f}% today "
                f"(threshold ±{threshold:g}%)"
            )
            return _result(
                triggered=triggered,
                message=msg if triggered else "",
                price=price,
                context={
                    "price": price,
                    "prev_close": prev,
                    "pct_change": round(pct, 4),
                    "threshold": threshold,
                },
                warnings=warnings,
            )
        if kind in ("stop_hit", "target_hit"):
            if threshold is None:
                try:
                    levels = plan_fn(ticker or "")
                    threshold = (
                        _level_value(levels, "stop")
                        if kind == "stop_hit"
                        else _level_value(levels, "target_1")
                    )
                except Exception as exc:  # noqa: BLE001
                    warnings.append(
                        f"{ticker}: trade plan unavailable ({exc}); {kind} skipped."
                    )
                    return _result(price=price, warnings=warnings)
            if threshold is None:
                warnings.append(f"{ticker}: no level for {kind}; skipped.")
                return _result(price=price, warnings=warnings)
            if kind == "stop_hit":
                triggered = price <= threshold
                msg = f"{ticker} price {price:,.2f} hit stop {threshold:,.2f}"
            else:
                triggered = price >= threshold
                msg = f"{ticker} price {price:,.2f} hit target {threshold:,.2f}"
            return _result(
                triggered=triggered,
                message=msg if triggered else "",
                price=price,
                context={
                    "price": price,
                    "threshold": threshold,
                    "relation": "<=" if kind == "stop_hit" else ">=",
                },
                warnings=warnings,
            )

    if kind in ("rsi_overbought", "rsi_oversold"):
        frame = _history_frame(ticker or "", history_fn, warnings)
        if frame is None:
            return _result(warnings=warnings)
        rsi = _rsi_value(frame, ticker or "", warnings)
        if rsi is None:
            return _result(warnings=warnings)
        default = 70.0 if kind == "rsi_overbought" else 30.0
        limit = threshold if threshold is not None else default
        if kind == "rsi_overbought":
            triggered = rsi >= limit
            label = "overbought"
        else:
            triggered = rsi <= limit
            label = "oversold"
        comparator = ">=" if kind == "rsi_overbought" else "<="
        msg = (
            f"{ticker} RSI(14) {rsi:.1f} {comparator} {limit:g} ({label})"
        )
        return _result(
            triggered=triggered,
            message=msg if triggered else "",
            price=None,
            context={"rsi": round(rsi, 2), "threshold": limit},
            warnings=warnings,
        )

    if kind == "volume_spike":
        frame = _history_frame(ticker or "", history_fn, warnings)
        if frame is None:
            return _result(warnings=warnings)
        if "Volume" not in frame.columns:
            warnings.append(f"{ticker}: price history missing Volume; skipped.")
            return _result(warnings=warnings)
        try:
            import pandas as pd

            volumes = pd.to_numeric(frame["Volume"], errors="coerce").dropna()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{ticker}: volume parsing failed ({exc}); skipped.")
            return _result(warnings=warnings)
        if len(volumes) < 21:
            warnings.append(
                f"{ticker}: volume history too short "
                f"({len(volumes)} bars; need 21); skipped."
            )
            return _result(warnings=warnings)
        latest_vol = float(volumes.iloc[-1])
        avg_vol = float(volumes.iloc[-21:-1].mean())
        if latest_vol <= 0 or avg_vol <= 0:
            warnings.append(f"{ticker}: volume unavailable; skipped.")
            return _result(warnings=warnings)
        limit = threshold if threshold is not None else 3.0
        ratio = latest_vol / avg_vol
        triggered = ratio >= limit
        msg = (
            f"{ticker} volume {latest_vol:,.0f} is {ratio:.1f}x the "
            f"20-day average {avg_vol:,.0f} (threshold {limit:g}x)"
        )
        return _result(
            triggered=triggered,
            message=msg if triggered else "",
            price=None,
            context={
                "volume": latest_vol,
                "avg_volume_20d": round(avg_vol, 2),
                "ratio": round(ratio, 3),
                "threshold": limit,
            },
            warnings=warnings,
        )

    if kind in ("conviction_flip",):
        try:
            raw_scores = list(conviction_fn(ticker or "") or [])
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"{ticker}: conviction history unavailable ({exc}); skipped."
            )
            return _result(warnings=warnings)
        scores = [
            score
            for score in (_to_float(item) for item in raw_scores)
            if score is not None
        ]
        if len(scores) < 2:
            warnings.append(
                f"{ticker}: conviction history unavailable "
                f"({len(scores)} score(s); need 2); skipped."
            )
            return _result(warnings=warnings)
        latest, previous = scores[0], scores[1]
        delta = latest - previous
        limit = threshold if threshold is not None else 25.0
        crossed: list[str] = []
        if _crossed(previous, latest, 25.0):
            crossed.append("+25")
        if _crossed(previous, latest, -25.0):
            crossed.append("-25")
        triggered = abs(delta) >= limit or bool(crossed)
        crossing_text = (
            f"; crossed {'/'.join(crossed)}" if crossed else ""
        )
        msg = (
            f"{ticker} conviction flip: {latest:+.1f} "
            f"(prev {previous:+.1f}, Δ {delta:+.1f}, "
            f"threshold ±{limit:g}{crossing_text})"
        )
        return _result(
            triggered=triggered,
            message=msg if triggered else "",
            price=None,
            context={
                "latest": round(latest, 2),
                "previous": round(previous, 2),
                "delta": round(delta, 2),
                "threshold": limit,
                "crossed": crossed,
            },
            warnings=warnings,
        )

    if kind in ("earnings_tomorrow", "ex_dividend_tomorrow"):
        try:
            events = events_fn(ticker or "") or {}
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"{ticker}: corporate events unavailable ({exc}); skipped."
            )
            return _result(warnings=warnings)
        key = (
            "earnings_date"
            if kind == "earnings_tomorrow"
            else "ex_dividend_date"
        )
        event_day = _parse_iso_date(events.get(key))
        tomorrow = now_utc.date() + timedelta(days=1)
        triggered = event_day == tomorrow
        label = (
            "earnings"
            if kind == "earnings_tomorrow"
            else "ex-dividend"
        )
        msg = f"{ticker} {label} tomorrow ({tomorrow.isoformat()})"
        return _result(
            triggered=triggered,
            message=msg if triggered else "",
            price=None,
            context={
                "event_date": event_day.isoformat() if event_day else None,
                "expected_date": tomorrow.isoformat(),
            },
            warnings=warnings,
        )

    if kind == "concentration_breach":
        try:
            snapshot = portfolio_fn() or {}
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"portfolio snapshot unavailable ({exc}); concentration skipped."
            )
            return _result(warnings=warnings)
        rows = [
            row
            for row in (snapshot.get("rows") or [])
            if _to_float(row.get("value_cad")) is not None
            and _to_float(row.get("value_cad")) > 0
        ]
        net_worth = _to_float(snapshot.get("net_worth")) or 0.0
        if not rows or net_worth <= 0:
            warnings.append(
                "portfolio snapshot unavailable; concentration_breach skipped."
            )
            return _result(warnings=warnings)
        rows.sort(key=lambda r: _to_float(r.get("value_cad")) or 0.0, reverse=True)
        weights = [
            {
                "ticker": str(row.get("ticker") or "").upper(),
                "value_cad": _to_float(row.get("value_cad")) or 0.0,
                "weight_pct": (_to_float(row.get("value_cad")) or 0.0)
                / net_worth
                * 100.0,
            }
            for row in rows
        ]
        largest = weights[0]
        top5_pct = sum(w["weight_pct"] for w in weights[:5])
        try:
            limits = dict(limits_fn() or {})
        except Exception:
            limits = {}
        breaches: list[str] = []
        context: dict[str, Any] = {
            "net_worth": round(net_worth, 2),
            "largest_ticker": largest["ticker"],
            "largest_pct": round(largest["weight_pct"], 2),
            "top5_pct": round(top5_pct, 2),
        }
        if threshold is not None:
            max_pos = threshold
            context["threshold"] = max_pos
            if largest["weight_pct"] > max_pos + 1e-9:
                breaches.append(
                    f"{largest['ticker']} is {largest['weight_pct']:.1f}% of "
                    f"net worth (limit {max_pos:g}%)"
                )
        else:
            max_pos = _to_float(limits.get("max_position_pct")) or 10.0
            max_top5 = _to_float(limits.get("max_top5_pct")) or 60.0
            context["threshold"] = max_pos
            context["top5_threshold"] = max_top5
            if largest["weight_pct"] > max_pos + 1e-9:
                breaches.append(
                    f"{largest['ticker']} is {largest['weight_pct']:.1f}% of "
                    f"net worth (limit {max_pos:g}%)"
                )
            if top5_pct > max_top5 + 1e-9:
                breaches.append(
                    f"top 5 positions are {top5_pct:.1f}% of net worth "
                    f"(limit {max_top5:g}%)"
                )
        msg = (
            "Concentration breach: " + "; ".join(breaches)
            if breaches
            else ""
        )
        return _result(
            triggered=bool(breaches),
            message=msg,
            price=net_worth,
            context=context,
            warnings=warnings,
        )

    if kind == "drawdown_breach":
        try:
            curve = equity_fn()
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"net-worth history unavailable ({exc}); drawdown skipped."
            )
            return _result(warnings=warnings)
        values = _coerce_equity_values(curve)
        if len(values) < 2:
            warnings.append(
                "net-worth history unavailable (need at least 2 snapshots); "
                "drawdown_breach skipped."
            )
            return _result(warnings=warnings)
        peak = max(values)
        latest = values[-1]
        if peak <= 0:
            warnings.append("net-worth peak unavailable; drawdown skipped.")
            return _result(warnings=warnings)
        drawdown = max(0.0, (peak - latest) / peak * 100.0)
        if threshold is None:
            try:
                limits = dict(limits_fn() or {})
            except Exception:
                limits = {}
            threshold = _to_float(limits.get("max_drawdown_pct")) or 25.0
        triggered = drawdown > threshold + 1e-9
        msg = (
            f"Portfolio drawdown {drawdown:.1f}% from peak "
            f"${peak:,.2f} to ${latest:,.2f} (limit {threshold:g}%)"
        )
        return _result(
            triggered=triggered,
            message=msg if triggered else "",
            price=latest,
            context={
                "peak": round(peak, 2),
                "latest": round(latest, 2),
                "drawdown_pct": round(drawdown, 2),
                "threshold": threshold,
            },
            warnings=warnings,
        )

    warnings.append(f"Unsupported alert type {kind!r}; skipped.")
    return _result(warnings=warnings)


# ---------------------------------------------------------------------------
# Idempotent checker
# ---------------------------------------------------------------------------


def cooldown_remaining(
    rule: Any, now: datetime | str | date | None = None
) -> float | None:
    """Return minutes remaining on the rule cooldown, or None if ready."""
    from src.database import AlertEvent, init_db

    init_db()
    cooldown = int(getattr(rule, "cooldown_minutes", 0) or 0)
    if cooldown <= 0:
        return None
    now_utc = _normalize_now(now)
    event = (
        AlertEvent.select()
        .where(AlertEvent.rule == rule)
        .order_by(AlertEvent.fired_at.desc(), AlertEvent.id.desc())
        .first()
    )
    last_dt = _parse_dt(event.fired_at) if event is not None else None
    if last_dt is None:
        last_dt = _parse_dt(getattr(rule, "last_fired_at", None))
    if last_dt is None:
        return None
    elapsed = (now_utc - last_dt).total_seconds() / 60.0
    if elapsed < cooldown:
        return cooldown - elapsed
    return None


def _cached_provider(cache: dict[str, tuple[str, Any]], fn: Callable, arg: str):
    if arg not in cache:
        try:
            cache[arg] = ("ok", fn(arg))
        except Exception as exc:  # noqa: BLE001
            cache[arg] = ("err", exc)
    status, value = cache[arg]
    if status == "err":
        raise value
    return value


def _normalize_delivery(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        delivered = bool(result.get("delivered"))
        return {
            "delivered": delivered,
            "webhook": bool(result.get("webhook")),
            "email": bool(result.get("email")),
            "channels": list(result.get("channels") or []),
            "attempted": bool(result.get("attempted", False)),
        }
    delivered = bool(result)
    return {
        "delivered": delivered,
        "webhook": delivered,
        "email": False,
        "channels": ["webhook"] if delivered else [],
        "attempted": True,
    }


def check_alerts(
    *,
    now: datetime | str | date | None = None,
    dry_run: bool = False,
    persist: bool = False,
    pull: bool = False,
    deliver_fn: Callable[..., Any] | None = None,
    quote_fn: Callable[[str], Any] | None = None,
    history_fn: Callable[[str], Any] | None = None,
    events_fn: Callable[[str], Any] | None = None,
    conviction_fn: Callable[[str], Any] | None = None,
    portfolio_fn: Callable[[], Any] | None = None,
    equity_fn: Callable[[], Any] | None = None,
    plan_fn: Callable[[str], Any] | None = None,
    limits_fn: Callable[[], Any] | None = None,
    market_open_fn: Callable[[str | None, datetime], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate active rules once and deliver/save any triggered alerts."""
    from src.database import AlertEvent, init_db

    init_db()
    now_utc = _normalize_now(now)
    pull_report = None
    warnings: list[str] = []
    if pull:
        pull_report = pull_from_supabase()
        if not pull_report.get("ok") and not pull_report.get("skipped"):
            reason = pull_report.get("reason") or "unknown error"
            warnings.append(f"Could not pull alert rules from Supabase: {reason}")
        warnings.extend(pull_report.get("warnings") or [])

    settings = load_alert_settings()
    active_rules = list_rules(include_disabled=False)
    report: dict[str, Any] = {
        "checked_at": _iso_utc(now_utc),
        "dry_run": bool(dry_run),
        "muted": bool(settings.get("mute_all")),
        "quiet_hours": is_quiet_time(now_utc, settings),
        "suppressed": None,
        "rules_total": len(active_rules),
        "evaluated": 0,
        "triggered": 0,
        "would_fire": [],
        "fired": [],
        "skipped": [],
        "cooldowns": [],
        "warnings": warnings,
        "delivery": None,
        "pulled": pull_report,
    }
    suppression = suppression_reason(now_utc, settings)
    if suppression:
        report["suppressed"] = suppression
        return report
    if not active_rules:
        return report

    deliver_fn = deliver_fn or deliver_alert
    market_open_fn = market_open_fn or is_market_open_for_ticker
    quote_fn = quote_fn or _default_quote
    history_fn = history_fn or _default_history
    events_fn = events_fn or _default_events
    conviction_fn = conviction_fn or _default_conviction_scores
    portfolio_fn = portfolio_fn or _default_portfolio_snapshot
    equity_fn = equity_fn or _default_equity_curve
    plan_fn = plan_fn or resolve_plan_levels
    limits_fn = limits_fn or _default_limits

    quote_cache: dict[str, tuple[str, Any]] = {}
    history_cache: dict[str, tuple[str, Any]] = {}
    events_cache: dict[str, tuple[str, Any]] = {}
    conviction_cache: dict[str, tuple[str, Any]] = {}

    def cached_quote(ticker: str):
        return _cached_provider(quote_cache, quote_fn, ticker)

    def cached_history(ticker: str):
        return _cached_provider(history_cache, history_fn, ticker)

    def cached_events(ticker: str):
        return _cached_provider(events_cache, events_fn, ticker)

    def cached_conviction(ticker: str):
        return _cached_provider(conviction_cache, conviction_fn, ticker)

    pending: list[tuple[Any, dict[str, Any]]] = []
    for rule in active_rules:
        try:
            open_result = market_open_fn(rule.ticker, now_utc)
        except Exception as exc:  # noqa: BLE001 - never fire when uncertain
            open_result = (False, f"market calendar error: {exc}")
        if isinstance(open_result, tuple):
            is_open = bool(open_result[0])
            market_reason = str(open_result[1] or "")
        else:
            is_open = bool(open_result)
            market_reason = "" if is_open else "market closed"
        if not is_open:
            report["skipped"].append(
                {
                    "rule_id": rule.id,
                    "ticker": rule.ticker,
                    "kind": rule.kind,
                    "reason": market_reason or "market closed",
                }
            )
            continue

        result = evaluate_rule(
            rule,
            now=now_utc,
            quote_fn=cached_quote,
            history_fn=cached_history,
            events_fn=cached_events,
            conviction_fn=cached_conviction,
            portfolio_fn=portfolio_fn,
            equity_fn=equity_fn,
            plan_fn=plan_fn,
            limits_fn=limits_fn,
        )
        report["evaluated"] += 1
        for warning in result.get("warnings") or []:
            report["warnings"].append(f"rule #{rule.id}: {warning}")
        if not result.get("triggered"):
            continue
        report["triggered"] += 1

        remaining = cooldown_remaining(rule, now_utc)
        if remaining is not None:
            report["cooldowns"].append(
                {
                    "rule_id": rule.id,
                    "ticker": rule.ticker,
                    "kind": rule.kind,
                    "remaining_minutes": round(remaining, 1),
                    "last_fired_at": rule.last_fired_at,
                }
            )
            continue

        payload = {
            "rule_id": rule.id,
            "ticker": rule.ticker,
            "kind": rule.kind,
            "severity": rule.severity,
            "fired_at": _iso_utc(now_utc),
            "price": result.get("price"),
            "message": result.get("message") or "",
            "context": result.get("context") or {},
            "threshold": _to_float(rule.threshold),
        }
        if dry_run:
            report["would_fire"].append(payload)
        else:
            pending.append((rule, payload))

    if dry_run or not pending:
        return report

    lines = [
        f"[{str(payload.get('severity') or 'warning').upper()}] "
        f"{payload.get('message') or ''}"
        for _, payload in pending
    ]
    message = (
        f"Stock Advisor alert{'s' if len(lines) != 1 else ''} — "
        f"{now_utc.date().isoformat()}\n" + "\n".join(lines)
    )
    subject = (
        "Stock Advisor Alert: " + (pending[0][1].get("ticker") or pending[0][0].kind)
        if len(pending) == 1
        else f"Stock Advisor Alerts: {len(pending)} triggered"
    )
    try:
        delivery = _normalize_delivery(deliver_fn(message, subject=subject))
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Alert delivery failed: {exc}")
        delivery = {
            "delivered": False,
            "webhook": False,
            "email": False,
            "channels": [],
            "attempted": True,
        }
    report["delivery"] = delivery
    if not delivery.get("attempted"):
        report["warnings"].append(
            "No notification channel configured "
            "(set NOTIFY_WEBHOOK_URL or SMTP_HOST/SMTP_USER/SMTP_PASSWORD)."
        )

    event_records: list[dict[str, Any]] = []
    for rule, payload in pending:
        details = {
            **payload.get("context", {}),
            "threshold": payload.get("threshold"),
            "rule_kind": rule.kind,
        }
        try:
            event = AlertEvent.create(
                rule=rule,
                ticker=rule.ticker,
                kind=rule.kind,
                fired_at=payload["fired_at"],
                severity=rule.severity,
                price=payload.get("price"),
                message=payload["message"],
                delivered=bool(delivery.get("delivered")),
                channels=json.dumps(delivery.get("channels") or []),
                details=json.dumps(details),
            )
            rule.last_fired_at = payload["fired_at"]
            rule.save()
            event_payload = {
                **payload,
                "event_id": event.id,
                "delivered": bool(delivery.get("delivered")),
                "channels": list(delivery.get("channels") or []),
            }
            report["fired"].append(event_payload)
            event_records.append(event_payload)
        except Exception as exc:  # noqa: BLE001
            report["warnings"].append(
                f"Could not persist alert event for rule #{rule.id}: {exc}"
            )

    if persist:
        for record in event_records:
            rule = next(
                (r for r, payload in pending if payload["rule_id"] == record["rule_id"]),
                None,
            )
            remote_id = persist_event_to_supabase(record, rule)
            if remote_id and record.get("event_id"):
                try:
                    AlertEvent.update(remote_id=remote_id).where(
                        AlertEvent.id == record["event_id"]
                    ).execute()
                except Exception as exc:  # noqa: BLE001
                    log.debug("Could not stamp remote alert event id: %s", exc)
            if rule is not None:
                try:
                    mirror_rule_to_supabase(rule)
                except Exception as exc:  # noqa: BLE001
                    log.debug("Post-fire mirror skipped: %s", exc)
    return report


def recent_events(limit: int = 50) -> list[dict[str, Any]]:
    """Return persisted alert events newest first (useful for CLI/tests)."""
    from src.database import AlertEvent, init_db

    init_db()
    rows = (
        AlertEvent.select()
        .order_by(AlertEvent.fired_at.desc(), AlertEvent.id.desc())
        .limit(max(1, int(limit)))
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "id": row.id,
                "rule_id": row.rule_id,
                "ticker": row.ticker,
                "kind": row.kind,
                "fired_at": row.fired_at,
                "severity": row.severity,
                "price": row.price,
                "message": row.message,
                "delivered": bool(row.delivered),
                "channels": _json_obj(row.channels, []),
                "details": _json_obj(row.details, {}),
            }
        )
    return out
