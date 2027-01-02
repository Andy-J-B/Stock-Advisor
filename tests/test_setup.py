"""Tests for first-run setup."""

import json

import pytest

from src import setup
from src.database import ALL_MODELS, Setting, db, init_db


@pytest.fixture(autouse=True)
def memory_db(monkeypatch, tmp_path):
    if not db.is_closed():
        db.close()
    original = db.database
    db.init(":memory:")
    db.connect()
    init_db(skip_migration=True)
    monkeypatch.setattr(setup, "DATA_DIR", tmp_path)
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: False)
    yield
    db.drop_tables(list(reversed(ALL_MODELS)), safe=True)
    db.close()
    db.init(original)


def test_initialize_app_seeds_settings_without_json_files(tmp_path):
    assert setup.initialize_app() is True

    allocation = Setting.get(Setting.key == "risk_allocation")
    assert json.loads(allocation.value) == setup.DEFAULT_RISK_ALLOCATION
    assert Setting.get(Setting.key == "currency").value == "USD"

    # The v2 setup path no longer writes legacy JSON files.
    assert list(tmp_path.iterdir()) == []


def test_initialize_app_is_idempotent():
    assert setup.initialize_app() is True
    assert setup.initialize_app() is False
    assert Setting.select().where(Setting.key == "risk_allocation").count() == 1


def test_initialize_app_noninteractive_messages_go_to_stderr(capsys):
    assert setup.initialize_app() is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Non-interactive environment" in captured.err
    assert "Profile saved successfully" in captured.err
