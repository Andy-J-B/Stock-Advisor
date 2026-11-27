"""Tests for exact money / quantity / FX helpers."""

from decimal import Decimal

import pytest

from src.money import (
    convert_cents,
    divide_cents,
    from_cents,
    from_e8,
    from_micros,
    mul_div_round,
    prorate_cents,
    quantity_price_to_cents,
    to_cents,
    to_e8,
    to_iso_date,
    to_micros,
)


class TestCents:
    def test_round_half_up(self):
        assert to_cents("1.005") == 101
        assert to_cents("1.004") == 100
        assert to_cents(-1.005) == -101

    def test_round_trip(self):
        assert from_cents(to_cents("150.50")) == Decimal("150.50")

    def test_float_input(self):
        assert to_cents(0.1 + 0.2) == 30


class TestMicros:
    def test_fractional_shares(self):
        assert to_micros("10.5") == 10_500_000
        assert from_micros(10_500_000) == Decimal("10.500000")

    def test_round_half_up(self):
        assert to_micros("0.0000005") == 1


class TestE8:
    def test_rate(self):
        assert to_e8("1.3542") == 135_420_000
        assert from_e8(135_420_000) == Decimal("1.35420000")

    def test_one(self):
        assert to_e8(1) == 100_000_000


class TestArithmetic:
    def test_quantity_price(self):
        # 10 shares at $150.00 -> 150000 cents
        assert quantity_price_to_cents(to_micros(10), to_cents("150")) == 150_000

    def test_convert_cents(self):
        # 1000 USD cents at 1.35 CAD/USD -> 1350 cents
        assert convert_cents(100_000, to_e8("1.35")) == 135_000

    def test_divide_cents(self):
        # 1505 cents over 10 shares -> 150.5 cents/share, rounded to 151
        assert divide_cents(150_500, to_micros(10)) == 15_050

    def test_prorate_last_cent(self):
        assert prorate_cents(100, 1, 3) + prorate_cents(100, 2, 3) == 100

    def test_mul_div_negative(self):
        assert mul_div_round(-5, 1, 2) == -3

    def test_zero_divisor(self):
        with pytest.raises(ZeroDivisionError):
            mul_div_round(1, 1, 0)


class TestDates:
    def test_date_string(self):
        assert to_iso_date("2026-03-14T12:00:00") == "2026-03-14"
