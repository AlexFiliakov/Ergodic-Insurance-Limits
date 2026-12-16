"""Regression tests for currency rounding across arithmetic modes."""

from decimal import Decimal

import pytest

from ergodic_insurance import decimal_utils


@pytest.mark.parametrize(
    "amount,expected",
    [("0.125", "0.12"), ("0.135", "0.14"), ("2.675", "2.68"), ("-1.225", "-1.22")],
)
@pytest.mark.parametrize("convert", [float, Decimal])
def test_currency_midpoints(monkeypatch, amount, expected, convert):
    """Binary storage should not decide the direction of a cent tie."""
    for fast in (False, True):
        monkeypatch.setattr(decimal_utils, "is_float_mode", lambda: fast)
        result = decimal_utils.quantize_currency(convert(amount))
        assert isinstance(result, float if fast else Decimal)
        assert Decimal(str(result)) == Decimal(expected)
