"""engine/units.py: the small units table."""

from __future__ import annotations

import pytest

from qdesignoptimizer.orchestrator.engine import units as u


def test_names_scale_and_dimension():
    assert u.parse_unit("um").scale == pytest.approx(1e-6)
    assert u.parse_unit("GHz").same_dimension(u.parse_unit("1/s"))
    assert u.parse_unit("fF").describe() == "capacitance"
    assert u.parse_unit("").dimensionless
    assert u.parse_unit("Hz").describe() == "1/time"


def test_products_quotients_and_powers():
    slope = u.parse_unit("Hz/um")
    assert slope.scale == pytest.approx(1e6)
    assert slope.describe() == "1/length*time"
    assert u.parse_unit("um^2").dims[0] == 2
    assert u.parse_unit("um**2").dims[0] == 2
    assert (u.parse_unit("Hz") / slope).same_dimension(u.parse_unit("mm"))
    assert (u.parse_unit("um") ** 0.5).dims[0] == pytest.approx(0.5)


def test_convert():
    assert u.convert(110.33, "um", "mm") == pytest.approx(0.11033)
    assert u.convert(7.0, "GHz", "Hz") == pytest.approx(7e9)
    assert u.convert(0.8645, "MHz/um", "Hz/um") == pytest.approx(864500)
    with pytest.raises(u.UnitError, match="length"):
        u.convert(1.0, "um", "Hz")


def test_quantities():
    assert u.parse_quantity("8177um")[0] == 8177
    value, unit = u.parse_quantity("110.33 um")
    assert (value, unit.name) == (110.33, "um")
    assert u.parse_quantity("5e6")[1].dimensionless
    assert u.parse_quantity(3)[0] == 3.0
    with pytest.raises(u.UnitError):
        u.parse_quantity("um")
    with pytest.raises(u.UnitError):
        u.parse_quantity(True)


def test_bad_units_are_named():
    with pytest.raises(u.UnitError, match="unknown unit 'furlong'"):
        u.parse_unit("furlong")
    with pytest.raises(u.UnitError):
        u.parse_unit(None)
    assert u.check_unit(None) is None
    assert u.check_unit("Hz") is None
    assert "unknown" in u.check_unit("parsec")
