import pytest

from qdesignoptimizer.anmod_optimizer import ANModOptimizer
from qdesignoptimizer.design_analysis_types import OptTarget
from qdesignoptimizer.utils.names_parameters import FREQ, NONLIN, param


def _toy_target(mode_name: str, design_var: str, group: str) -> OptTarget:
    return OptTarget(
        target_param_type=NONLIN,
        involved_modes=[mode_name, mode_name],
        design_var=design_var,
        design_var_constraint={"larger_than": "0", "smaller_than": "20"},
        prop_to=lambda p, v, dv=design_var: v[dv],
        independent_target=group,
    )


def test_unique_design_vars_accepted():
    ANModOptimizer(
        [_toy_target("modeA", "x", "group"), _toy_target("modeB", "y", "group")],
        {},
    )


@pytest.mark.parametrize("group_b", ["group", "other_group"])
def test_duplicate_design_var_raises(group_b):
    with pytest.raises(ValueError, match="unique design_var"):
        ANModOptimizer(
            [_toy_target("modeA", "x", "group"), _toy_target("modeB", "x", group_b)],
            {},
        )


def _lever_target() -> OptTarget:
    # The frequency is proportional to the lever, so doubling it asks for a doubled lever.
    return OptTarget(
        target_param_type=FREQ,
        involved_modes=["q"],
        design_var="lever",
        design_var_constraint={"larger_than": "0um", "smaller_than": "200um"},
        prop_to=lambda p, v: v["lever"],
        independent_target=True,
    )


def _lever_step(max_step_fraction, lever=50.0):
    """One minimization step of a lever which has to double; returns the new lever and the result."""
    target = _lever_target()
    optimizer = ANModOptimizer(
        [target], {param("q", FREQ): 2e9}, max_step_fraction=max_step_fraction
    )
    updated = {"lever": lever}
    result = optimizer._minimize_for_design_vars(  # pylint: disable=protected-access
        [target],
        {"lever": lever},
        updated,
        {param("q", FREQ): 1e9},
        {param("q", FREQ): 2e9},
    )
    return updated["lever"], result


def test_without_max_step_fraction_the_step_reaches_the_target():
    lever, result = _lever_step(None)
    assert lever == pytest.approx(100.0, rel=1e-4)
    assert result["targets_to_minimize_for"] == ["lever"]


def test_max_step_fraction_stops_the_step_at_its_window():
    lever, result = _lever_step(0.15)
    assert lever == pytest.approx(80.0)  # 50 + 0.15 * 200
    assert result["final_cost"] > 0


def test_max_step_fraction_larger_than_the_distance_changes_nothing():
    lever, _ = _lever_step(0.5)  # a window of +/- 100 contains the optimum at 100
    assert lever == pytest.approx(100.0, rel=1e-4)


def test_step_from_outside_the_constraint_lands_inside_it():
    # lever = 250um against a (0, 200) constraint, e.g. a seeded or resumed value
    lever, _ = _lever_step(0.15, lever=250.0)
    assert 0.0 <= lever <= 200.0


@pytest.mark.parametrize(
    "current, absolute, expected",
    [
        (50.0, (0.0, 200.0), (20.0, 80.0)),
        (10.0, (0.0, 200.0), (0.0, 40.0)),
        (195.0, (0.0, 200.0), (165.0, 200.0)),
        # outside the range: the window sits at the nearest bound instead of being inverted
        (800.0, (160.0, 700.0), (619.0, 700.0)),
        (100.0, (160.0, 700.0), (160.0, 241.0)),
    ],
)
def test_trust_region_bounds(current, absolute, expected):
    bounds = ANModOptimizer._trust_region_bounds(  # pylint: disable=protected-access
        current, absolute, 0.15
    )
    assert bounds == pytest.approx(expected)


@pytest.mark.parametrize("max_step_fraction", [0.0, -0.1, 1.5])
def test_max_step_fraction_must_be_a_fraction(max_step_fraction):
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        ANModOptimizer([_lever_target()], {}, max_step_fraction=max_step_fraction)
