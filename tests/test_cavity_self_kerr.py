# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in
# ../quam_builder/architecture/superconducting/cavity/LICENSE
# (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Tests for ``CavityMode.self_kerr_hz``, written by node 34 (cavity self-Kerr).

The field has to be inert by default -- every state file written before it existed
must keep loading and round-tripping unchanged -- and it has to survive a JSON
round trip with its sign, since the sign is the whole physical content of the
convention (K < 0 means 1->2 sits below 0->1).
"""

import json

import pytest

from quam.core import QuamRoot, quam_dataclass

from quam_builder.architecture.superconducting.cavity.cavity_mode import CavityMode


@quam_dataclass
class _CavityModeRoot(QuamRoot):
    """Module-level root so quam can resolve the class on reload."""

    mode: CavityMode = None


@pytest.fixture
def mode():
    return CavityMode(id="alice")


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_self_kerr_defaults_to_none(mode):
    assert mode.self_kerr_hz is None


def test_existing_cavity_mode_fields_unchanged(mode):
    """The pre-existing fields must keep their names and None/default values."""
    assert mode.T1 is None
    assert mode.T2ramsey is None
    assert mode.T2echo is None
    assert mode.thermalization_time_factor == 5
    assert mode.extras == {}
    assert mode.snap_gate is None
    assert mode.sideband_snap_gate is None


def test_default_serialises_as_null(mode):
    """An uncalibrated self_kerr_hz serialises as null, like the other Optionals.

    quam writes unset fields out explicitly rather than omitting them -- the live
    state.json already carries ``"T2echo": null`` for this very mode -- so saving
    after this change adds one ``"self_kerr_hz": null`` line per cavity mode and
    nothing else.  That is the only diff an existing state file may acquire.
    """
    serialised = _CavityModeRoot(mode=mode).to_dict()["mode"]

    assert serialised["self_kerr_hz"] is None
    # It must sit with the other mode-level scalars, not inside extras.
    assert "self_kerr_hz" not in serialised["extras"]


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [-420.1, -38000.0, -10.0, 420.1])
def test_self_kerr_round_trips_through_json(value):
    """The value and, crucially, its sign must survive a JSON round trip."""
    root = _CavityModeRoot(mode=CavityMode(id="alice", self_kerr_hz=value))

    reloaded = _CavityModeRoot.load(json.loads(json.dumps(root.to_dict())))

    assert reloaded.mode.self_kerr_hz == pytest.approx(value)


def test_self_kerr_survives_alongside_the_coherence_fields():
    """Writing the Kerr must not disturb the fields the other cavity nodes own."""
    root = _CavityModeRoot(
        mode=CavityMode(
            id="alice",
            T1=9.6026e-3,
            T2ramsey=2.371e-6,
            self_kerr_hz=-420.1,
        )
    )

    mode = _CavityModeRoot.load(json.loads(json.dumps(root.to_dict()))).mode

    assert mode.self_kerr_hz == pytest.approx(-420.1)
    assert mode.T1 == pytest.approx(9.6026e-3)
    assert mode.T2ramsey == pytest.approx(2.371e-6)
    # thermalization_time is derived from T1, so a Kerr write must leave it alone.
    assert mode.thermalization_time == pytest.approx(5 * 9.6026e-3 * 1e9, rel=1e-6)


def test_a_state_without_the_field_still_loads():
    """Forward compatibility: a dict saved before the field existed must load."""
    payload = {
        "mode": {
            "__class__": (
                "quam_builder.architecture.superconducting.cavity.cavity_mode.CavityMode"
            ),
            "id": "alice",
            "T1": 9.6026e-3,
        }
    }

    mode = _CavityModeRoot.load(payload).mode

    assert mode.T1 == pytest.approx(9.6026e-3)
    assert mode.self_kerr_hz is None
