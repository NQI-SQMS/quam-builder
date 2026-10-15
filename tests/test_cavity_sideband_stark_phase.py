import json

import pytest

from quam.core import QuamRoot, quam_dataclass
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    CavityTransmonPair,
    SidebandStarkPulseRecord,
    SidebandTransition,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _FakePulse:
    """Minimal stand-in for a QuAM pulse: only the attributes the helpers read."""

    def __init__(self, amplitude=None, length=None):
        self.amplitude = amplitude
        self.length = length


class _FakeSidebandDrive:
    """Minimal stand-in for pair.sideband_drive, carrying just the operations dict."""

    def __init__(self, amplitude=0.9, ramp_length=200):
        self.name = "sideband"
        self.operations = {
            "sideband_square": _FakePulse(amplitude=amplitude),
            "sideband_ramp_up": _FakePulse(length=ramp_length),
        }


@quam_dataclass
class _TransitionRoot(QuamRoot):
    """Module-level root so quam can resolve the class on reload."""

    transition: SidebandTransition = None


@pytest.fixture
def pair():
    """A pair with f0g1 (4208 ns) and f1g2 (2908 ns) calibrated, as on the real sample."""
    p = CavityTransmonPair(qubit_name="q1", cavity_mode_name="alice")
    p.sideband_drive = _FakeSidebandDrive(amplitude=0.9, ramp_length=200)
    p.transitions["f0g1"] = SidebandTransition(RF_frequency=2.78764e9, pi_flat_top_length_ns=4208)
    p.transitions["f1g2"] = SidebandTransition(RF_frequency=2.78676e9, pi_flat_top_length_ns=2908)
    return p


def _record(**kwargs):
    defaults = dict(
        sideband_amplitude=0.9,
        pi_flat_top_length_ns=4208,
        ramp_length_ns=200,
        n_rep=1,
    )
    defaults.update(kwargs)
    return SidebandStarkPulseRecord(**defaults)


# ---------------------------------------------------------------------------
# Defaults: existing state files must keep loading unchanged
# ---------------------------------------------------------------------------


def test_new_fields_have_inert_defaults():
    tr = SidebandTransition()
    assert tr.stark_phases == {}
    assert tr.stark_pulse_record is None
    assert tr.snap_theta_offset is None


def test_existing_transition_fields_unchanged():
    """The pre-existing fields must keep their names and None/0 defaults."""
    tr = SidebandTransition()
    for attr in (
        "RF_frequency",
        "pi_flat_top_length_ns",
        "rabi_rate_hz",
        "ge_iq_threshold",
        "delta_f_focka",
        "ef_delta_f_focka",
        "dephasing",
        "resonator_f_fock_hz",
        "sideband_cooling_time",
        "decay",
    ):
        assert getattr(tr, attr) is None, attr


def test_transition_dict_adds_only_the_three_new_keys():
    d = SidebandTransition().to_dict()
    new = {"stark_phases", "stark_pulse_record", "snap_theta_offset"}
    assert new <= d.keys()
    assert d["stark_phases"] == {}
    assert d["stark_pulse_record"] is None
    assert d["snap_theta_offset"] is None


# ---------------------------------------------------------------------------
# Serialisation round trip
# ---------------------------------------------------------------------------


def test_stark_phase_fields_round_trip_through_json():
    """String keys, radian values and the record must survive a JSON round trip."""

    root = _TransitionRoot(
        transition=SidebandTransition(
            pi_flat_top_length_ns=4208,
            stark_phases={"2": -0.4014},
            stark_pulse_record=_record(),
            snap_theta_offset=0.012,
        )
    )

    # json.dumps/loads is the part that would mangle non-string dict keys.
    reloaded = _TransitionRoot.load(json.loads(json.dumps(root.to_dict())))
    tr = reloaded.transition

    assert tr.stark_phases == {"2": -0.4014}
    assert list(tr.stark_phases) == ["2"], "keys must stay strings after JSON"
    assert tr.snap_theta_offset == pytest.approx(0.012)
    assert isinstance(tr.stark_pulse_record, SidebandStarkPulseRecord)
    assert tr.stark_pulse_record.sideband_amplitude == pytest.approx(0.9)
    assert tr.stark_pulse_record.pi_flat_top_length_ns == 4208
    assert tr.stark_pulse_record.ramp_length_ns == 200
    assert tr.stark_pulse_record.n_rep == 1


def test_integer_keys_become_strings_in_json():
    """Guards the documented contract: callers should write string keys."""
    tr = SidebandTransition(stark_phases={"2": 0.1})
    assert json.loads(json.dumps(tr.to_dict()))["stark_phases"] == {"2": 0.1}


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


def test_record_matches_itself():
    assert _record().matches(_record())


def test_record_ignores_n_rep():
    """n_rep is provenance, not pulse identity: it must not trigger staleness."""
    assert _record(n_rep=1).matches(_record(n_rep=8))


@pytest.mark.parametrize(
    "changed",
    [
        {"pi_flat_top_length_ns": 2908},
        {"ramp_length_ns": 100},
        {"sideband_amplitude": 0.45},
    ],
)
def test_record_detects_pulse_changes(changed):
    assert not _record().matches(_record(**changed))


def test_record_does_not_match_none():
    assert not _record().matches(None)


def test_record_treats_unknown_fields_as_not_a_mismatch():
    """A partially filled record must not spuriously report staleness."""
    partial = SidebandStarkPulseRecord(sideband_amplitude=0.9)
    assert _record().matches(partial)
    assert partial.matches(_record())


def test_current_stark_pulse_record_reads_live_settings(pair):
    rec = pair.current_stark_pulse_record(0, n_rep=3)
    assert rec.sideband_amplitude == pytest.approx(0.9)
    assert rec.pi_flat_top_length_ns == 4208
    assert rec.ramp_length_ns == 200
    assert rec.n_rep == 3
    # f1g2 has a different calibrated flat top.
    assert pair.current_stark_pulse_record(1).pi_flat_top_length_ns == 2908


def test_current_stark_pulse_record_honours_override(pair):
    assert pair.current_stark_pulse_record(0, override_ns=1600).pi_flat_top_length_ns == 1600


def test_resolve_flat_top_raises_without_calibration(pair):
    pair.transitions["f0g1"].pi_flat_top_length_ns = None
    with pytest.raises(ValueError, match="pi_flat_top_length_ns"):
        pair.resolve_flat_top_clk(0)


def test_snap_layer_total_length_ns(pair):
    # One layer = 2 pi-pulses of (4208 + 2 x 200) ns.
    assert pair.snap_layer_total_length_ns(0) == 2 * (4208 + 400)
    assert pair.snap_layer_total_length_ns(0, n_rep=3) == 3 * 2 * (4208 + 400)
    assert pair.snap_layer_total_length_ns(1) == 2 * (2908 + 400)


# ---------------------------------------------------------------------------
# snap_layer_phase_vector
# ---------------------------------------------------------------------------


def test_phase_vector_uncalibrated_returns_theta_and_zeros(pair):
    """With no stored phases, only the addressed level carries a phase."""
    phases = pair.snap_layer_phase_vector(0, theta=3.14159, max_fock=3)
    assert phases[0] == 0.0
    assert phases[1] == pytest.approx(3.14159)  # f0g1 addresses Fock |1>
    assert phases[2] == 0.0
    assert phases[3] == 0.0


def test_phase_vector_addressed_level_follows_the_rung(pair):
    """f1g2 addresses Fock |2>, not |1>."""
    phases = pair.snap_layer_phase_vector(1, theta=1.0, max_fock=3)
    assert phases == [0.0, 0.0, pytest.approx(1.0), 0.0]


def test_phase_vector_applies_stored_stark_phase(pair):
    """s12: an f0g1 layer leaves a parasitic phase on |2>."""
    pair.transitions["f0g1"].stark_phases = {"2": -0.4014}
    pair.transitions["f0g1"].stark_pulse_record = _record()

    phases = pair.snap_layer_phase_vector(0, theta=3.14159, max_fock=3)
    assert phases[0] == 0.0
    assert phases[1] == pytest.approx(3.14159)
    assert phases[2] == pytest.approx(-0.4014)
    assert phases[3] == 0.0


def test_phase_vector_applies_s21_on_the_other_rung(pair):
    """s21: an f1g2 layer leaves a parasitic phase on |1>."""
    pair.transitions["f1g2"].stark_phases = {"1": 0.1047}
    pair.transitions["f1g2"].stark_pulse_record = _record(pi_flat_top_length_ns=2908)

    phases = pair.snap_layer_phase_vector(1, theta=3.14159, max_fock=2)
    assert phases == [0.0, pytest.approx(0.1047), pytest.approx(3.14159)]


def test_phase_vector_scales_with_n_rep(pair):
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record()

    phases = pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, n_rep=3)
    assert phases[1] == pytest.approx(3.0)
    assert phases[2] == pytest.approx(-1.2)


def test_phase_vector_adds_theta_offset(pair):
    pair.transitions["f0g1"].snap_theta_offset = 0.05
    phases = pair.snap_layer_phase_vector(0, theta=1.0, max_fock=1)
    assert phases[1] == pytest.approx(1.05)


def test_phase_vector_truncates_at_max_fock(pair):
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record()
    assert pair.snap_layer_phase_vector(0, theta=1.0, max_fock=1) == [0.0, pytest.approx(1.0)]


def test_phase_vector_ignores_level_zero_in_stored_phases(pair):
    """|0> is the phase reference by definition and can never be shifted."""
    pair.transitions["f0g1"].stark_phases = {"0": 1.23, "2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record()
    assert pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2)[0] == 0.0


def test_phase_vector_missing_transition_is_not_an_error(pair):
    """A rung with no calibration at all still compiles, returning theta only."""
    phases = pair.snap_layer_phase_vector(2, theta=1.0, max_fock=4)
    assert phases == [0.0, 0.0, 0.0, pytest.approx(1.0), 0.0]


def test_phase_vector_warns_when_record_is_stale(pair, caplog):
    """Flat top re-calibrated since measurement -> stale -> warn but still return."""
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record(pi_flat_top_length_ns=1600)

    with caplog.at_level("WARNING"):
        phases = pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="warn")

    assert phases[2] == pytest.approx(-0.4)
    assert "no longer valid" in caplog.text
    assert "f0g1" in caplog.text


def test_phase_vector_raises_when_record_is_stale(pair):
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record(sideband_amplitude=0.45)

    with pytest.raises(ValueError, match="no longer valid"):
        pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="raise")


def test_phase_vector_raises_when_record_is_missing(pair):
    """Stored phases with no record at all cannot be validated -> stale."""
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = None

    with pytest.raises(ValueError, match="no record stored"):
        pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="raise")


def test_phase_vector_ignore_silences_staleness(pair, caplog):
    pair.transitions["f0g1"].stark_phases = {"2": -0.4}
    pair.transitions["f0g1"].stark_pulse_record = _record(pi_flat_top_length_ns=1600)

    with caplog.at_level("WARNING"):
        phases = pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="ignore")

    assert phases[2] == pytest.approx(-0.4)
    assert caplog.text == ""


def test_phase_vector_no_staleness_check_without_stored_phases(pair, caplog):
    """An empty stark_phases dict is not stale, it is simply uncalibrated."""
    pair.transitions["f0g1"].stark_pulse_record = None
    with caplog.at_level("WARNING"):
        pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="raise")
    assert caplog.text == ""


def test_phase_vector_rejects_bad_on_stale(pair):
    with pytest.raises(ValueError, match="on_stale"):
        pair.snap_layer_phase_vector(0, theta=1.0, max_fock=2, on_stale="explode")
