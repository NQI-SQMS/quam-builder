"""Tests for the filtered Fock-state preparation on CavityTransmonPair.

The property that matters most is the no-op guarantee: with every filter flag False,
``fock_prep_qua_filtered`` must emit exactly the QUA the bare ladder helpers emit, so
adding it to ~15 existing calibration nodes cannot change what they measure.

These build real QUA programs (no QOP needed) and compare their serialised bodies.
"""
import pytest

from qm.qua import align, declare, fixed, program

from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    CavityTransmonPair,
    SidebandTransition,
)


# ---------------------------------------------------------------------------
# Minimal stand-ins: only the attributes the QUA generation actually reads.
# ---------------------------------------------------------------------------


class _FakePulse:
    def __init__(self, amplitude=None, length=None, threshold=None):
        self.amplitude = amplitude
        self.length = length
        self.threshold = threshold


class _FakeChannel:
    def __init__(self, name, intermediate_frequency=100e6, rf=5e9):
        self.name = name
        self.intermediate_frequency = intermediate_frequency
        self.RF_frequency = rf
        self.operations = {
            "x180": _FakePulse(length=52),
            "x90": _FakePulse(length=52),
            "EF_x180": _FakePulse(length=52),
            "selective_x180": _FakePulse(length=5000),
            "sideband_square": _FakePulse(amplitude=0.9),
            "sideband_ramp_up": _FakePulse(length=200),
            "sideband_ramp_down": _FakePulse(length=200),
            "readout": _FakePulse(length=2000, threshold=1e-4),
        }
        self.played = []
        self.freqs = []

    def play(self, op, **kw):
        self.played.append(op)

    def update_frequency(self, f):
        self.freqs.append(int(f))

    def wait(self, *a):
        pass

    def measure(self, *a, **kw):
        pass


class _FakeResonator(_FakeChannel):
    def __init__(self):
        super().__init__("res")
        self.depletion_time = 4000
        self.gef_centers = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        self.GEF_frequency_shift = 0


class _FakeQubit:
    def __init__(self):
        self.name = "q1"
        self.xy = _FakeChannel("q1.xy")
        self.resonator = _FakeResonator()
        self.anharmonicity = -200e6
        self.thermalization_time = 20_000

    def readout_state(self, state=None, **kw):
        from qm.qua import assign

        if state is not None:
            assign(state, 1)

    def readout_state_gef(self, state, **kw):
        from qm.qua import assign

        assign(state, 0)

    def reset(self, *a, **kw):
        pass

    def reset_qubit_active_gef(self, *a, **kw):
        pass


@pytest.fixture
def pair():
    p = CavityTransmonPair(
        qubit_name="q1",
        cavity_mode_name="alice",
        chi=-472_594.0,
        parity_time=1.058e-6,
    )
    p.sideband_drive = _FakeChannel("sideband", intermediate_frequency=50e6, rf=4.4e9)
    for k in range(4):
        p.transitions[f"f{k}g{k+1}"] = SidebandTransition(
            RF_frequency=4.4e9 - k * 1e6,
            pi_flat_top_length_ns=4000,
            delta_f_focka=0.0 if k == 0 else -1e3 * k,
        )
    return p


@pytest.fixture
def qubit():
    return _FakeQubit()


def _body(prog):
    """Serialised QUA body, comments stripped."""
    from qm import generate_qua_script

    src = generate_qua_script(prog)
    return [l for l in src.splitlines() if not l.strip().startswith("#")]


def _emit(fn):
    with program() as prog:
        fn()
    return _body(prog)


# ---------------------------------------------------------------------------
# The no-op guarantee
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", [1, 2, 3])
def test_filtered_matches_bare_ladder_when_filters_off(pair, qubit, level):
    """sfo + no filters must be byte-identical to fock_prep_qua."""
    bare = _emit(lambda: pair.fock_prep_qua(level, qubit))
    filtered = _emit(lambda: pair.fock_prep_qua_filtered(level, qubit))
    assert bare == filtered


def test_filtered_matches_bare_sfp_when_filters_off(pair, qubit):
    """sfp without an accept flag must be byte-identical to fock_prep_qua_sfp."""
    bare = _emit(lambda: pair.fock_prep_qua_sfp(2, qubit, 1, 20))
    filtered = _emit(lambda: pair.fock_prep_qua_filtered(2, qubit, protocol="sfp"))
    assert bare == filtered


def test_filtered_matches_bare_pc_when_filters_off(pair, qubit):
    bare = _emit(lambda: pair.fock_prep_qua_pc(2, qubit))
    filtered = _emit(lambda: pair.fock_prep_qua_filtered(2, qubit, protocol="pc"))
    assert bare == filtered


def test_sfp_accept_flag_does_not_change_the_ladder(pair, qubit):
    """Passing `accepted` adds bookkeeping, never pulses."""
    def played(fn):
        qubit.xy.played.clear()
        _emit(fn)
        return list(qubit.xy.played)

    bare = played(lambda: pair.fock_prep_qua_sfp(2, qubit, 1, 20))
    with_flag = played(
        lambda: pair.fock_prep_qua_sfp(2, qubit, 1, 20, accepted=declare(bool))
    )
    assert bare == with_flag


# ---------------------------------------------------------------------------
# The filters themselves
# ---------------------------------------------------------------------------


def test_vacuum_filter_plays_selective_pi_at_fock_zero(pair, qubit):
    _emit(lambda: pair.vacuum_filter_qua(qubit, declare(bool)))
    assert "selective_x180" in qubit.xy.played
    # Probed at the n=0 dressed frequency, then restored to the nominal IF.
    assert pair.ge_if_at_fock(qubit, 0) in qubit.xy.freqs
    assert qubit.xy.freqs[-1] == int(qubit.xy.intermediate_frequency)


def test_vacuum_filter_without_transmon_check_skips_gef_readout(pair, qubit):
    a = _emit(lambda: pair.vacuum_filter_qua(qubit, declare(bool), check_transmon=True))
    b = _emit(lambda: pair.vacuum_filter_qua(qubit, declare(bool), check_transmon=False))
    assert len(b) < len(a)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_vacuum_filter": True},
        {"use_ff_filter": True},
        {"use_parity_filter": True},
        {"use_vacuum_filter": True, "use_ff_filter": True, "use_parity_filter": True},
    ],
)
def test_every_filter_combination_builds(pair, qubit, kwargs):
    body = _emit(
        lambda: pair.fock_prep_qua_filtered(
            2, qubit, reset_fn=lambda: None, **kwargs
        )
    )
    assert body


def test_postselect_mode_needs_no_reset_fn(pair, qubit):
    body = _emit(
        lambda: pair.fock_prep_qua_filtered(
            2, qubit, mode="postselect", use_vacuum_filter=True
        )
    )
    assert body


def test_retry_mode_requires_reset_fn(pair, qubit):
    with pytest.raises(ValueError, match="reset_fn"):
        _emit(
            lambda: pair.fock_prep_qua_filtered(
                2, qubit, mode="retry", use_vacuum_filter=True
            )
        )


def test_retry_loop_calls_reset_fn(pair, qubit):
    calls = []
    _emit(
        lambda: pair.fock_prep_qua_filtered(
            2, qubit, mode="retry", use_vacuum_filter=True, reset_fn=lambda: calls.append(1)
        )
    )
    # Emitted once into the while_ body (QUA loops at runtime, not at build time).
    assert len(calls) == 1


def test_level_zero_skips_the_ladder_but_keeps_the_vacuum_filter(pair, qubit):
    qubit.xy.played.clear()
    _emit(
        lambda: pair.fock_prep_qua_filtered(
            0, qubit, mode="postselect", use_vacuum_filter=True
        )
    )
    assert "selective_x180" in qubit.xy.played
    assert "EF_x180" not in qubit.xy.played  # no rungs climbed


def test_ff_filter_forces_sfp_protocol(pair, qubit):
    """use_ff_filter needs the per-rung herald, so it overrides protocol='sfo'."""
    qubit.resonator.gef_centers = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    sfo = _emit(
        lambda: pair.fock_prep_qua_filtered(
            2, qubit, protocol="sfo", use_ff_filter=True, reset_fn=lambda: None
        )
    )
    sfp = _emit(
        lambda: pair.fock_prep_qua_filtered(
            2, qubit, protocol="sfp", use_ff_filter=True, reset_fn=lambda: None
        )
    )
    assert sfo == sfp


def test_pc_and_ff_filter_are_mutually_exclusive(pair, qubit):
    with pytest.raises(ValueError, match="use_ff_filter"):
        _emit(
            lambda: pair.fock_prep_qua_filtered(
                2, qubit, protocol="pc", use_ff_filter=True, reset_fn=lambda: None
            )
        )


def test_unknown_mode_rejected(pair, qubit):
    with pytest.raises(ValueError, match="mode"):
        _emit(lambda: pair.fock_prep_qua_filtered(2, qubit, mode="nonsense"))


def test_save_ff_per_rung_length_is_checked(pair, qubit):
    from qm.qua import declare_stream

    with pytest.raises(ValueError, match="one stream per rung"):
        _emit(
            lambda: pair.fock_prep_qua_sfp(
                3, qubit, 1, 20, save_ff_per_rung=[declare_stream()]
            )
        )
