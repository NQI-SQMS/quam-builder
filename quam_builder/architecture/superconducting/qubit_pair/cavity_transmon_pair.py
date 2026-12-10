# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../cavity/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""QUAM component for a qubit–cavity dispersive coupling pair.

Stores the hardware and calibration parameters that describe the coupling
between one transmon qubit and one storage cavity mode (e.g. Alice or Bob),
including the dedicated IQ drive channel used for the |f,0⟩↔|g,1⟩ sideband
(f0g1) transition.

This component is the cavity analogue of
:class:`~quam_builder.architecture.superconducting.qubit_pair.FixedFrequencyTransmonPair`:
it represents a *qubit–cavity* coupling rather than a *qubit–qubit* coupling,
and stores the per-pair calibration data that cannot live on either the qubit
or the cavity alone.
"""
import logging
from contextlib import nullcontext
from dataclasses import field
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np

from quam.core import QuamComponent, quam_dataclass
from quam_builder.architecture.superconducting.components.xy_drive import XYDriveIQ
from qm.qua import (
    align,
    assign,
    declare,
    fixed,
    frame_rotation_2pi,
    if_,
    else_,
    reset_frame,
    save,
    strict_timing_,
    wait,
    while_,
)

_logger = logging.getLogger(__name__)

__all__ = [
    "CavityTransmonPair",
    "QSwitchReset",
    "SidebandStarkPulseRecord",
    "SidebandTransition",
    "DEFAULT_SNAP_LENGTH_NS",
    "SNAP_GAUSSIAN_CHOP",
    "snap_operation_name",
]

#: Default length [ns] of the gaussian SNAP tone when a transition does not set its
#: own ``snap_length_ns``.  1000 ns is short enough that two of them fit inside the
#: cavity coherence budget of a multi-layer sequence, and long enough to resolve the
#: ~0.9 MHz rung spacing of this sample.
DEFAULT_SNAP_LENGTH_NS = 1000

#: The gaussian SNAP tone is truncated at ``sigma = length / SNAP_GAUSSIAN_CHOP``,
#: with no baseline subtraction.  4.0 matches the convention the transmon ge/ef
#: gaussian pulses are built with, so the two share a shape vocabulary.
SNAP_GAUSSIAN_CHOP = 4.0


def snap_operation_name(k: int) -> str:
    """Name of the gaussian SNAP operation for transition ``f{k}g{k+1}``.

    Follows the same ``f{k}g{k+1}_<role>`` convention as the per-level π operation
    that :meth:`CavityTransmonPair.resolve_sb_op` looks for, so the two sideband
    waveforms of one rung sit next to each other in ``sideband_drive.operations``.
    """
    return f"f{int(k)}g{int(k) + 1}_snap"


@quam_dataclass
class SidebandStarkPulseRecord(QuamComponent):
    """Snapshot of the sideband pulse settings a stored Stark phase was measured with.

    The parasitic phases in ``SidebandTransition.stark_phases`` are properties of
    the *pulse* (rung, length, amplitude, shape), not of the sequence the SNAP
    layer sits in, and they scale roughly as 1 / (pulse length).  Storing the
    settings they were measured at lets a later compile step detect that a stored
    phase has gone stale because the sideband pulse was re-calibrated, instead of
    silently applying a wrong correction.

    Compare against the live settings with
    :meth:`CavityTransmonPair.current_stark_pulse_record` and :meth:`matches`.

    Attributes:
        sideband_amplitude:    Amplitude [V] of the ``sideband_square`` operation on
                               ``CavityTransmonPair.sideband_drive`` at measurement time.
        pi_flat_top_length_ns: Flat-top duration [ns] of the π-pulse the SNAP layer
                               was built from (i.e. the ``pi_flat_top_length_ns`` of
                               the owning :class:`SidebandTransition`, or the explicit
                               override the node was run with).
        ramp_length_ns:        Length [ns] of one ``sideband_ramp_up`` /
                               ``sideband_ramp_down`` sin² ramp.  The total π-pulse
                               length is ``pi_flat_top_length_ns + 2 × ramp_length_ns``.
        n_rep:                 Number of SNAP layers the fringe was amplified over in
                               the measuring node.  Provenance only — the stored
                               phases are already per-layer (the node divides the
                               measured fringe shift by ``n_rep``), so this does not
                               take part in the staleness comparison.
        waveform:              Which sideband waveform the layer was built from:
                               ``"flattop"`` (the composed sin²-ramp + square envelope
                               that also plays the ladder π) or ``"gaussian"`` (the
                               dedicated SNAP tone).  The two have different envelopes
                               and different amplitudes, so a phase measured with one
                               does not describe the other — hence this takes part in
                               the staleness comparison.
        snap_amplitude:        Amplitude [V] of the gaussian SNAP tone at measurement
                               time.  ``None`` for a flat-top layer.
        snap_length_ns:        Length [ns] of the gaussian SNAP tone at measurement
                               time.  ``None`` for a flat-top layer.
    """

    sideband_amplitude: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None
    ramp_length_ns: Optional[int] = None
    n_rep: Optional[int] = None
    waveform: Optional[str] = None
    snap_amplitude: Optional[float] = None
    snap_length_ns: Optional[int] = None

    #: Fields that define pulse identity, and so decide staleness.  ``n_rep`` is
    #: deliberately excluded: it is an amplification factor, not a pulse property.
    _IDENTITY_FIELDS = (
        "sideband_amplitude",
        "pi_flat_top_length_ns",
        "ramp_length_ns",
        "waveform",
        "snap_amplitude",
        "snap_length_ns",
    )

    def matches(self, other: "SidebandStarkPulseRecord", rel_tol: float = 1e-6) -> bool:
        """Return True when *other* describes the same sideband pulse as ``self``.

        Compares only the pulse-identity fields (amplitude, flat-top length, ramp
        length); ``n_rep`` is ignored.  A field that is ``None`` on either side is
        treated as unknown and therefore **not** a mismatch, so a partially filled
        record never spuriously reports staleness.

        Args:
            other:   The record to compare against, typically the live one from
                     :meth:`CavityTransmonPair.current_stark_pulse_record`.
            rel_tol: Relative tolerance for the float comparison of the amplitude.
        """
        if other is None:
            return False
        for name in self._IDENTITY_FIELDS:
            a, b = getattr(self, name), getattr(other, name)
            if a is None or b is None:
                continue
            if isinstance(a, str) or isinstance(b, str):
                if str(a) != str(b):
                    return False
            elif isinstance(a, float) or isinstance(b, float):
                scale = max(abs(float(a)), abs(float(b)), 1e-30)
                if abs(float(a) - float(b)) / scale > rel_tol:
                    return False
            elif int(a) != int(b):
                return False
        return True

    def describe(self) -> str:
        """Return a short one-line human-readable summary, for log and error messages."""
        if self.waveform == "gaussian":
            return (
                f"gaussian: amp={self.snap_amplitude} V, "
                f"length={self.snap_length_ns} ns, "
                f"n_rep={self.n_rep}"
            )
        return (
            f"{self.waveform or 'flattop'}: amp={self.sideband_amplitude}, "
            f"flat_top={self.pi_flat_top_length_ns} ns, "
            f"ramp={self.ramp_length_ns} ns, "
            f"n_rep={self.n_rep}"
        )


@quam_dataclass
class SidebandTransition(QuamComponent):
    """Calibration data for a single f{k}g{k+1} sideband transition.

    Each entry in ``CavityTransmonPair.transitions`` stores calibration data for
    one f{k}g{k+1} sideband transition.  The key is ``"f{k}g{k+1}"``
    (e.g. ``"f0g1"``, ``"f1g2"``).

    Calibration workflow per transition k:

    1. Node 06  (fNgN1 spectroscopy)      → ``RF_frequency``
    2. Node 06b (fNgN1 time Rabi)         → ``pi_flat_top_length_ns``, ``rabi_rate_hz``
    3. Node 06c (fNgN1 Ramsey)            → refined ``RF_frequency``
    4. Node 06d (ge IQ blobs @ Fock k+1)  → ``ge_iq_threshold``
    5. Node 06e (qubit ge @ Fock k)       → ``delta_f_focka`` (and ``CavityTransmonPair.chi`` when k=0)
    6. Node 06f (ge Ramsey @ Fock k)      → refined ``delta_f_focka`` (and ``CavityTransmonPair.chi`` when k=0)
    7. Node 06g (qubit ef @ Fock k)       → ``ef_delta_f_focka``
    8. Node 06h (ef Ramsey @ Fock k)      → refined ``ef_delta_f_focka``
    9. Node 06i (resonator spec @ Fock k) → ``resonator_f_fock_hz``
   10. Node 12  (cavity reset test)        → ``sideband_cooling_time``
   11. Node 20  (fNgN1 pulse-train fidelity) → ``decay``
   12. Node 27  (fNgN1 driven coherence)   → ``driven_T1``, ``driven_Tphi``, ``swap_fidelity``

    **Two waveforms per transition.**  Steps 1-3 above calibrate the *regular*
    sideband pulse: the composed flat-top (``sideband_ramp_up`` →
    ``sideband_square`` → ``sideband_ramp_down``) that plays the ladder π, Fock
    preparation and active cooling.  A sideband SNAP layer wants a different pulse —
    short, fixed-length, gaussian — and that one has its own calibration chain:

   13. Node 23  (SNAP spectroscopy)        → ``snap_detuning_hz`` (first estimate)
   14. Node 24  (SNAP amplitude)           → ``snap_amplitude``
   15. Node 25  (SNAP line echo)           → refined ``snap_detuning_hz``
   16. Node 22  (SNAP Stark phase)         → ``snap_theta_offset``, ``stark_phases``

    The two sets are independent: recalibrating the flat-top π does not move the
    gaussian tone's numbers, and vice versa.  Nodes 23-25 must be run in order, and
    23 re-run after 24, because the tone Stark-shifts its own line in proportion to
    its power.

    Attributes:
        RF_frequency:         Calibrated sideband RF frequency [Hz].
        pi_flat_top_length_ns: Flat-top duration [ns] of the shaped (ramp + flat-top
                              + ramp) π-pulse.  The total pulse length is
                              ``pi_flat_top_length_ns + 2 × ramp_length``.
        rabi_rate_hz:         Sideband Rabi frequency [Hz] extracted from the
                              time-Rabi fit (node 26b).
        ge_iq_threshold:      Readout I-quadrature threshold [QUA demod units] for
                              qubit ge state discrimination when the cavity is in
                              Fock state |k+1⟩.  Required because the large chi
                              dispersive shift (~282 MHz) moves the readout resonator
                              IQ response, invalidating the vacuum-calibrated threshold.
                              Calibrated by node 26d.
        delta_f_focka:        Nonlinear correction [Hz] to the qubit ge dispersive shift
                              at Fock state |k+1⟩, defined as the deviation from the
                              linear approximation: ``delta_f_focka = chi_measured - (k+1) × chi``,
                              where ``chi`` is the per-photon dispersive shift stored on
                              ``CavityTransmonPair``.  By convention ``delta_f_focka = 0``
                              for the f0g1 transition (k=0), since ``chi`` itself is
                              defined from that measurement.  Non-zero values at higher k
                              capture Kerr nonlinearity.  Calibrated by node 26e.
        ef_delta_f_focka:     Deviation [Hz] of the qubit ef transition frequency from the
                              vacuum anharmonicity when the cavity is in Fock state |k+1⟩,
                              defined as ``[ω_ef(k+1) - ω_ge(k+1)] - α``, where α is the
                              bare anharmonicity.  Zero means the ef-ge gap equals α; a
                              non-zero value is the photon-number-dependent Kerr correction
                              to the ef transition.  Calibrated by node 26g.
        T2ramsey:             Sideband dephasing time T2* [ns], extracted from the decaying
                              cosine fit of the sideband Ramsey experiment.  Named to match
                              ``Transmon.T2ramsey`` and ``CavityMode.T2ramsey``, which hold
                              the same quantity for their own transitions.  Previously
                              ``dephasing``, and before that ``T2_star_ns``; old state files
                              are migrated on load.  Calibrated by node 06c.

                              Note the unit mismatch with its namesakes, which is historical:
                              this one is in **nanoseconds**, while the qubit's and cavity's
                              ``T2ramsey`` are in **seconds**.
        resonator_f_fock_hz:  Readout resonator RF frequency [Hz] when the storage
                              cavity is in Fock state |k+1⟩.  Tracks the photon-number-
                              dependent frequency shift of the readout resonator due to
                              higher-order qubit-cavity-resonator cross-Kerr coupling.
                              Calibrated by node 26i.
        sideband_cooling_time: Flat-top duration [ns] at which holding the sideband
                              drive on this rung drains the level with probability
                              ``target_P0``, measured by node 12 (cavity reset test).
                              This is a *driven-dissipation* duration — many transmon
                              |f⟩ lifetimes, typically hundreds of µs — and is not the
                              same quantity as ``pi_flat_top_length_ns``, which is a
                              coherent gate duration some hundreds of ns long.  Used as
                              the default sideband pulse duration during active cavity
                              cooling when no explicit duration is passed; see
                              :meth:`CavityTransmonPair.resolve_cooling_flat_top_clk`
        sideband_cooling_amplitude_scale: Amplitude scale the cooling tone is held at on
                              this rung, and therefore the amplitude at which
                              ``sideband_cooling_time`` was measured.  ``None`` means the
                              calibrated amplitude, unscaled.

                              The two belong together: the cooling time depends strongly
                              on the amplitude (measured on q1/alice, f0g1: t95 under
                              10 µs at full amplitude, over 600 µs at 0.2), so a stored
                              duration without its amplitude is not interpretable.  See
                              :meth:`CavityTransmonPair.resolve_cooling_amplitude_scale`.

                              Lower is better for the *quality* of the reset.  At full
                              amplitude the tone drives an already-empty cavity back out
                              of vacuum, so draining and refilling settle well short of
                              vacuum; the refill vanishes within error by a scale of 0.2
                              and the steady-state vacuum improves from 0.29 to 0.70.
                              The cost is that cooling slows roughly as the square of the
                              scale, so lowering this without lengthening
                              ``sideband_cooling_time`` to match looks exactly like the
                              reset breaking.
                              for the fallback chain applied when a rung is not yet
                              calibrated.  Populated per rung by node 12 when run with
                              ``max_fock_level > 1``.  ``None`` until calibrated.
                              Must be a multiple of 4 ns.
        decay:                Population-decay time constant [ns] of the f{k}g{k+1} SWAP
                              operation, extracted from the sideband pulse-train fidelity
                              calibration (Appendix F pulse-train protocol of
                              `Fast Sideband Control of a Weakly Coupled Multimode Bosonic
                              Memory <https://arxiv.org/abs/2503.10623>`_): the qubit is
                              prepared in |f,k⟩ and the calibrated f{k}g{k+1} π-pulse is
                              applied N times (N even, so the ideal noiseless outcome is
                              |f,k⟩ for every N); the surviving |f,k⟩ population is fit to
                              a single exponential decay vs. N, and ``decay`` is that decay
                              constant converted to a time via the calibrated per-pulse
                              duration.  Distinct from ``T2ramsey``: this captures the
                              amplitude/energy-relaxation-like error accumulated by the
                              repeated SWAP operation itself, rather than the sideband
                              transition's intrinsic Ramsey coherence time.  ``None`` until
                              calibrated by node 20.
        driven_T1:            Relaxation time 1/κ₁ [ns] of the f{k}g{k+1} manifold while the
                              sideband is *continuously* driven, from the midline decay of the
                              driven vacuum-Rabi fringe (node 27).  Counts every process that
                              removes population from {|f,k⟩, |g,k+1⟩} altogether — transmon
                              f→e→g relaxation and cavity loss.  ``None`` until calibrated.
        driven_Tphi:          Pure dephasing time 1/κ_φ [ns] of the driven f{k}g{k+1}
                              transition, from the decay of the fringe *contrast* (node 27).
                              The contrast collapses at κ₁ + κ_φ while the midline collapses at
                              κ₁, and that difference is what makes the two separable from one
                              trace.  Distinct from ``T2ramsey``, which is the undriven Ramsey
                              coherence.  ``None`` until calibrated.
        swap_fidelity:        Fidelity of one full f{k}g{k+1} SWAP implied by the node 27 rates,
                              ``1 - (π/4)(κ₁ + κ_φ/2)/g`` evaluated at the fitted coupling.
                              This is a coherence-limited *ceiling*: it assumes a perfectly
                              calibrated pulse, so it is normally higher than what the node 20
                              pulse train measures end to end.  A large gap between the two
                              points at pulse calibration error rather than at the transition.
                              ``None`` until calibrated.
    """

    RF_frequency: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None
    rabi_rate_hz: Optional[float] = None
    ge_iq_threshold: Optional[float] = None
    delta_f_focka: Optional[float] = None
    ef_delta_f_focka: Optional[float] = None
    T2ramsey: Optional[float] = None
    resonator_f_fock_hz: Optional[float] = None
    sideband_cooling_time: Optional[int] = None
    sideband_cooling_amplitude_scale: Optional[float] = None
    decay: Optional[float] = None
    driven_T1: Optional[float] = None
    driven_Tphi: Optional[float] = None
    swap_fidelity: Optional[float] = None

    snap_amplitude: Optional[float] = None
    """Peak amplitude [V] of the *gaussian* SNAP tone on this rung — the measured π,
    written by node 24 (sideband SNAP amplitude).

    The two sideband waveforms are parameterised differently, and deliberately so.
    The flat-top π keeps a fixed amplitude (``sideband_square.amplitude``, 0.9 V on
    this sample) and varies its **duration** per rung (``pi_flat_top_length_ns``).
    The gaussian SNAP tone keeps a fixed **length** (``snap_length_ns``) and varies
    its amplitude per rung, because a SNAP layer's two π pulses must be short and of
    equal duration on every rung a sequence touches.

    ``None`` means the tone has never been calibrated on this rung; callers should
    then fall back to an equal-area seed seeded from the flat-top π (see
    :meth:`CavityTransmonPair.snap_seed_amplitude`), which is good to roughly 10-20 %.
    Set it back to ``None`` after a drive-gain change: a measured literal does not
    track the hardware, and a stale one is worse than a seed."""

    snap_amplitude_calibrated: bool = False
    """True once node 24 has *measured* ``snap_amplitude``; False while it is only
    the equal-area seed the builder wrote.

    The field exists because ``snap_amplitude`` must always hold a usable number —
    the gaussian operation's amplitude is a live QuAM reference to it, so leaving it
    ``None`` would make ``generate_config()`` fail — and a seed is therefore
    indistinguishable from a measurement by value alone.  Nodes print which they are
    using, and node 23 marks its ``snap_detuning_hz`` provisional while this is False.

    Set it back to False (and re-run node 24) after a drive-gain change: a measured
    literal does not track the hardware."""

    snap_length_ns: Optional[int] = None
    """Length [ns] of the gaussian SNAP tone on this rung.  ``None`` falls back to
    :data:`DEFAULT_SNAP_LENGTH_NS`.  Must be a multiple of 4 ns.

    The tone is a truncated gaussian with ``sigma = length / 4`` and no baseline
    subtraction.  Its spectral width — and so the width of every line this tone
    measures — scales as ``1 / length``, which is why the calibration nodes scale
    their default sweep spans by ``DEFAULT_SNAP_LENGTH_NS / snap_length_ns``.

    A tone at a different length is a *different tone*: it has its own π amplitude,
    its own ``snap_detuning_hz`` and its own ``snap_theta_offset``.  Changing this
    invalidates all three."""

    snap_detuning_hz: Optional[float] = None
    """Offset [Hz] of the gaussian SNAP tone's resonance from ``RF_frequency``.

    The SNAP tone is far shorter than the ladder π at the same pulse area, so it
    drives harder and AC-Stark-shifts *its own* transition.  A SNAP tone played at
    the ladder line is therefore most of a linewidth off resonance.  This field is
    that pull, so the frequency a SNAP layer actually plays at is
    ``RF_frequency + snap_detuning_hz`` (see
    :meth:`CavityTransmonPair.snap_transition_rf`).

    Expect a **negative** value — the shift is level repulsion — of order
    −100 kHz to −350 kHz for a 1000 ns tone on this sample, scaling roughly as the
    square of the tone amplitude.

    Written by node 23 (SNAP spectroscopy) as a first estimate and refined by
    node 25 (SNAP line echo), which adds its fitted correction to whatever is stored.
    Because the pull follows the drive power, **re-running node 24 invalidates it**:
    an amplitude change of more than a few percent should be followed by node 23
    again.  ``None`` means unmeasured, and callers treat it as 0.0."""

    stark_phases: Dict[str, float] = field(default_factory=dict)
    """Parasitic AC-Stark phases [rad] that one SNAP layer on *this* sideband
    transition leaves on the Fock levels it does not address, keyed by the
    **receiving Fock level as a decimal string** (``"1"``, ``"2"``, …).  String
    keys are used so the dict survives JSON serialisation unchanged.

    **Sign convention.**  A SNAP layer acts on the cavity as

        |m⟩  →  exp(i · phi_m) |m⟩,      phi_0 = 0,

    i.e. ``|0⟩`` has no sideband partner and is the phase reference.  The value
    stored here is ``phi_m`` for a level ``m`` the layer does **not** address,
    in radians, wrapped to ``(-pi, pi]``.

    The phase is stored **per layer**: the measuring node divides the fringe
    shift it observes by its ``n_rep``, so these values are directly usable for
    a single layer and must be multiplied by the repetition count by the caller.

    Which level receives which phase follows from the rung geometry.  Transition
    ``f{k}g{k+1}`` is the two-photon transition ``|f,k⟩ ↔ |g,k+1⟩``; a layer on
    it addresses Fock level ``k+1`` and off-resonantly drives the neighbouring
    rung, Stark-shifting the level that rung addresses.  So on this sample:

    * ``transitions["f0g1"].stark_phases["2"]``  — phase left on ``|2⟩`` by an
      f0g1 layer (``s12`` in the node's notation).
    * ``transitions["f1g2"].stark_phases["1"]``  — phase left on ``|1⟩`` by an
      f1g2 layer (``s21``).

    This holds the AC-Stark phase **only**.  The cavity self-Kerr phase depends
    on elapsed time rather than on a pulse, and is cancelled by the equal-timing
    reference branch of the measuring node, so it is deliberately not folded in
    here.  Calibrated by node 22 (sideband SNAP Stark phase)."""

    stark_pulse_record: Optional[SidebandStarkPulseRecord] = None
    """The sideband pulse settings ``stark_phases`` (and ``snap_theta_offset``)
    were measured at.  ``None`` until calibrated by node 22.  Compare against
    :meth:`CavityTransmonPair.current_stark_pulse_record` to detect that the
    stored phases went stale because the sideband pulse was re-calibrated — the
    phases scale roughly as 1 / (pulse length), so they do not survive a change
    of amplitude, flat-top length or ramp length."""

    snap_theta_offset: Optional[float] = None
    """Measured offset [rad] of the phase knob of a SNAP layer on this transition,
    for the level the layer *does* address (Fock ``k+1`` for ``f{k}g{k+1}``).

    A layer programmed with angle ``theta`` actually writes
    ``theta + snap_theta_offset`` on the addressed level.  Measured by
    configuration C of node 22, which programs a known ``theta`` on the addressed
    level and checks that the node returns it.  ``None`` means the offset has not
    been measured, or was measured and found negligible, and callers should treat
    it as ``0.0``.  Same radian sign convention as ``stark_phases``."""


@quam_dataclass
class QSwitchReset(QuamComponent):
    """Calibration data for the Q-switch (readout-assisted) cavity reset.

    The Q-switch is a pump tone that parametrically bridges the storage cavity mode
    and the lossy readout resonator, turning on a beam-splitter coupling
    ``g_bs (a† b + a b†)``.  In the overdamped limit ``g_bs << kappa`` the cavity
    inherits an engineered decay rate

        Gamma_qs = 4 g_bs² / kappa,

    i.e. the cavity's quality factor is *switched* down for as long as the pump is on
    and photons leave through the resonator.  The mechanism is therefore unrelated to
    the sideband cooling of :class:`SidebandTransition` and
    :meth:`~quam_builder.architecture.superconducting.cavity.cavity_mode.CavityMode.reset_cavity_active_sideband`:
    there is one line and one rate for the whole mode rather than one per rung, no
    transmon excitation is involved, and the drained population leaves via the
    resonator instead of via the transmon's f→e decay.  That is why the calibration
    lives in a single object on the pair rather than in ``transitions``.

    Because ``Gamma_qs`` is quadratic in the pump amplitude, the frequency, amplitude
    and duration calibrations are coupled, and the nodes are meant to run in that
    order (28 → 29 → 30): the line pulls with power, the rate then sets the duration.

    Attributes:
        RF_frequency:      Calibrated pump frequency [Hz] at which the conversion is
                           resonant.  Written by node 28 (Q-switch spectroscopy),
                           which also writes it to ``q_switch_drive.RF_frequency`` so
                           the channel's inferred IF follows.  ``None`` until
                           calibrated.
        amplitude_scale:   Operating ``amplitude_scale`` for the Q-switch pulses,
                           relative to the amplitude stored on ``q_switch_square``.
                           Written by node 29 (amplitude sweep) as the point where the
                           rate has saturated but the transmon is not yet being heated.
                           ``None`` until calibrated; callers treat that as 1.0.
        reset_time:        Flat-top duration [ns] that drains the cavity to
                           ``target_P0``.  Written by node 30 (reset test) and used as
                           the default duration by :meth:`CavityTransmonPair.resolve_q_switch_duration_clk`.
        rate_hz:           Fitted engineered decay rate ``Gamma_qs`` [s⁻¹] from the
                           exponential drain of node 30.  ``1 / rate_hz`` is the 1/e
                           reset time.
        passive_rate_hz:   Same rate measured on node 30's timing-matched passive
                           reference arm (pump amplitude scaled to zero), i.e. the
                           cavity's own decay.  ``None`` when no reference was taken.
        speedup:           ``rate_hz / passive_rate_hz`` — how much faster the switched
                           cavity decays than the unswitched one.  This is the figure
                           of merit for the protocol.
        P0_max:            Best drained probability observed, the floor set by readout
                           infidelity and residual thermal population.
        target_P0:         The target ``reset_time`` was extracted at, recorded so a
                           later reader knows what the stored duration guarantees.
    """

    RF_frequency: Optional[float] = None
    amplitude_scale: Optional[float] = None
    reset_time: Optional[int] = None
    rate_hz: Optional[float] = None
    passive_rate_hz: Optional[float] = None
    speedup: Optional[float] = None
    P0_max: Optional[float] = None
    target_P0: Optional[float] = None


@quam_dataclass
class CavityTransmonPair(QuamComponent):
    """QUAM component describing the dispersive coupling between a transmon qubit
    and a single storage cavity mode.

    This object stores:

    * The names of the coupled qubit and cavity mode (used to look them up in the
      QUAM root ``qubits`` and ``cavities`` dictionaries).
    * Calibrated coupling parameters: dispersive shift ``chi`` and displacement
      calibration constant ``displacement_k``.
    * The dedicated sideband drive channel (``sideband_drive``) used to drive the
      |f,0⟩↔|g,1⟩ transition for photon-number-resolved measurements.
    * Per-transition sideband calibration data in ``transitions`` (replaces the old
      ad-hoc ``extras`` dict for sideband parameters).

    **Calibration workflow:**

    1. Node 21 (f0g1 spectroscopy) finds the sideband RF frequency and stores it
       in ``sideband_drive.RF_frequency`` and ``transitions["f0g1"].RF_frequency``.
    2. Node 22 (f0g1 Rabi / power Rabi) calibrates the sideband π-pulse amplitude
       and stores it in ``sideband_drive.operations["f0g1_pi"].amplitude``.
    3. Node 26 / 28 measure the dispersive shift ``chi``.
    4. Node 28 (PNS displacement calibration) or 30 (Ramsey displacement calibration)
       calibrates the displacement constant ``displacement_k``.
    5. Nodes 28–28f calibrate per-transition sideband data stored in ``transitions``.

    Attributes:
        qubit_name:       Name of the coupled transmon qubit (e.g. ``"q1"``).
                          Must match a key in the QUAM root ``qubits`` dict.
        cavity_mode_name: Name of the cavity mode (e.g. ``"alice"`` or ``"bob"``).
                          Must match a key in the parent ``Cavity`` object.
        chi:              Full per-photon qubit frequency shift [Hz], defined as
                          ω_q(n) = ω_q + chi·n.  Stored with its physical sign:
                          for typical transmon-cavity systems chi < 0 (more
                          photons lower the qubit frequency).
                          ``|chi|`` equals the PNRS peak spacing (n=0→n=1).
                          Calibrated by nodes 24 / 25 / 28 / 30.
                          ``None`` until first calibration.
        displacement_k:   Displacement calibration constant k such that the mean
                          photon number n̄ = k · A², where A is the
                          ``displacement`` pulse ``amplitude_scale``.
                          Calibrated by node 28 or 30.  ``None`` until first calibration.
        displacement_alpha_max: Maximum photon number (|α|) reachable with amplitude_scale=1.
                          Computed by node 22 from the OPX+ DAC ceiling (0.5 V) and
                          firmware headroom (1.9): alpha_max = 0.5 / (base_amp × sigma × 1.9).
                          The displacement pulse amplitude is set to base_amp × sigma × alpha_max
                          ≈ 0.263 V, so amplitude_scale ∈ [0, 1.9] spans [0, alpha_max × 1.9]
                          photons.  ``None`` until first calibration by node 22.
        parity_time:      Experimentally calibrated parity time τ [seconds] for
                          Wigner tomography.  This is the dispersive Ramsey wait
                          duration such that each cavity photon imprints phase π
                          on the qubit: χ_eff · τ = π.  Differs from the
                          analytical estimate 1/(2·|chi|) due to AC Stark shifts,
                          higher-order dispersive terms, and finite pulse lengths.
                          Calibrated by node 30.  ``None`` until first calibration.
        sideband_drive:   IQ drive channel for the |f,0⟩↔|g,1⟩ sideband transition.
                          Typically wired to a dedicated Octave RF output with an
                          external LO at ~8 GHz; the IF spans ±500 MHz to reach
                          RF_frequency ≈ 2·f_ge + α − f_cavity (~3–4 GHz).
                          ``None`` if no sideband drive is wired for this pair.
        q_switch_drive:   Pump channel for the Q-switch cavity reset, which converts
                          cavity photons into the lossy readout resonator.  See
                          :class:`QSwitchReset`.  ``None`` if no Q-switch line is wired.
        q_switch:         Q-switch reset calibration (frequency, amplitude, rate,
                          duration).  Populated by nodes 28–30.
        transitions:      Per-transition sideband calibration data, keyed by
                          ``"f{k}g{k+1}"`` (e.g. ``"f0g1"``, ``"f1g2"``).
                          Each value is a :class:`SidebandTransition` holding the
                          calibrated RF frequency, π-pulse shape, Rabi rate, and
                          Fock-state-dependent qubit frequency shifts for that transition.
                          Populated by nodes 28–28f.
        extras:           Free-form metadata dict for ad-hoc parameters that do not
                          belong to any other field.  Sideband calibration data
                          should live in ``transitions``.
    """

    qubit_name: str
    cavity_mode_name: str

    @property
    def name(self) -> str:
        if self.parent is not None:
            return self.parent.get_attr_name(self)
        raise AttributeError(
            f"Cannot determine name of CavityTransmonPair: no parent set"
        )

    chi: Optional[float] = None
    displacement_k: Optional[float] = None
    displacement_alpha_max: Optional[float] = None
    ge_iq_threshold_displaced: Optional[float] = None
    """Readout I-quadrature threshold [QUA demod units] for qubit ge discrimination when the
    cavity holds a coherent (displaced) state.  Calibrated by node 26j.  Use this threshold
    in sideband/cavity nodes instead of the vacuum readout.threshold when the cavity is not
    in its ground state."""
    parity_time: Optional[float] = None
    parity_contrast: Optional[float] = None
    sideband_drive: Optional[XYDriveIQ] = None
    q_switch_drive: Optional[XYDriveIQ] = None
    """Pump channel for the Q-switch (readout-assisted) cavity reset.  Wired on its own
    RF output: the tone sits near the cavity-to-resonator conversion frequency, which is
    nowhere near the sideband or the cavity drive, so it cannot share either line.
    ``None`` if no Q-switch line is wired for this pair."""
    q_switch: Optional[QSwitchReset] = None
    """Q-switch reset calibration — frequency, amplitude, rate and duration.  Created by
    ``add_q_switch_pulses`` alongside the pulses, and filled in by nodes 28 / 29 / 30."""
    transitions: Dict[str, SidebandTransition] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    #: Deduplication cache for the cooling-time fallback warnings emitted by
    #: :meth:`resolve_cooling_flat_top_clk`, keyed by (pair name, transition, reason).
    #: Deliberately un-annotated so it stays a plain class attribute rather than
    #: becoming a serialised QuAM field.
    _COOLING_WARNED = set()

    # ------------------------------------------------------------------
    # Frequency helpers
    # ------------------------------------------------------------------

    def get_transition_rf(self, k: int) -> float:
        """Return the calibrated RF frequency [Hz] for the f{k}g{k+1} sideband transition.

        Priority: transitions[f{k}g{k+1}].RF_frequency → extras[f{k}g{k+1}_RF_frequency]
        → sideband_drive.RF_frequency.
        """
        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is not None and tr.RF_frequency is not None:
            return float(tr.RF_frequency)
        extras_key = f"f{k}g{k+1}_RF_frequency"
        if extras_key in (self.extras or {}):
            return float(self.extras[extras_key])
        return float(self.sideband_drive.RF_frequency)

    def ge_if_at_fock(self, qubit, k: int) -> int:
        """Return the qubit ge IF [Hz] when the cavity is in Fock |k⟩.

        Adds k × chi (linear dispersive shift) to the vacuum ge IF, then applies
        the nonlinear correction delta_f_focka from transitions["f{k-1}g{k}"] when
        calibrated (zero for k=0 by convention).
        """
        chi = self.chi if self.chi is not None else 0.0
        base = int(qubit.xy.intermediate_frequency) + int(k * chi)
        if k > 0:
            tr = self.transitions.get(f"f{k-1}g{k}")
            if tr is not None and tr.delta_f_focka is not None:
                return base + int(tr.delta_f_focka)
        return base

    def ef_if_at_fock(self, qubit, k: int) -> int:
        """Return the qubit ef IF [Hz] when the cavity is in Fock |k⟩.

        Adds the bare anharmonicity and photon-number-dependent Kerr correction
        ef_delta_f_focka (from transitions["f{k-1}g{k}"]) to ge_if_at_fock.
        """
        ge_if_k = self.ge_if_at_fock(qubit, k)
        if k > 0:
            tr = self.transitions.get(f"f{k-1}g{k}")
            if tr is not None and tr.ef_delta_f_focka is not None:
                return ge_if_k + int(qubit.anharmonicity) + int(tr.ef_delta_f_focka)
        chi = self.chi if self.chi is not None else 0.0
        return ge_if_k + int(qubit.anharmonicity) + int(k * chi)

    def shift_sideband_frequencies(
        self,
        delta_ge_hz: float = 0.0,
        delta_anharmonicity_hz: float = 0.0,
        log_callable: Optional[Any] = None,
    ) -> float:
        """Propagate a transmon frequency change onto this pair's sideband lines.

        The sideband is the two-photon transition |f,k> <-> |g,k+1>, so

            f_sideband = f_ge + f_ef - f_cavity

        and because this codebase derives the ef frequency from the ge one
        (``ef_if_at_fock = ge_if_at_fock + anharmonicity + ef_delta_f_focka``),
        the ge frequency enters **twice**:

            f_sideband = 2 * f_ge + anharmonicity - f_cavity

        Hence a ge shift moves every sideband line by *twice* as much, while an
        anharmonicity shift moves it one for one::

            delta_f_sideband = 2 * delta_ge + delta_anharmonicity

        Only the absolute ``RF_frequency`` fields move.  ``snap_detuning_hz`` is
        stored relative to ``RF_frequency``, and ``delta_f_focka`` /
        ``ef_delta_f_focka`` are deviations in which a uniform ge shift cancels,
        so all three are left alone — as is ``resonator_f_fock_hz``, which
        belongs to the readout resonator rather than the sideband.

        **This is an estimate, not a measurement.**  It assumes the cavity
        frequency and the dispersive corrections are unchanged, which holds to
        first order for a drift but not for a retune of the cavity itself.  It
        keeps the sideband usable after a ge/ef recalibration; it does not
        replace re-running node 06c, and the node log says so.

        Args:
            delta_ge_hz:            Change in the transmon ge frequency [Hz],
                                    i.e. ``new - old``.
            delta_anharmonicity_hz: Change in the anharmonicity [Hz].
            log_callable:           Where to report (e.g. ``node.log``).

        Returns:
            The shift [Hz] applied to each sideband line.  Zero when there was
            nothing to do.
        """
        log = log_callable if log_callable is not None else _logger.info
        shift = 2.0 * float(delta_ge_hz) + float(delta_anharmonicity_hz)
        if shift == 0.0:
            return 0.0

        moved = []
        for tr_key in sorted(self.transitions):
            tr = self.transitions[tr_key]
            # A reference (a string) is already live and must not be overwritten.
            if isinstance(tr.RF_frequency, (int, float)):
                tr.RF_frequency = float(tr.RF_frequency) + shift
                moved.append(tr_key)

        drive_moved = False
        sb = self.sideband_drive
        if sb is not None and isinstance(sb.RF_frequency, (int, float)):
            sb.RF_frequency = float(sb.RF_frequency) + shift
            drive_moved = True

        if moved or drive_moved:
            log(
                f"sideband lines shifted by {shift:+,.1f} Hz "
                f"(2 x {delta_ge_hz:+,.1f} ge {delta_anharmonicity_hz:+,.1f} anharm): "
                f"{', '.join(moved) if moved else 'no transitions'}"
                f"{' + sideband_drive' if drive_moved else ''}. "
                f"This is an ESTIMATE from the frequency model -- re-run node 06c "
                f"to measure each rung if the shift matters at your linewidth."
            )
        return shift

    def resolve_sb_op(self, k: int) -> str:
        """Return the sideband operation name for transition f{k}g{k+1}.

        Returns the per-level operation "f{k}g{k+1}_pi" if it exists on
        sideband_drive, otherwise falls back to "sideband_flat_top".
        """
        per_level = f"f{k}g{k+1}_pi"
        return per_level if per_level in self.sideband_drive.operations else "sideband_flat_top"

    def play_sideband_flattop(
        self,
        flat_top_duration_clk=None,
        flat_top_duration_ns: Optional[int] = None,
        amplitude_scale=None,
        strict_timing: bool = True,
        flat_top_repeats: int = 1,
    ) -> None:
        """Play the shaped sideband flat-top pulse inside ``strict_timing_()``.

        Plays ``sideband_ramp_up → sideband_square → sideband_ramp_down`` as a
        single coherent envelope.  The caller is responsible for setting the
        sideband drive IF to the correct frequency before this call.

        Args:
            flat_top_duration_clk: Flat-top duration in QUA clock cycles (4 ns
                each).  Accepts a Python ``int`` or a QUA variable.  When both
                this and ``flat_top_duration_ns`` are ``None``, the square pulse
                is played at its own default length.
            flat_top_duration_ns: Convenience alternative to
                ``flat_top_duration_clk``; duration in nanoseconds (must be a
                multiple of 4).  Converted to clock cycles automatically.
                Ignored when ``flat_top_duration_clk`` is also supplied.
            amplitude_scale: Multiplicative amplitude scaling applied uniformly
                to all three pulses.  Accepts a Python ``float`` or a QUA
                ``fixed`` variable.  When ``None`` the calibrated amplitudes are
                used unchanged.
            strict_timing: Wrap the three pulses in ``strict_timing_()`` so they
                play as one contiguous envelope.  Pass ``False`` when the caller
                already holds a ``strict_timing_()`` block open across a longer
                stretch: QUA rejects a nested one outright with
                "StrictTiming inside StrictTiming is not allowed", and the outer
                block already guarantees the contiguity this one is for.
            flat_top_repeats: Emit the flat-top as this many back-to-back
                ``sideband_square`` segments, giving a total flat top of
                ``flat_top_repeats x flat_top_duration_clk``.  The ramps are still
                played once each, so the envelope is one continuous drive -- this is
                NOT the same as calling this method N times, which would cut the
                drive back to zero and ramp up again between every segment.

                Use it when a sweep needs a longer hold than one ``play`` duration
                can express: the swept value stays the per-segment duration, so the
                constants in the program stay small.  A QUA variable duration works
                here too, since the repeat is a Python-level unroll.

                Note that ``repeats > 1`` forces ``strict_timing`` off -- see the
                comment in the body.  Only use it for dissipative holds, never to
                build up a coherent gate, where the chaining overhead would matter.
        """
        sideband_drive = self.sideband_drive

        if flat_top_duration_clk is None and flat_top_duration_ns is not None:
            flat_top_duration_clk = flat_top_duration_ns // 4

        repeats = max(int(flat_top_repeats), 1)
        if repeats > 1 and flat_top_duration_clk is None:
            raise ValueError(
                "flat_top_repeats > 1 needs an explicit flat-top duration: without one "
                "the square plays at its own configured length and the repeat count "
                "would silently change the pulse area."
            )

        # Repeated segments cannot live inside strict_timing_(): with a swept (QUA
        # variable) duration the compiler cannot prove the segment-to-segment chaining
        # points are gapless and rejects the program outright with
        #   "StrictTiming warning: possible gap in element '...' of at least 0 cycle(s)".
        # Dropping it for the repeated case lets the OPX chain the squares with its own
        # (sub-cycle) overhead, which is irrelevant across a hold of this length -- the
        # whole point of repeating is that the hold is hundreds of us or more.  A single
        # segment keeps strict timing, so every existing caller is unaffected.
        # The same applies to a non-None ``amplitude_scale``: QUAM then emits
        # ``play(pulse * amp(s), duration=t)``, and with a swept (QUA variable) duration the
        # compiler cannot fold that multiplication into the strict block either, rejecting
        # the program with the identical "possible gap ... of at least 0 cycle(s)" message.
        # Measured on this system: a swept duration with ``amplitude_scale=None`` compiles,
        # the same sweep with a float does not.  Note this also means node 12's
        # ``measure_passive_reference`` arm, which passes 0.0, could not have compiled
        # before this guard existed.
        use_strict = strict_timing and repeats == 1 and amplitude_scale is None

        with strict_timing_() if use_strict else nullcontext():
            sideband_drive.play("sideband_ramp_up", amplitude_scale=amplitude_scale)
            if flat_top_duration_clk is not None:
                for _ in range(repeats):
                    sideband_drive.play(
                        "sideband_square", amplitude_scale=amplitude_scale, duration=flat_top_duration_clk
                    )
            else:
                sideband_drive.play("sideband_square", amplitude_scale=amplitude_scale)
            sideband_drive.play("sideband_ramp_down", amplitude_scale=amplitude_scale)

    def resolve_flat_top_clk(self, k: int, override_ns: Optional[int] = None) -> int:
        """Return the flat-top duration in clock cycles for the f{k}g{k+1} pi-pulse.

        Args:
            k:           Transition index (0 = f0g1).
            override_ns: Explicit flat-top duration [ns]; when given it wins over
                         the calibrated value.  Must be a multiple of 4 ns.

        Raises:
            ValueError: When no override is given and the transition has no
                calibrated ``pi_flat_top_length_ns``.
        """
        if override_ns is not None:
            return int(override_ns) // 4
        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is None or not tr.pi_flat_top_length_ns:
            raise ValueError(
                f"No calibrated pi_flat_top_length_ns for transition f{k}g{k+1}. "
                "Run the fNgN1 time-Rabi node (06b) first, or pass an explicit duration."
            )
        return int(tr.pi_flat_top_length_ns) // 4

    # ------------------------------------------------------------------
    # Q-switch reset: the third drive on this pair
    # ------------------------------------------------------------------
    #
    # The sideband drive moves a photon into the transmon and waits for it to decay;
    # the Q-switch drive converts the photon into the readout resonator and lets it
    # leave through the output line.  The two share the flat-top pulse vocabulary
    # (sin^2 ramp up, square, sin^2 ramp down) and nothing else: the Q-switch has one
    # line for the whole mode, its rate is set by the pump power rather than by a per-
    # rung pi, and it never excites the transmon.

    @property
    def has_q_switch(self) -> bool:
        """True when a Q-switch pump channel is wired and carries its flat-top pulses."""
        drive = self.q_switch_drive
        return drive is not None and "q_switch_square" in drive.operations

    def _require_q_switch(self):
        """Return the Q-switch drive, or raise with the fix for whichever piece is missing."""
        drive = self.q_switch_drive
        if drive is None:
            raise AttributeError(
                f"No q_switch_drive on pair {getattr(self, 'name', '?')}. Add a "
                f"'q_switch' line to the wiring (CavityConnectivity.add_cavity_q_switch_lines) "
                f"and re-run build_quam."
            )
        if "q_switch_square" not in drive.operations:
            raise KeyError(
                f"{drive.name} has no 'q_switch_square' operation. Run "
                f"quam_builder.builder.superconducting.pulses.add_q_switch_pulses(pair) "
                f"to create the Q-switch flat-top set."
            )
        return drive

    def q_switch_target_if(self, detuning_hz: float = 0.0) -> int:
        """Return the Q-switch pump IF [Hz], optionally detuned from the calibrated line.

        Resolution order for the line itself: ``q_switch.RF_frequency`` (written by node
        28), then the channel's own ``RF_frequency``.  The IF is then referenced to the
        channel so that an uncalibrated pair still produces a valid program at the
        channel's nominal frequency.

        Args:
            detuning_hz: Offset [Hz] added to the calibrated line, for a frequency sweep.
        """
        drive = self._require_q_switch()
        base_if = int(drive.intermediate_frequency)
        if self.q_switch is not None and self.q_switch.RF_frequency is not None:
            base_if += int(float(self.q_switch.RF_frequency) - float(drive.RF_frequency))
        return base_if + int(detuning_hz)

    def q_switch_amplitude_scale(self, override=None):
        """Return the Q-switch ``amplitude_scale`` to play at.

        ``override`` wins (including a QUA variable, passed through untouched), then the
        calibrated ``q_switch.amplitude_scale`` from node 29, then ``None`` — which
        leaves the pulse at its stored amplitude.
        """
        if override is not None:
            return override
        if self.q_switch is not None and self.q_switch.amplitude_scale is not None:
            return float(self.q_switch.amplitude_scale)
        return None

    def resolve_q_switch_duration_clk(self, override_ns: Optional[int] = None) -> int:
        """Return the Q-switch flat-top duration in clock cycles.

        Args:
            override_ns: Explicit flat-top duration [ns]; wins over the calibrated
                value.  Must be a multiple of 4 ns.

        Raises:
            ValueError: When no override is given and ``q_switch.reset_time`` has not
                been calibrated by node 30.
        """
        if override_ns is not None:
            return int(override_ns) // 4
        if self.q_switch is None or not self.q_switch.reset_time:
            raise ValueError(
                f"No calibrated q_switch.reset_time on pair {getattr(self, 'name', '?')}. "
                "Run node 30 (Q-switch reset test) first, or pass an explicit duration."
            )
        return int(self.q_switch.reset_time) // 4

    def play_q_switch_flattop(
        self,
        flat_top_duration_clk=None,
        flat_top_duration_ns: Optional[int] = None,
        amplitude_scale=None,
        strict_timing: bool = True,
    ) -> None:
        """Play the shaped Q-switch pump pulse inside ``strict_timing_()``.

        Plays ``q_switch_ramp_up → q_switch_square → q_switch_ramp_down`` as one
        envelope.  The sin² ramps matter more here than on the sideband: the pump is
        strong and a hard edge sprays power over the readout band, which shows up as a
        readout-frequency-dependent offset rather than as reset.  The caller is
        responsible for setting the pump IF (see :meth:`q_switch_target_if`) first.

        Args:
            flat_top_duration_clk: Flat-top duration in clock cycles (4 ns each).
                Accepts a Python ``int`` or a QUA variable.  When both this and
                ``flat_top_duration_ns`` are ``None`` the stored
                ``q_switch.reset_time`` is used, falling back to the square pulse's own
                length when that is not calibrated either.
            flat_top_duration_ns: Convenience alternative in nanoseconds (a multiple of
                4).  Ignored when ``flat_top_duration_clk`` is given.
            amplitude_scale: Amplitude scaling applied to all three pulses, a Python
                ``float`` or a QUA ``fixed``.  ``None`` resolves to the calibrated
                ``q_switch.amplitude_scale``, then to the stored amplitudes.
            strict_timing: Wrap the three pulses in ``strict_timing_()``.  Pass ``False``
                when the caller already holds one open — QUA rejects a nested block.
        """
        drive = self._require_q_switch()

        if flat_top_duration_clk is None:
            if flat_top_duration_ns is not None:
                flat_top_duration_clk = int(flat_top_duration_ns) // 4
            elif self.q_switch is not None and self.q_switch.reset_time:
                flat_top_duration_clk = int(self.q_switch.reset_time) // 4

        amp = self.q_switch_amplitude_scale(amplitude_scale)

        with strict_timing_() if strict_timing else nullcontext():
            drive.play("q_switch_ramp_up", amplitude_scale=amp)
            if flat_top_duration_clk is not None:
                drive.play("q_switch_square", amplitude_scale=amp, duration=flat_top_duration_clk)
            else:
                drive.play("q_switch_square", amplitude_scale=amp)
            drive.play("q_switch_ramp_down", amplitude_scale=amp)

    # ------------------------------------------------------------------
    # Gaussian SNAP tone: the second sideband waveform
    # ------------------------------------------------------------------
    #
    # The flat-top pulse above drives the ladder: it is long, its amplitude is
    # fixed, and each rung's pi is reached by varying the flat-top duration.  A
    # SNAP layer wants the opposite trade: a short pulse of ONE length on every
    # rung, so that layers on different rungs compose cleanly, with each rung's pi
    # reached by varying the amplitude.  That is the gaussian tone, stored per
    # transition as snap_amplitude / snap_length_ns / snap_detuning_hz and played
    # from the per-rung operation `f{k}g{k+1}_snap`.

    def snap_length_ns_for(self, k: int, override_ns: Optional[int] = None) -> int:
        """Return the gaussian SNAP tone length [ns] for transition f{k}g{k+1}.

        Resolution order: explicit ``override_ns``, then the transition's own
        ``snap_length_ns``, then :data:`DEFAULT_SNAP_LENGTH_NS`.
        """
        if override_ns is not None:
            return int(override_ns)
        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is not None and tr.snap_length_ns:
            return int(tr.snap_length_ns)
        return int(DEFAULT_SNAP_LENGTH_NS)

    @staticmethod
    def snap_gaussian_unit_area(length_ns: int) -> float:
        """Area of the unit-peak truncated gaussian envelope, in samples (1 per ns).

        Used to convert between the flat-top π's pulse area and the gaussian tone's
        amplitude.  Matches the envelope the pulse is actually built from:
        ``exp(-0.5 ((t - (L-1)/2) / sigma)**2)`` with ``sigma = L / 4``, sampled once
        per ns and *not* baseline-subtracted.
        """
        length_ns = int(length_ns)
        t = np.arange(length_ns)
        sigma = length_ns / SNAP_GAUSSIAN_CHOP
        return float(np.sum(np.exp(-0.5 * ((t - (length_ns - 1) / 2) / sigma) ** 2)))

    def snap_seed_amplitude(self, k: int, length_ns: Optional[int] = None) -> float:
        """Equal-area seed [V] for the gaussian SNAP tone on rung k.

        Before node 24 has measured a π, the tone is seeded from the rung's
        *calibrated flat-top π* by matching pulse area: a pulse that drives the same
        transition through the same angle must enclose the same area, to the extent
        that the transition responds linearly to the drive.

        The flat-top π's area is ``amplitude × (flat_top_ns + ramp_ns)`` — two sin²
        ramps of length ``ramp_ns`` contribute ``ramp_ns`` of area between them,
        since sin² averages to one half.

        This holds to roughly 10-20 %: the shorter gaussian is driven harder, so its
        self-Stark detuning at the ladder line is larger and the equal-area argument
        degrades.  It is a starting point for node 23, not a calibration.

        Raises:
            ValueError: When the rung has no calibrated ``pi_flat_top_length_ns``.
        """
        ops = self.sideband_drive.operations
        flat_top_ns = self.resolve_flat_top_clk(k) * 4
        ramp_ns = int(ops["sideband_ramp_up"].length)
        flat_top_area = float(ops["sideband_square"].amplitude) * (flat_top_ns + ramp_ns)
        length_ns = self.snap_length_ns_for(k, length_ns)
        return flat_top_area / self.snap_gaussian_unit_area(length_ns)

    def snap_amplitude_v(self, k: int, length_ns: Optional[int] = None) -> float:
        """Peak amplitude [V] the gaussian SNAP tone on rung k is built at.

        The measured literal from node 24 when there is one, otherwise the
        equal-area seed.  Ask :meth:`snap_amplitude_source` which it was.
        """
        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is not None and tr.snap_amplitude:
            return float(tr.snap_amplitude)
        return self.snap_seed_amplitude(k, length_ns)

    def snap_amplitude_source(self, k: int) -> str:
        """``"measured"`` when node 24 has calibrated this rung's π, else ``"seed"``.

        Reads ``snap_amplitude_calibrated`` rather than inspecting the value, because
        the builder always leaves a usable seed in ``snap_amplitude`` and a seed is
        not distinguishable from a measurement by value.
        """
        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is not None and tr.snap_amplitude and tr.snap_amplitude_calibrated:
            return "measured"
        return "seed"

    def snap_transition_rf(self, k: int) -> float:
        """RF frequency [Hz] a gaussian SNAP layer on rung k actually plays at.

        This is ``get_transition_rf(k) + snap_detuning_hz``, *not* the ladder line.
        The SNAP tone Stark-shifts its own transition by of order a hundred kHz, so
        a layer played at the ladder line sits most of a linewidth off resonance and
        neither transfers fully nor writes the phase it was asked for.

        Falls back to the ladder line when ``snap_detuning_hz`` is unmeasured.
        """
        tr = self.transitions.get(f"f{k}g{k+1}")
        pull = 0.0 if tr is None or tr.snap_detuning_hz is None else float(tr.snap_detuning_hz)
        return float(self.get_transition_rf(k)) + pull

    def snap_target_if(self, k: int, detuning_hz: float = 0.0) -> int:
        """Intermediate frequency for a gaussian SNAP layer on rung k.

        ``detuning_hz`` is added on top of the stored SNAP line, which is what the
        spectroscopy (node 23) and line-echo (node 25) nodes sweep.
        """
        rf = self.snap_transition_rf(k) + float(detuning_hz)
        if_offset = int(rf - self.sideband_drive.RF_frequency)
        return int(self.sideband_drive.intermediate_frequency) + if_offset

    def play_sideband_snap_gaussian(self, k: int, amplitude_scale=None) -> None:
        """Play one gaussian SNAP tone on transition f{k}g{k+1}.

        The caller sets the frequency first (see :meth:`snap_target_if`).  Unlike
        :meth:`play_sideband_flattop` this is a single pulse, so it needs no
        ``strict_timing_`` block of its own.

        Args:
            amplitude_scale: Multiplicative scaling, a Python ``float`` or a QUA
                ``fixed``.  ``None`` plays the calibrated amplitude; ``0.0`` gives a
                timing-matched branch that drives nothing.

        Raises:
            KeyError: When the rung's SNAP operation has not been created.  Run
                ``add_sideband_pulses`` (quam_builder.builder.superconducting.pulses)
                or the state-creation notebook cell first.
        """
        op = snap_operation_name(k)
        if op not in self.sideband_drive.operations:
            raise KeyError(
                f"No gaussian SNAP operation {op!r} on the sideband drive. Run "
                "quam_builder.builder.superconducting.pulses.add_sideband_pulses() "
                "to create it, or use waveform='flattop'."
            )
        self.sideband_drive.play(op, amplitude_scale=amplitude_scale)

    def resolve_cooling_flat_top_clk(
        self,
        k: int,
        override_ns: Optional[int] = None,
        fallback_to_f0g1: bool = True,
        log_callable: Optional[Any] = None,
    ) -> Optional[int]:
        """Return the flat-top duration [clock cycles] for *cooling* the f{k}g{k+1} rung.

        Cooling and gating want different durations on the same rung.  A gate wants the
        calibrated π time (``pi_flat_top_length_ns``, resolved by
        :meth:`resolve_flat_top_clk`) — some hundreds of ns.  Draining a photon wants
        ``sideband_cooling_time`` (node 12) — some hundreds of µs — because the reset
        works by *driven dissipation*: the drive is held for many transmon |f⟩ lifetimes
        so that the f→e decay makes the photon removal irreversible.  A π length used
        here is three orders of magnitude too short and does not drain the level.

        Resolution order:

        1. ``override_ns``, when given.
        2. ``transitions["f{k}g{k+1}"].sideband_cooling_time`` — the calibrated value.
        3. ``transitions["f0g1"].sideband_cooling_time``, when ``fallback_to_f0g1`` is
           set and this rung has none.  The cooling time is set by the transmon |f⟩
           lifetime rather than by the rung, so the f0g1 value is a far better surrogate
           than a π length.  Logged once as a warning.
        4. ``transitions["f{k}g{k+1}"].pi_flat_top_length_ns``, logged once as a warning
           that this is a gate duration and will leave the level populated.
        5. ``None`` — the caller plays the pulse at its own configured length.

        Warnings are emitted once per (pair, transition, reason) so that a reset emitted
        inside a Python-unrolled sweep does not flood the log with the same message.

        Args:
            k:                Transition index (0 = f0g1).
            override_ns:      Explicit flat-top duration [ns]; wins over everything.
                              Must be a multiple of 4 ns.
            fallback_to_f0g1: Allow step 3.  Pass False for a strict per-rung answer,
                              which falls straight through to step 4.
            log_callable:     Where to send the warnings (e.g. ``node.log``).  Defaults
                              to this module's logger at WARNING level.

        Returns:
            Flat-top duration in clock cycles (4 ns each), or ``None``.
        """
        if override_ns is not None:
            return int(override_ns) // 4

        warn = log_callable if log_callable is not None else _logger.warning
        tr_key = f"f{k}g{k+1}"
        try:
            pair_name = self.name
        except AttributeError:
            # No parent assigned (e.g. a standalone pair in a unit test).
            pair_name = f"{self.qubit_name}_{self.cavity_mode_name}"

        def _warn_once(reason: str, message: str) -> None:
            token = (pair_name, tr_key, reason)
            if token in CavityTransmonPair._COOLING_WARNED:
                return
            CavityTransmonPair._COOLING_WARNED.add(token)
            warn(message)

        tr = self.transitions.get(tr_key)
        if tr is not None and tr.sideband_cooling_time:
            return int(tr.sideband_cooling_time) // 4

        if fallback_to_f0g1 and k > 0:
            tr_0 = self.transitions.get("f0g1")
            if tr_0 is not None and tr_0.sideband_cooling_time:
                _warn_once(
                    "f0g1_surrogate",
                    f"{pair_name}: {tr_key} has no calibrated sideband_cooling_time; "
                    f"using the f0g1 value ({tr_0.sideband_cooling_time} ns) as a "
                    f"surrogate. Run node 12 (cavity reset test) with "
                    f"max_fock_level >= {k + 1} to calibrate this rung properly.",
                )
                return int(tr_0.sideband_cooling_time) // 4

        if tr is not None and tr.pi_flat_top_length_ns:
            surrogate = (
                "" if k == 0 else " and no f0g1 value to fall back on either"
            )
            _warn_once(
                "pi_length_fallback",
                f"{pair_name}: {tr_key} has no calibrated sideband_cooling_time"
                f"{surrogate}, so the cooling pulse falls back to "
                f"pi_flat_top_length_ns ({tr.pi_flat_top_length_ns} ns). That is a "
                "coherent gate duration, not a cooling time - it is far too short to "
                "drain this level, so the cavity reset will be largely ineffective. "
                "Run node 12 (cavity reset test).",
            )
            return int(tr.pi_flat_top_length_ns) // 4

        _warn_once(
            "uncalibrated",
            f"{pair_name}: {tr_key} has neither sideband_cooling_time nor "
            "pi_flat_top_length_ns; playing the sideband pulse at its own configured "
            "length. Run node 12 (cavity reset test) to calibrate the cooling time.",
        )
        return None

    def resolve_cooling_amplitude_scale(
        self,
        k: int,
        override=None,
        fallback_to_f0g1: bool = True,
    ):
        """Return the amplitude scale for *cooling* the f{k}g{k+1} rung.

        Companion to :meth:`resolve_cooling_flat_top_clk`: that one answers "how long",
        this one answers "how hard", and the two have to travel together because the
        calibrated cooling time is only valid at the amplitude it was measured at.

        Resolution order:

        1. ``override``, when given (an explicit caller argument always wins).
        2. ``transitions["f{k}g{k+1}"].sideband_cooling_amplitude_scale``.
        3. ``transitions["f0g1"].sideband_cooling_amplitude_scale`` when
           ``fallback_to_f0g1`` is set and this rung has none.  Unlike the cooling time
           this surrogate is not warned about: the amplitude is a property of the drive
           line rather than of the rung, so sharing it across rungs is the normal case.
        4. ``None`` -- the calibrated amplitude, unscaled, i.e. exactly the behaviour
           before this field existed.

        Note the f{k}g{k+1} coupling scales as ``g*sqrt(k+1)``, so one shared scale drives
        the upper rungs harder than the lower ones.  If a ladder reset underperforms while
        f0g1 alone is fine, set the upper rungs' scales individually.

        Args:
            k:                Transition index (0 = f0g1).
            override:         Explicit scale; wins over anything stored.
            fallback_to_f0g1: Use the f0g1 scale when this rung has none.

        Returns:
            A float scale, or ``None`` meaning "play at the calibrated amplitude".
        """
        if override is not None:
            return override

        tr = self.transitions.get(f"f{k}g{k+1}")
        if tr is not None and tr.sideband_cooling_amplitude_scale is not None:
            return tr.sideband_cooling_amplitude_scale

        if fallback_to_f0g1 and k > 0:
            tr_0 = self.transitions.get("f0g1")
            if tr_0 is not None and tr_0.sideband_cooling_amplitude_scale is not None:
                return tr_0.sideband_cooling_amplitude_scale

        return None

    def play_sideband_snap_layer_qua(
        self,
        k: int,
        theta: float,
        n_rep: int = 1,
        flat_top_duration_clk=None,
        amplitude_scale=None,
        set_frequency: bool = True,
        dphi_sign: int = 1,
        strict_timing: bool = True,
        waveform: Literal["flattop", "gaussian"] = "flattop",
        snap_length_ns: Optional[int] = None,
        apply_theta_offset: bool = False,
    ) -> None:
        """Play a sideband SNAP layer on the f{k}g{k+1} transition.

        A sideband SNAP layer is two back-to-back pi-pulses on the same rung, the
        second one's drive phase advanced relative to the first.  The closed loop

            |g,k+1⟩ → |f,k⟩ → |g,k+1⟩

        returns the transmon to |g⟩ and writes a geometric phase on the *addressed*
        Fock level |k+1⟩, while leaving |0⟩ untouched (|0⟩ has no sideband partner
        and is therefore the phase reference).

        **Phase convention.**  For a two-level manifold {|g,k+1⟩, |f,k⟩} driven with
        phase phi, a pi-pulse is ``U(phi) = -i[[0, exp(-i phi)], [exp(i phi), 0]]``,
        so two pi-pulses whose phases differ by ``dphi`` give

            U(phi2) U(phi1) = -diag(exp(-i dphi), exp(+i dphi))

        and hence ``|g,k+1⟩ → exp(i (pi - dphi)) |g,k+1⟩``.  Writing the intended
        ``exp(i theta)`` therefore requires ``dphi = pi - theta``, which is applied
        here as a frame rotation between the two pulses.  This matches the
        convention already used by the selective-transmon
        :meth:`~quam_builder.architecture.superconducting.cavity.cavity_operations.SNAPGate.apply`
        (``frame_rotation(phi0 + pi - theta)``), so the two SNAP flavours agree.

        The frame on the sideband drive is reset at entry, and again at exit when
        ``reset_frame_after`` is set, so the layer is self-contained and the phase
        knob cannot leak into later pulses that share this element.  Every rung of
        the sideband ladder lives on the *same* physical element, so this matters.

        Timing is fixed by construction: each repetition plays exactly two shaped
        pi-pulses.  A timing-matched reference branch (used to cancel the
        deterministic ``2 pi f t`` rotation and the cavity self-Kerr phase) is
        obtained by calling this with ``amplitude_scale=0.0``, which keeps the
        pulse and instruction stream identical while applying no drive.

        Args:
            k:                     Transition index (0 = f0g1, 1 = f1g2).  Note this
                                   is the QuAM ``fock_level`` convention; the layer
                                   addresses Fock level ``k + 1``.
            theta:                 Phase [rad] to write on the addressed Fock level.
            n_rep:                 Number of layers played back to back.  The phase
                                   written is ``n_rep * theta`` and any parasitic
                                   phase is amplified by the same factor, which is
                                   how a small Stark phase is made measurable.
            flat_top_duration_clk: Flat-top duration in clock cycles for each
                                   pi-pulse.  When ``None`` the calibrated value for
                                   this transition is resolved via
                                   :meth:`resolve_flat_top_clk`.
            amplitude_scale:       Uniform amplitude scaling for all pulses.  ``None``
                                   uses the calibrated amplitudes; ``0.0`` gives a
                                   timing-matched silent reference.
            set_frequency:         When True (default) retune the sideband drive to
                                   this transition first.  Pass False when the caller
                                   has already set the frequency.
            dphi_sign:             ``+1`` (default) advances the second pulse by
                                   ``pi - theta`` as derived above; ``-1`` advances it
                                   by ``theta - pi`` instead.  Only an experiment can
                                   decide which matches the hardware, so this is left
                                   adjustable rather than hard-coded.
            strict_timing:         Wrap each repetition's two pi-pulses in
                                   ``strict_timing_()`` so they are played back to
                                   back with no scheduling gap.  A gap would add its
                                   own ``2 pi f dt`` phase to the layer.  Set False if
                                   the QOP compiler cannot meet the constraint.
            waveform:              Which sideband pulse the layer is built from.
                                   ``"flattop"`` (default, and what every existing
                                   caller gets) uses the composed ramp + square
                                   envelope that also plays the ladder pi.
                                   ``"gaussian"`` uses the dedicated SNAP tone
                                   ``f{k}g{k+1}_snap`` and, when ``set_frequency`` is
                                   set, tunes to that tone's own Stark-pulled line
                                   (:meth:`snap_transition_rf`) rather than the ladder
                                   line.  ``flat_top_duration_clk`` is ignored.
            snap_length_ns:        Gaussian-tone length override, for provenance and
                                   for :meth:`snap_layer_total_length_ns`.  The played
                                   length comes from the operation itself, so this
                                   only matters when it disagrees with the stored
                                   ``snap_length_ns``.  Ignored for ``"flattop"``.
            apply_theta_offset:    Add the transition's measured ``snap_theta_offset``
                                   to ``theta``, so the layer writes the angle asked
                                   for rather than the angle programmed.  Left False
                                   by default because the node that *measures* the
                                   offset must program a raw theta, and because a
                                   rotary echo (theta = 0) wants the bare pair.
        """
        sideband_drive = self.sideband_drive

        if dphi_sign not in (1, -1):
            raise ValueError(f"dphi_sign must be +1 or -1; got {dphi_sign!r}")
        if waveform not in ("flattop", "gaussian"):
            raise ValueError(f"waveform must be 'flattop' or 'gaussian'; got {waveform!r}")

        if waveform == "flattop" and flat_top_duration_clk is None:
            flat_top_duration_clk = self.resolve_flat_top_clk(k)

        if set_frequency:
            # The gaussian tone sits on its own Stark-pulled line; the flat-top pi
            # sits on the ladder line.  Playing either at the other's frequency is a
            # detuning of order a linewidth.
            sb_rf = self.snap_transition_rf(k) if waveform == "gaussian" else self.get_transition_rf(k)
            if_offset = int(sb_rf - sideband_drive.RF_frequency)
            sideband_drive.update_frequency(int(sideband_drive.intermediate_frequency) + if_offset)

        theta = float(theta)
        if apply_theta_offset:
            tr = self.transitions.get(f"f{k}g{k+1}")
            if tr is not None and tr.snap_theta_offset is not None:
                theta = theta - float(tr.snap_theta_offset)

        # dphi = pi - theta, expressed in turns because frame_rotation_2pi takes turns.
        dphi_turns = (int(dphi_sign) * (np.pi - theta) / (2 * np.pi)) % 1.0

        # QUA forbids a nested strict_timing_ block.  When this layer holds one
        # open across all repetitions, each flat-top must NOT open its own; when
        # it does not, each flat-top keeps its own so the envelope stays
        # contiguous either way.
        inner_strict = not strict_timing

        def _play_one():
            if waveform == "gaussian":
                self.play_sideband_snap_gaussian(k, amplitude_scale=amplitude_scale)
            else:
                self.play_sideband_flattop(
                    flat_top_duration_clk=flat_top_duration_clk,
                    amplitude_scale=amplitude_scale,
                    strict_timing=inner_strict,
                )

        reset_frame(sideband_drive.name)
        # One strict_timing_ block around *all* repetitions, not one per repetition:
        # that keeps the layers contiguous too, so the total played duration is
        # exactly snap_layer_total_length_ns() and a plain wait of that length is a
        # genuine timing match.
        with strict_timing_() if strict_timing else nullcontext():
            for _ in range(int(n_rep)):
                _play_one()
                frame_rotation_2pi(dphi_turns, sideband_drive.name)
                _play_one()
                # Undo this repetition's advance so every repetition starts from the
                # same frame and the n_rep layers are genuinely identical.
                reset_frame(sideband_drive.name)

    # ------------------------------------------------------------------
    # Parasitic SNAP Stark phase helpers
    # ------------------------------------------------------------------

    def snap_layer_total_length_ns(
        self,
        k: int,
        n_rep: int = 1,
        override_ns: Optional[int] = None,
        waveform: Literal["flattop", "gaussian"] = "flattop",
    ) -> int:
        """Return the total played length [ns] of a SNAP layer on f{k}g{k+1}.

        One layer is two pi-pulses, so the total is ``n_rep * 2 * pulse_length``:
        ``flat_top + 2 * ramp`` for the flat-top waveform, or the tone length for the
        gaussian one.  Used by the measuring node to build a reference branch of
        exactly matching duration.

        This is the *played* length and assumes the pulses are contiguous, which is
        what :meth:`play_sideband_snap_layer_qua` guarantees via ``strict_timing``.
        With ``strict_timing=False`` the compiler may insert gaps and the real
        duration can exceed this, so a wait of this length would no longer match.
        """
        if waveform == "gaussian":
            return int(n_rep) * 2 * self.snap_length_ns_for(k, override_ns)
        flat_top_ns = self.resolve_flat_top_clk(k, override_ns) * 4
        ramp_ns = int(self.sideband_drive.operations["sideband_ramp_up"].length)
        return int(n_rep) * 2 * (flat_top_ns + 2 * ramp_ns)

    def current_stark_pulse_record(
        self,
        k: int,
        override_ns: Optional[int] = None,
        n_rep: Optional[int] = None,
        waveform: Literal["flattop", "gaussian"] = "flattop",
    ) -> SidebandStarkPulseRecord:
        """Build a :class:`SidebandStarkPulseRecord` from the *live* pulse settings.

        This is what a stored record is compared against to decide whether a stored
        Stark phase is still valid.  The measuring node also uses it to stamp the
        record it writes.

        Args:
            k:           Transition index (0 = f0g1).
            override_ns: Pulse duration [ns] actually used, when it differed from the
                         calibrated value — the flat-top duration for ``"flattop"``,
                         the tone length for ``"gaussian"``.
            n_rep:       Repetition count to record (provenance only).
            waveform:    Which sideband waveform the layer was built from.  A record
                         stamped with one never validates a layer built from the
                         other, because ``waveform`` is a pulse-identity field.
        """
        ops = self.sideband_drive.operations
        if waveform == "gaussian":
            length_ns = self.snap_length_ns_for(k, override_ns)
            return SidebandStarkPulseRecord(
                waveform="gaussian",
                snap_amplitude=float(self.snap_amplitude_v(k, length_ns)),
                snap_length_ns=int(length_ns),
                n_rep=None if n_rep is None else int(n_rep),
            )
        return SidebandStarkPulseRecord(
            waveform="flattop",
            sideband_amplitude=float(ops["sideband_square"].amplitude),
            pi_flat_top_length_ns=self.resolve_flat_top_clk(k, override_ns) * 4,
            ramp_length_ns=int(ops["sideband_ramp_up"].length),
            n_rep=None if n_rep is None else int(n_rep),
        )

    def snap_layer_phase_vector(
        self,
        k: int,
        theta: float,
        max_fock: int,
        n_rep: int = 1,
        on_stale: str = "warn",
    ) -> list:
        """Return the phases [rad] a SNAP layer on f{k}g{k+1} applies to Fock 0..max_fock.

        This is the read side of the parasitic-phase calibration, intended for a
        sequence compiler: given the layer you are about to play, it tells you the
        phase every Fock level actually picks up, including the levels the layer
        does not address.

        The returned vector follows the convention documented on
        :attr:`SidebandTransition.stark_phases`: entry *m* is ``phi_m`` in
        ``|m⟩ → exp(i phi_m) |m⟩``, with ``phi_0 = 0``.  Specifically:

        * level 0           → ``0.0`` (phase reference, no sideband partner)
        * level ``k + 1``   → ``n_rep * (theta + snap_theta_offset)``  (addressed)
        * any other level m → ``n_rep * stark_phases[str(m)]`` when calibrated,
          else ``0.0``

        Levels with no calibration return ``0.0`` rather than raising, so a partially
        calibrated system still compiles; the staleness check below is what guards
        against silently applying a *wrong* number.

        The cavity self-Kerr phase is **not** included.  It depends on elapsed time
        rather than on a pulse, so it belongs to the sequence, not to this layer.

        Args:
            k:        Transition index (0 = f0g1).  The layer addresses Fock ``k+1``.
            theta:    Programmed phase [rad] for the addressed level.
            max_fock: Highest Fock level to return; the result has ``max_fock + 1``
                      entries.
            n_rep:    Number of layers that will actually be played.  Both the
                      programmed and the parasitic phases scale linearly with it.
            on_stale: What to do when the stored record does not describe the current
                      pulse: ``"warn"`` (default) logs a warning and still returns
                      the stored values, ``"raise"`` raises :class:`ValueError`, and
                      ``"ignore"`` says nothing.

        Raises:
            ValueError: When ``on_stale="raise"`` and the stored record does not match
                the live pulse settings, or when ``on_stale`` is not one of the three
                accepted values.
        """
        if on_stale not in ("warn", "raise", "ignore"):
            raise ValueError(f"on_stale must be 'warn', 'raise' or 'ignore'; got {on_stale!r}")

        tr_key = f"f{k}g{k+1}"
        tr = self.transitions.get(tr_key)
        phases = [0.0] * (max_fock + 1)

        addressed = k + 1
        offset = 0.0 if (tr is None or tr.snap_theta_offset is None) else float(tr.snap_theta_offset)
        if addressed <= max_fock:
            phases[addressed] = int(n_rep) * (float(theta) + offset)

        if tr is None:
            return phases

        stored = tr.stark_phases or {}
        if stored and on_stale != "ignore":
            live = self.current_stark_pulse_record(k)
            record = tr.stark_pulse_record
            if record is None or not record.matches(live):
                stored_desc = "no record stored" if record is None else record.describe()
                try:
                    pair_name = self.name
                except AttributeError:
                    # No parent assigned (e.g. a standalone pair in a unit test).
                    pair_name = f"{self.qubit_name}_{self.cavity_mode_name}"
                msg = (
                    f"{pair_name}: stored Stark phases for {tr_key} were measured with "
                    f"[{stored_desc}] but the current pulse is [{live.describe()}]. "
                    "The phases scale roughly as 1/(pulse length) and are no longer valid "
                    "- re-run node 22 (sideband SNAP Stark phase)."
                )
                if on_stale == "raise":
                    raise ValueError(msg)
                _logger.warning(msg)

        for level_str, phi in stored.items():
            m = int(level_str)
            if m == 0 or m == addressed or m > max_fock:
                # Level 0 is the reference; the addressed level is set from theta above.
                continue
            phases[m] = int(n_rep) * float(phi)

        return phases

    # ------------------------------------------------------------------
    # QUA generation
    # ------------------------------------------------------------------

    def fock_prep_qua(
        self,
        fock_level: int,
        qubit,
    ) -> None:
        """Generate QUA statements to prepare Fock |fock_level⟩ in the cavity.

        Iterates j = 0 … fock_level-1; each step:
          - drives qubit ge → ef at Fock-j-corrected frequencies
          - plays the f{j}g{j+1} sideband π-pulse → cavity |j⟩ → |j+1⟩, qubit → |g⟩.
        """
        sideband_drive = self.sideband_drive
        for j in range(fock_level):
            sb_rf_j = self.get_transition_rf(j)
            if_offset_j = int(sb_rf_j - sideband_drive.RF_frequency)
            target_if_j = int(sideband_drive.intermediate_frequency) + if_offset_j

            tr_j = self.transitions.get(f"f{j}g{j+1}")
            flat_top_clk_j = (tr_j.pi_flat_top_length_ns // 4) if (tr_j and tr_j.pi_flat_top_length_ns) else None

            ge_if_j = self.ge_if_at_fock(qubit, j)
            ef_if_j = self.ef_if_at_fock(qubit, j)

            qubit.xy.update_frequency(ge_if_j)
            qubit.xy.play("x180")
            qubit.xy.update_frequency(ef_if_j)
            qubit.xy.play("EF_x180")

            align()
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align()

    def fock_prep_qua_sfp(
        self,
        fock_level: int,
        qubit,
        ff_repeat: int = 1,
        sfp_max_retries: int = 20,
        accepted=None,
        save_ff_per_rung: Optional[List] = None,
        verify_each_pulse: bool = True,
    ) -> None:
        """Generate QUA statements to prepare Fock |fock_level⟩ with measurement feedforward.

        After each sideband step j, calls qubit.readout_state_gef() and corrects:
          state 0 (|g⟩): success → increment ff_counter
          state 1 (|e⟩): apply EF_x180 → |f⟩, retry sideband
          state 2 (|f⟩): retry sideband directly
        Continues until ff_repeat consecutive ground-state outcomes OR sfp_max_retries
        total attempts, whichever comes first.  The hard cutoff prevents the loop
        from blocking indefinitely when readout or sideband calibration is imperfect.

        A rung that leaves the loop because it hit ``sfp_max_retries`` rather than
        because it reached ``ff_repeat`` has *not* converged — the photon was never
        confirmed to have landed.  Pass ``accepted`` to turn that into a per-shot
        herald: the flag is ANDed with every rung's outcome, so it ends up True only
        when the whole ladder converged.  Setting ``ff_repeat=1, sfp_max_retries=1``
        turns the retry loop into a pure single-shot herald per rung (no correction),
        which is the legacy "hard cutoff" feedforward behaviour.

        Args:
            fock_level:       Target Fock level to prepare.
            qubit:            QuAM transmon object.
            ff_repeat:        Consecutive |g⟩ measurements required per step (default 1).
            sfp_max_retries:  Maximum total feedforward attempts per sideband step
                              before giving up and moving on (default 20).
            accepted:         Optional QUA bool.  The caller must ``assign`` it True
                              before the call; it is ANDed with each rung's convergence
                              flag, ending up False if any rung exhausted its retries.
                              Pass ``None`` (default) to allocate nothing and keep the
                              emitted QUA byte-identical to the unheralded version.
            save_ff_per_rung: Optional list of ``fock_level`` QUA streams.  Entry j
                              receives that rung's convergence flag, giving a per-rung
                              accept rate (which rung of the ladder is bleeding).
            verify_each_pulse: Measure after ``x180`` and after ``EF_x180`` and repeat
                              whichever one did not take, instead of assuming both
                              worked.  Default True.

                              This is what makes the post-swap herald mean anything.
                              The herald reads |g> as "the photon landed", but |g> is
                              equally where an f->e->g decay leaves the transmon when the
                              swap did NOT fire -- and because every retry costs a
                              readout, the loop gives the transmon more time to relax
                              into exactly that false success.  Measured on q1/alice, the
                              unverified filter rejected ~0.1% of shots while a
                              number-resolved probe showed ~19% carried no photon.

                              Confirming |f> immediately before the swap closes it: a
                              subsequent |g> then requires two decays inside one ~4 us
                              swap against T1_f ~ 85 us.  Costs up to two extra GEF
                              readouts per rung.  Pass False to restore the previous
                              emission exactly.

        Requires qubit.resonator.gef_centers and GEF_frequency_shift to be calibrated.
        """
        if save_ff_per_rung is not None and len(save_ff_per_rung) < fock_level:
            raise ValueError(
                f"save_ff_per_rung needs one stream per rung: got {len(save_ff_per_rung)} "
                f"for fock_level={fock_level}."
            )
        sideband_drive = self.sideband_drive
        if not getattr(qubit.resonator, "gef_centers", None):
            _logger.warning(
                "qubit.resonator.gef_centers not found. "
                "Run the GEF IQ blobs calibration node (15) first."
            )

        for j in range(fock_level):
            sb_rf_j = self.get_transition_rf(j)
            if_offset_j = int(sb_rf_j - sideband_drive.RF_frequency)
            target_if_j = int(sideband_drive.intermediate_frequency) + if_offset_j

            tr_j = self.transitions.get(f"f{j}g{j+1}")
            flat_top_clk_j = (tr_j.pi_flat_top_length_ns // 4) if (tr_j and tr_j.pi_flat_top_length_ns) else None

            ge_if_j = self.ge_if_at_fock(qubit, j)
            ef_if_j = self.ef_if_at_fock(qubit, j)

            state_ff = declare(int)
            ff_counter = declare(int)
            ff_total = declare(int)
            if verify_each_pulse:
                pulse_tries = declare(int)
            if accepted is not None or save_ff_per_rung is not None:
                rung_ok = declare(bool)

            if verify_each_pulse:
                # Climb to |f> one pulse at a time, confirming each step before the next.
                #
                # Why this matters far more than it looks: the post-swap herald below
                # treats |g> as "the photon landed".  But |g> is also where the transmon
                # ends up if the swap did NOT happen and it simply decayed f->e->g.  The
                # herald cannot tell those apart, so on its own it does not merely miss
                # failures -- the retry loop manufactures them, since every retry costs a
                # readout and gives the transmon more time to relax into a false success.
                # Measured on q1/alice: the filter rejected ~0.1% of shots while a
                # number-resolved probe showed ~19% had no photon at all.
                #
                # Confirming |f> IMMEDIATELY before the swap is what repairs it.  Then
                # reading |g> straight after can only mean the swap fired, or that two
                # decays (f->e->g) both happened inside one swap duration -- at
                # T1_f ~ 85 us against a ~4 us swap that is a per-mille effect, not a
                # per-cent one.  A single f->e decay still reads |e> and is caught.
                assign(pulse_tries, 0)
                qubit.readout_state_gef(state_ff)
                align()
                # |g> -> |e>: repeat the ge pulse until the readout confirms it took.
                # GEF states are 0/1/2, so "still in |g>" is == 0 (QUA has no !=).
                with while_((state_ff == 0) & (pulse_tries < sfp_max_retries)):
                    assign(pulse_tries, pulse_tries + 1)
                    qubit.xy.update_frequency(ge_if_j)
                    qubit.xy.play("x180")
                    align()
                    qubit.readout_state_gef(state_ff)
                    align()
                # |e> -> |f>: same, and a shot already in |f> skips straight through.
                assign(pulse_tries, 0)
                with while_((state_ff < 2) & (pulse_tries < sfp_max_retries)):
                    assign(pulse_tries, pulse_tries + 1)
                    with if_(state_ff == 0):
                        # Fell back to |g> between checks; climb the ge rung again.
                        qubit.xy.update_frequency(ge_if_j)
                        qubit.xy.play("x180")
                    qubit.xy.update_frequency(ef_if_j)
                    qubit.xy.play("EF_x180")
                    align()
                    qubit.readout_state_gef(state_ff)
                    align()
            else:
                qubit.xy.update_frequency(ge_if_j)
                qubit.xy.play("x180")
                qubit.xy.update_frequency(ef_if_j)
                qubit.xy.play("EF_x180")

            align()
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align()

            assign(ff_counter, 0)
            assign(ff_total, 0)
            with while_((ff_counter < ff_repeat) & (ff_total < sfp_max_retries)):
                qubit.readout_state_gef(state_ff)
                align()
                assign(ff_total, ff_total + 1)

                with if_(state_ff == 0):
                    assign(ff_counter, ff_counter + 1)
                with else_():
                    assign(ff_counter, 0)
                    with if_(state_ff == 1):
                        qubit.xy.update_frequency(ef_if_j)
                        qubit.xy.play("EF_x180")
                    align()
                    if verify_each_pulse:
                        # Re-confirm |f> on every retry too.  Without this the false-
                        # success path reopens the moment the first attempt fails: the
                        # EF pulse above is assumed to have worked, and if it did not,
                        # the next herald reading |g> is once again ambiguous.
                        qubit.readout_state_gef(state_ff)
                        align()
                        assign(pulse_tries, 0)
                        with while_((state_ff < 2) & (pulse_tries < sfp_max_retries)):
                            assign(pulse_tries, pulse_tries + 1)
                            with if_(state_ff == 0):
                                qubit.xy.update_frequency(ge_if_j)
                                qubit.xy.play("x180")
                            qubit.xy.update_frequency(ef_if_j)
                            qubit.xy.play("EF_x180")
                            align()
                            qubit.readout_state_gef(state_ff)
                            align()
                    sideband_drive.update_frequency(target_if_j)
                    self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)
                    align()

            if accepted is not None or save_ff_per_rung is not None:
                # Converged (ff_repeat consecutive |g⟩) vs. gave up (hit sfp_max_retries).
                assign(rung_ok, ff_counter >= ff_repeat)
                if accepted is not None:
                    assign(accepted, accepted & rung_ok)
                if save_ff_per_rung is not None:
                    save(rung_ok, save_ff_per_rung[j])

            align()

    def fock_prep_qua_pc(
        self,
        fock_level: int,
        qubit,
        n_corrections=None,
    ) -> None:
        """Generate QUA statements to prepare Fock |fock_level⟩ with per-step parity correction.

        Same f{j}g{j+1} sideband ladder as :meth:`fock_prep_qua`, but after every
        step j a parity Ramsey (:meth:`parity_filter_qua`) checks the cavity parity
        expected at Fock |j+1⟩. On mismatch, the measured Ramsey outcome is used to
        force the qubit back to |f⟩ with the minimal pulse set — ``EF_x180`` only if
        measured |e⟩, or ``x180`` + ``EF_x180`` if measured |g⟩ — and step j's
        sideband π-pulse is replayed once. This corrects wrong-parity shots in real
        time instead of discarding them, and is cheaper than retrying the whole
        chain (c.f. the node-level whole-chain "sfp_pf" parity filter).

        Unlike :meth:`fock_prep_qua_sfp` (which uses a 3-outcome GEF transmon-state
        readout after each step), this checks the cavity parity itself via
        :meth:`parity_filter_qua`, and performs at most one correction attempt per
        step (no retry loop) to keep the per-shot QUA program bounded.

        Args:
            fock_level:    Target Fock level to prepare.
            qubit:         QuAM transmon object.
            n_corrections: Optional QUA int variable, incremented once per step
                           whose parity check failed. Pass ``None`` to skip
                           counting (no extra QUA variable allocated).
        """
        sideband_drive = self.sideband_drive
        I_pf = declare(fixed)
        pf_accepted = declare(bool)
        ge_threshold = float(qubit.resonator.operations["readout"].threshold)

        for j in range(fock_level):
            sb_rf_j = self.get_transition_rf(j)
            if_offset_j = int(sb_rf_j - sideband_drive.RF_frequency)
            target_if_j = int(sideband_drive.intermediate_frequency) + if_offset_j

            tr_j = self.transitions.get(f"f{j}g{j+1}")
            flat_top_clk_j = (tr_j.pi_flat_top_length_ns // 4) if (tr_j and tr_j.pi_flat_top_length_ns) else None

            ge_if_j = self.ge_if_at_fock(qubit, j)
            ef_if_j = self.ef_if_at_fock(qubit, j)

            qubit.xy.update_frequency(ge_if_j)
            qubit.xy.play("x180")
            qubit.xy.update_frequency(ef_if_j)
            qubit.xy.play("EF_x180")

            align()
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align()

            expected_parity_j = "odd" if (j + 1) % 2 else "even"
            qubit.xy.update_frequency(self.ge_if_at_fock(qubit, j + 1))
            self.parity_filter_qua(qubit, expected_parity_j, I_pf, pf_accepted)

            with if_(~pf_accepted):
                if n_corrections is not None:
                    assign(n_corrections, n_corrections + 1)
                with if_(I_pf > ge_threshold):
                    # Measured |e⟩: one EF pulse reaches |f⟩.
                    qubit.xy.update_frequency(ef_if_j)
                    qubit.xy.play("EF_x180")
                with else_():
                    # Measured |g⟩: ge then ef pulse reaches |f⟩.
                    qubit.xy.update_frequency(ge_if_j)
                    qubit.xy.play("x180")
                    qubit.xy.update_frequency(ef_if_j)
                    qubit.xy.play("EF_x180")

                align()
                sideband_drive.update_frequency(target_if_j)
                self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)
                align()

    def parity_filter_qua(
        self,
        qubit,
        expected_parity: str,
        I_pf,
        pf_accepted,
        parity_clk: int = None,
    ) -> None:
        """Run a parity Ramsey and set pf_accepted based on expected_parity.

        Performs x90 → wait(parity_clk) → x90 → resonator measure.
        The parity wait time is resolved from pair.parity_time when parity_clk
        is not supplied, falling back to 1 / (4 · |chi|) when parity_time is
        also unset.

        Convention (derived from the Wigner reconstruction formula
        parity = P_e(+1) − P_e(−1) and W(0,0) > 0 for vacuum):
          even-photon state → qubit EXCITED after Ramsey (I_pf > ge threshold)
          odd-photon  state → qubit GROUND  after Ramsey (I_pf ≤ ge threshold)

        Sets pf_accepted = True when the measured parity matches expected_parity:
          'even' → I_pf >  ge threshold
          'odd'  → I_pf ≤ ge threshold

        After this call the qubit is in a projected state (not necessarily |g⟩).
        Caller must reset the qubit (e.g. conditional x180 on I_pf) before the
        next gate.

        Args:
            qubit:            QuAM transmon object (provides .xy and .resonator).
            expected_parity:  'even' or 'odd' — resolved at Python compile time.
            I_pf:             QUA fixed variable to receive the I-quadrature result.
            pf_accepted:      QUA bool variable set True on parity match.
            parity_clk:       Wait time in QUA clock cycles (4 ns each).  When None
                              (default), resolved from pair.parity_time or pair.chi.
        """
        if parity_clk is None:
            if self.parity_time is not None:
                parity_clk = int(round(self.parity_time * 1e9 / 4))
            elif self.chi is not None and self.chi != 0:
                # t_w = pi / |chi_angular| = 1 / (2 |chi_Hz|).  ``chi`` is stored in Hz
                # (the per-photon ge shift), so the correct wait is 1/(2|chi|): at
                # chi = 479 kHz that is 1.044 us, matching the calibrated parity_time of
                # 1.088 us.  This previously read 1/(4|chi|), i.e. HALF a parity time,
                # which leaves the two components only pi/2 apart and collapses the
                # contrast.  Latent until now because parity_time is normally set.
                parity_clk = int(round(1.0 / (2.0 * abs(self.chi)) * 1e9 / 4))
            else:
                raise ValueError(
                    "parity_filter_qua: cannot resolve parity_clk — "
                    "set pair.parity_time or pair.chi in QuAM."
                )

        ge_threshold = float(qubit.resonator.operations["readout"].threshold)
        Q_pf = declare(fixed)

        with strict_timing_():
            qubit.xy.play("x90")
            qubit.xy.wait(parity_clk)
            qubit.xy.play("x90")

        align()
        qubit.resonator.measure("readout", qua_vars=(I_pf, Q_pf))
        qubit.resonator.wait(qubit.resonator.depletion_time // 4)
        align()

        if expected_parity == "odd":
            # Odd-photon state → qubit ground after Ramsey
            with if_(I_pf <= ge_threshold):
                assign(pf_accepted, True)
            with else_():
                assign(pf_accepted, False)
        else:  # even
            # Even-photon state → qubit excited after Ramsey
            with if_(I_pf > ge_threshold):
                assign(pf_accepted, True)
            with else_():
                assign(pf_accepted, False)

    def vacuum_filter_qua(
        self,
        qubit,
        accepted,
        selective_pulse_name: str = "selective_x180",
        check_transmon: bool = True,
        restore_to_ground: bool = True,
    ) -> None:
        """Herald |g,0⟩: transmon in |g⟩ *and* cavity in vacuum, before a sequence starts.

        A reset is open-loop — it is not evidence that it worked.  This turns the
        number-selective probe that node 12c uses as an independent reference
        measurement into a per-shot boolean, so a sequence can be conditioned on
        actually starting from |g,0⟩:

          1. (optional) ``readout_state_gef`` — catches a transmon a previous shot
             stranded in |f⟩, which a plain ge readout would score as |g⟩.
          2. A number-selective ge π at the n=0 dressed frequency.  It is narrow
             compared to |chi|, so it flips the transmon *only* when the cavity is
             empty: a measured |e⟩ afterwards means vacuum.
          3. ``accepted`` = transmon was in |g⟩ AND the selective π fired.

        The selective π leaves an accepted shot's transmon in |e⟩, so by default it is
        returned to |g⟩ with a conditional broadband x180.  On a rejected (photon-
        bearing) shot the selective π never fired and the transmon is already in |g⟩,
        so the conditional correctly does nothing — but a rejected shot may also be the
        one where the transmon was in |e⟩/|f⟩ to begin with, which this does not repair.
        Callers that retry on rejection re-run their reset anyway; callers that
        post-select should discard the shot rather than trust the state.

        Costs two readouts plus a (long) selective π on every shot — this is not free,
        and it is why every node defaults it off.

        Args:
            qubit:                QuAM transmon object (provides .xy and .resonator).
            accepted:             QUA bool variable, set True when |g,0⟩ is heralded.
            selective_pulse_name: Number-selective ge π operation on ``qubit.xy``.  Must
                                  be narrow compared to |chi| or it will fire regardless
                                  of photon number and the filter will pass everything.
            check_transmon:       Also require the transmon to start in |g⟩ (GEF readout).
                                  Requires calibrated ``qubit.resonator.gef_centers``.
            restore_to_ground:    Undo the selective π on an accepted shot (default True).
        """
        if check_transmon and not getattr(qubit.resonator, "gef_centers", None):
            _logger.warning(
                "vacuum_filter_qua(check_transmon=True) needs qubit.resonator.gef_centers. "
                "Run the GEF IQ blobs calibration node (15) first, or pass check_transmon=False."
            )

        nominal_ge_if = int(qubit.xy.intermediate_frequency)
        state_vac = declare(int)

        if check_transmon:
            state_g = declare(int)
            qubit.readout_state_gef(state_g)
            align()

        # Number-selective ge pi at n = 0: fires iff the cavity is empty.
        qubit.xy.update_frequency(self.ge_if_at_fock(qubit, 0))
        qubit.xy.play(selective_pulse_name)
        qubit.xy.update_frequency(nominal_ge_if)

        align()
        qubit.readout_state(state_vac)
        align()

        if check_transmon:
            assign(accepted, (state_g == 0) & (state_vac == 1))
        else:
            assign(accepted, state_vac == 1)

        if restore_to_ground:
            # The selective pi left an accepted shot in |e>; a rejected shot never
            # flipped, so this is a no-op there.
            with if_(state_vac == 1):
                qubit.xy.play("x180")
            align()

    def fock_prep_qua_filtered(
        self,
        fock_level: int,
        qubit,
        protocol: Literal["sfo", "sfp", "pc"] = "sfo",
        ff_repeat: int = 1,
        sfp_max_retries: int = 20,
        verify_each_pulse: bool = True,
        n_corrections=None,
        use_vacuum_filter: bool = False,
        use_ff_filter: bool = False,
        use_parity_filter: bool = False,
        selective_pulse_name: str = "selective_x180",
        mode: Literal["retry", "postselect"] = "retry",
        reset_fn: Optional[Callable[[], None]] = None,
        max_prep_attempts: int = 10,
        accepted=None,
        attempts=None,
        save_vacuum=None,
        save_ff=None,
        save_parity=None,
        save_ff_per_rung: Optional[List] = None,
        save_attempts=None,
    ) -> None:
        """Climb the sideband ladder to |fock_level⟩ with optional per-shot filtering.

        One entry point for every node that prepares a Fock state, so the filters live
        here instead of being copy-pasted into ~15 calibration nodes.  With all three
        filter flags False (the default) this emits exactly the same QUA as calling
        :meth:`fock_prep_qua` / :meth:`fock_prep_qua_sfp` / :meth:`fock_prep_qua_pc`
        directly — opting in is the only thing that changes the sequence.

        The three filters check different things and compose as a chain:

        =============  ===========================================================
        vacuum         Before the ladder: is the starting state really |g,0⟩?
                       (:meth:`vacuum_filter_qua`)
        feedforward    During the ladder: did every rung's photon actually land?
                       (``protocol='sfp'``, per-rung GEF herald)
        parity         After the ladder: does the cavity parity match |fock_level⟩?
                       (:meth:`parity_filter_qua`)
        =============  ===========================================================

        Two ways to use the result:

        ``mode='retry'`` (default) — on rejection, reset and prepare again, up to
        ``max_prep_attempts``.  Needs ``reset_fn``.  Nothing is discarded, so a node's
        dataset shape, stream processing and analysis are unaffected; ``accepted``
        reports only whether the *last* attempt passed, which is a diagnostic, not a
        mask.  Note that a shot exhausting the attempt budget still proceeds with a
        known-bad state, so a low accept rate means the data is contaminated even
        though the filters were on.

        ``mode='postselect'`` — emit the chain once and stream the flags; the caller
        masks shots offline.  Unbiased, but the node must save per-shot raw data.

        Args:
            fock_level:           Target photon number.  0 skips the ladder entirely
                                  (the vacuum filter, if on, still runs).
            qubit:                QuAM transmon object.
            protocol:             'sfo' plain ladder | 'sfp' per-rung feedforward |
                                  'pc' per-step parity correction.  ``use_ff_filter``
                                  implies 'sfp'.
            ff_repeat:            ['sfp'] consecutive |g⟩ heralds required per rung.
            sfp_max_retries:      ['sfp'] hard cutoff on feedforward attempts per rung.
            n_corrections:        ['pc'] optional QUA int counting corrected steps.
            use_vacuum_filter:    Herald |g,0⟩ before the ladder.
            use_ff_filter:        Require every rung's feedforward to converge.
            use_parity_filter:    Check the parity expected at |fock_level⟩ afterwards.
            selective_pulse_name: Number-selective ge π used by the vacuum filter.
            mode:                 'retry' or 'postselect' (see above).
            reset_fn:             Zero-argument callable emitting the cavity+qubit reset
                                  QUA.  Required by 'retry' mode; see
                                  ``calibration_utils.shared.make_reset_fns``.
            max_prep_attempts:    ['retry'] bound on the whole-chain retry loop.
            accepted:             QUA bool receiving the chain outcome.  Allocated
                                  internally when None and any filter is on.
            attempts:             ['retry'] optional QUA int receiving the attempt count.
            save_vacuum/save_ff/save_parity:
                                  Optional streams for the individual filter flags.
            save_ff_per_rung:     Optional list of ``fock_level`` streams, one per rung.
            save_attempts:        ['retry'] optional stream for the attempt count.

        Caveat inherited from the primitives: :meth:`parity_filter_qua` and
        :meth:`fock_prep_qua_pc` discriminate against the *vacuum* readout threshold
        ``qubit.resonator.operations['readout'].threshold``, which drifts once the
        cavity holds photons.  The per-Fock value lives in
        ``transitions['f{k}g{k+1}'].ge_iq_threshold`` (node 06d) but is not wired in
        yet, so the parity filter gets less reliable as ``fock_level`` grows.
        """
        if protocol == "pc" and use_ff_filter:
            raise ValueError(
                "use_ff_filter=True is incompatible with protocol='pc' (per-step parity "
                "correction and per-rung feedforward are two correction strategies at the "
                "same step granularity) — choose one."
            )
        if use_ff_filter:
            protocol = "sfp"
        if mode not in ("retry", "postselect"):
            raise ValueError(f"mode must be 'retry' or 'postselect', got {mode!r}.")

        any_filter = use_vacuum_filter or use_ff_filter or use_parity_filter
        if mode == "retry" and any_filter and reset_fn is None:
            raise ValueError(
                "fock_prep_qua_filtered(mode='retry') needs reset_fn to re-prepare a "
                "rejected shot. Pass one (see calibration_utils.shared.make_reset_fns), "
                "or use mode='postselect'."
            )

        if not any_filter:
            # Nothing to filter on: emit the bare ladder, unchanged.
            self._fock_prep_ladder_qua(fock_level, qubit, protocol, ff_repeat, sfp_max_retries, n_corrections)
            if accepted is not None:
                assign(accepted, True)
            return

        if accepted is None:
            accepted = declare(bool)
        vac_ok = declare(bool) if use_vacuum_filter else None
        ff_ok = declare(bool) if use_ff_filter else None
        par_ok = declare(bool) if use_parity_filter else None
        I_pf = declare(fixed) if use_parity_filter else None

        nominal_ge_if = int(qubit.xy.intermediate_frequency)
        expected_parity = "odd" if (fock_level % 2 == 1) else "even"

        def _emit_chain():
            """One pass of vacuum filter → ladder → parity filter."""
            assign(accepted, True)

            if use_vacuum_filter:
                self.vacuum_filter_qua(
                    qubit, vac_ok, selective_pulse_name=selective_pulse_name
                )
                assign(accepted, accepted & vac_ok)
                align()

            if use_ff_filter:
                assign(ff_ok, True)
            if fock_level > 0:
                self._fock_prep_ladder_qua(
                    fock_level,
                    qubit,
                    protocol,
                    ff_repeat,
                    sfp_max_retries,
                    n_corrections,
                    accepted=ff_ok,
                    save_ff_per_rung=save_ff_per_rung,
                    verify_each_pulse=verify_each_pulse,
                )
            if use_ff_filter:
                assign(accepted, accepted & ff_ok)
            align()

            if use_parity_filter:
                # The parity Ramsey MUST be driven at the n=0 frequency, not at the
                # target level's. In a frame rotating at f_k, a cavity state |n> picks
                # up phase pi*(n-k) over the parity time, so the target always ends
                # EXCITED regardless of k -- while parity_filter_qua's convention
                # (even -> excited, odd -> ground) assumes the n=0 frame. Driving at
                # f_k therefore inverts the acceptance for every ODD level: it keeps
                # the even-parity contamination and rejects the state being measured.
                # Node 13 gets this right; fock_prep_qua_pc and node 21 do not.
                qubit.xy.update_frequency(self.ge_if_at_fock(qubit, 0))
                self.parity_filter_qua(qubit, expected_parity, I_pf, par_ok)
                assign(accepted, accepted & par_ok)

                # parity_filter_qua leaves the transmon in whatever the Ramsey readout
                # projected it to, and says so: "Caller must reset the qubit (e.g.
                # conditional x180 on I_pf) before the next gate."  Omitting that is not
                # a neutral oversight here, because acceptance SELECTS the excited
                # branch for an even target: 'even' accepts I_pf > threshold, i.e.
                # exactly the shots measured in |e>.  Every accepted even-parity shot
                # therefore entered the next gate excited.
                #
                # Measured on q1/alice before this fix -- far-detuned probe baseline,
                # which should read the transmon's residual excitation:
                #     |0> (even)  0.25      |1> (odd)  0.08      |2> (even)  0.285
                # and |2> fell to 0.09 the moment the parity filter was switched off.
                # The odd level was clean precisely because 'odd' accepts the GROUND
                # branch.
                with if_(I_pf > float(qubit.resonator.operations["readout"].threshold)):
                    qubit.xy.play("x180")
                align(qubit.xy.name, qubit.resonator.name)

            qubit.xy.update_frequency(nominal_ge_if)

        if mode == "retry":
            if attempts is None:
                attempts = declare(int)
            assign(accepted, False)
            assign(attempts, 0)
            with while_(~accepted & (attempts < max_prep_attempts)):
                reset_fn()
                align()
                _emit_chain()
                assign(attempts, attempts + 1)
            if save_attempts is not None:
                save(attempts, save_attempts)
        else:
            _emit_chain()

        if use_parity_filter:
            # The parity Ramsey left the transmon projected, not in |g>. Undo it from
            # the measurement already in hand rather than paying for another readout.
            ge_threshold = float(qubit.resonator.operations["readout"].threshold)
            with if_(I_pf > ge_threshold):
                qubit.xy.play("x180")
            align()

        if save_vacuum is not None and use_vacuum_filter:
            save(vac_ok, save_vacuum)
        if save_ff is not None and use_ff_filter:
            save(ff_ok, save_ff)
        if save_parity is not None and use_parity_filter:
            save(par_ok, save_parity)

    def _fock_prep_ladder_qua(
        self,
        fock_level: int,
        qubit,
        protocol: str,
        ff_repeat: int,
        sfp_max_retries: int,
        n_corrections=None,
        accepted=None,
        save_ff_per_rung: Optional[List] = None,
        verify_each_pulse: bool = True,
    ) -> None:
        """Dispatch to the three ladder implementations. Internal helper for
        :meth:`fock_prep_qua_filtered`; no filtering of its own."""
        if fock_level <= 0:
            return
        if protocol == "pc":
            self.fock_prep_qua_pc(fock_level, qubit, n_corrections=n_corrections)
        elif protocol == "sfp":
            self.fock_prep_qua_sfp(
                fock_level,
                qubit,
                ff_repeat,
                sfp_max_retries,
                accepted=accepted,
                save_ff_per_rung=save_ff_per_rung,
                verify_each_pulse=verify_each_pulse,
            )
        elif protocol == "sfo":
            self.fock_prep_qua(fock_level, qubit)
        else:
            raise ValueError(f"Unknown fock prep protocol {protocol!r} (expected 'sfo', 'sfp' or 'pc').")

