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
from typing import Any, Dict, Optional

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
    strict_timing_,
    wait,
    while_,
)

_logger = logging.getLogger(__name__)

__all__ = ["CavityTransmonPair", "SidebandStarkPulseRecord", "SidebandTransition"]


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
    """

    sideband_amplitude: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None
    ramp_length_ns: Optional[int] = None
    n_rep: Optional[int] = None

    #: Fields that define pulse identity, and so decide staleness.  ``n_rep`` is
    #: deliberately excluded: it is an amplification factor, not a pulse property.
    _IDENTITY_FIELDS = ("sideband_amplitude", "pi_flat_top_length_ns", "ramp_length_ns")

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
            if isinstance(a, float) or isinstance(b, float):
                scale = max(abs(float(a)), abs(float(b)), 1e-30)
                if abs(float(a) - float(b)) / scale > rel_tol:
                    return False
            elif int(a) != int(b):
                return False
        return True

    def describe(self) -> str:
        """Return a short one-line human-readable summary, for log and error messages."""
        return (
            f"amp={self.sideband_amplitude}, "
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
        dephasing:            Sideband dephasing time T2* [ns], extracted from the decaying
                              cosine fit of the sideband Ramsey experiment.  Renamed from
                              ``T2_star_ns``.  Calibrated by node 26c.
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
                              duration.  Distinct from ``dephasing``: this captures the
                              amplitude/energy-relaxation-like error accumulated by the
                              repeated SWAP operation itself, rather than the sideband
                              transition's intrinsic Ramsey coherence time.  ``None`` until
                              calibrated by node 20.
    """

    RF_frequency: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None
    rabi_rate_hz: Optional[float] = None
    ge_iq_threshold: Optional[float] = None
    delta_f_focka: Optional[float] = None
    ef_delta_f_focka: Optional[float] = None
    dephasing: Optional[float] = None
    resonator_f_fock_hz: Optional[float] = None
    sideband_cooling_time: Optional[int] = None
    decay: Optional[float] = None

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
        """
        sideband_drive = self.sideband_drive

        if flat_top_duration_clk is None and flat_top_duration_ns is not None:
            flat_top_duration_clk = flat_top_duration_ns // 4

        with strict_timing_():
            sideband_drive.play("sideband_ramp_up", amplitude_scale=amplitude_scale)
            if flat_top_duration_clk is not None:
                sideband_drive.play("sideband_square", amplitude_scale=amplitude_scale, duration=flat_top_duration_clk)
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
        """
        sideband_drive = self.sideband_drive

        if dphi_sign not in (1, -1):
            raise ValueError(f"dphi_sign must be +1 or -1; got {dphi_sign!r}")

        if flat_top_duration_clk is None:
            flat_top_duration_clk = self.resolve_flat_top_clk(k)

        if set_frequency:
            sb_rf = self.get_transition_rf(k)
            if_offset = int(sb_rf - sideband_drive.RF_frequency)
            sideband_drive.update_frequency(int(sideband_drive.intermediate_frequency) + if_offset)

        # dphi = pi - theta, expressed in turns because frame_rotation_2pi takes turns.
        dphi_turns = (int(dphi_sign) * (np.pi - float(theta)) / (2 * np.pi)) % 1.0

        reset_frame(sideband_drive.name)
        # One strict_timing_ block around *all* repetitions, not one per repetition:
        # that keeps the layers contiguous too, so the total played duration is
        # exactly snap_layer_total_length_ns() and a plain wait of that length is a
        # genuine timing match.
        with strict_timing_() if strict_timing else nullcontext():
            for _ in range(int(n_rep)):
                self.play_sideband_flattop(
                    flat_top_duration_clk=flat_top_duration_clk,
                    amplitude_scale=amplitude_scale,
                )
                frame_rotation_2pi(dphi_turns, sideband_drive.name)
                self.play_sideband_flattop(
                    flat_top_duration_clk=flat_top_duration_clk,
                    amplitude_scale=amplitude_scale,
                )
                # Undo this repetition's advance so every repetition starts from the
                # same frame and the n_rep layers are genuinely identical.
                reset_frame(sideband_drive.name)

    # ------------------------------------------------------------------
    # Parasitic SNAP Stark phase helpers
    # ------------------------------------------------------------------

    def snap_layer_total_length_ns(self, k: int, n_rep: int = 1, override_ns: Optional[int] = None) -> int:
        """Return the total played length [ns] of a SNAP layer on f{k}g{k+1}.

        One layer is two shaped pi-pulses, each ``flat_top + 2 * ramp`` long, so the
        total is ``n_rep * 2 * (flat_top + 2 * ramp)``.  Used by the measuring node
        to build a reference branch of exactly matching duration.

        This is the *played* length and assumes the pulses are contiguous, which is
        what :meth:`play_sideband_snap_layer_qua` guarantees via ``strict_timing``.
        With ``strict_timing=False`` the compiler may insert gaps and the real
        duration can exceed this, so a wait of this length would no longer match.
        """
        flat_top_ns = self.resolve_flat_top_clk(k, override_ns) * 4
        ramp_ns = int(self.sideband_drive.operations["sideband_ramp_up"].length)
        return int(n_rep) * 2 * (flat_top_ns + 2 * ramp_ns)

    def current_stark_pulse_record(
        self,
        k: int,
        override_ns: Optional[int] = None,
        n_rep: Optional[int] = None,
    ) -> SidebandStarkPulseRecord:
        """Build a :class:`SidebandStarkPulseRecord` from the *live* pulse settings.

        This is what a stored record is compared against to decide whether a stored
        Stark phase is still valid.  The measuring node also uses it to stamp the
        record it writes.

        Args:
            k:           Transition index (0 = f0g1).
            override_ns: Flat-top duration [ns] actually used, when it differed from
                         the calibrated ``pi_flat_top_length_ns``.
            n_rep:       Repetition count to record (provenance only).
        """
        ops = self.sideband_drive.operations
        return SidebandStarkPulseRecord(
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

            align(qubit.xy.name, sideband_drive.name)
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align(sideband_drive.name, qubit.xy.name)

    def fock_prep_qua_sfp(
        self,
        fock_level: int,
        qubit,
        ff_repeat: int = 1,
        sfp_max_retries: int = 20,
    ) -> None:
        """Generate QUA statements to prepare Fock |fock_level⟩ with measurement feedforward.

        After each sideband step j, calls qubit.readout_state_gef() and corrects:
          state 0 (|g⟩): success → increment ff_counter
          state 1 (|e⟩): apply EF_x180 → |f⟩, retry sideband
          state 2 (|f⟩): retry sideband directly
        Continues until ff_repeat consecutive ground-state outcomes OR sfp_max_retries
        total attempts, whichever comes first.  The hard cutoff prevents the loop
        from blocking indefinitely when readout or sideband calibration is imperfect.

        Args:
            fock_level:       Target Fock level to prepare.
            qubit:            QuAM transmon object.
            ff_repeat:        Consecutive |g⟩ measurements required per step (default 1).
            sfp_max_retries:  Maximum total feedforward attempts per sideband step
                              before giving up and moving on (default 20).

        Requires qubit.resonator.gef_centers and GEF_frequency_shift to be calibrated.
        """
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

            qubit.xy.update_frequency(ge_if_j)
            qubit.xy.play("x180")
            qubit.xy.update_frequency(ef_if_j)
            qubit.xy.play("EF_x180")

            align(qubit.xy.name, sideband_drive.name)
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align(sideband_drive.name, qubit.xy.name, qubit.resonator.name)

            assign(ff_counter, 0)
            assign(ff_total, 0)
            with while_((ff_counter < ff_repeat) & (ff_total < sfp_max_retries)):
                qubit.readout_state_gef(state_ff)
                align(qubit.resonator.name, qubit.xy.name, sideband_drive.name)
                assign(ff_total, ff_total + 1)

                with if_(state_ff == 0):
                    assign(ff_counter, ff_counter + 1)
                with else_():
                    assign(ff_counter, 0)
                    with if_(state_ff == 1):
                        qubit.xy.update_frequency(ef_if_j)
                        qubit.xy.play("EF_x180")
                    align(qubit.xy.name, sideband_drive.name)
                    sideband_drive.update_frequency(target_if_j)
                    self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)
                    align(sideband_drive.name, qubit.xy.name, qubit.resonator.name)

            align(sideband_drive.name, qubit.xy.name)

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

            align(qubit.xy.name, sideband_drive.name)
            sideband_drive.update_frequency(target_if_j)
            self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)

            align(sideband_drive.name, qubit.xy.name, qubit.resonator.name)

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

                align(qubit.xy.name, sideband_drive.name)
                sideband_drive.update_frequency(target_if_j)
                self.play_sideband_flattop(flat_top_duration_clk=flat_top_clk_j)
                align(sideband_drive.name, qubit.xy.name)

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
                parity_clk = int(round(1.0 / (4.0 * abs(self.chi)) * 1e9 / 4))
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

        align(qubit.xy.name, qubit.resonator.name)
        qubit.resonator.measure("readout", qua_vars=(I_pf, Q_pf))
        qubit.resonator.wait(qubit.resonator.depletion_time // 4)
        align(qubit.resonator.name, qubit.xy.name)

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

