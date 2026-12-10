# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

"""Cavity QUA operations: displacement pulse and SNAP gate.

Both operations are collected here so all cavity-mode QUA primitives live in one
place.  ``CavityMode`` (in ``cavity_mode.py``) exposes them via:

* ``cavity_mode.displacement(...)``        — thin wrapper around ``_play_displacement``
* ``cavity_mode.snap_gate.apply(...)``      — ``SNAPGate`` QuAM component
"""
from __future__ import annotations

import logging
import numpy as np
from dataclasses import field
from typing import TYPE_CHECKING, Dict, Literal, Optional, Sequence, Union

from quam.core import QuamComponent, quam_dataclass
from quam.components.channels import MWChannel
from quam_builder.architecture.superconducting.components.xy_drive import XYDriveIQ, XYDriveMW

from qm.qua import (
    align,
    amp,
    frame_rotation,
    frame_rotation_2pi,
    play,
    reset_frame,
    reset_if_phase,
    strict_timing_,
)

if TYPE_CHECKING:
    pass  # CavityMode imported only for type hints to avoid circular import

__all__ = [
    "SNAPElementDrive",
    "SNAPElementDriveMW",
    "SNAPGate",
    "SidebandSNAPElementDrive",
    "SidebandSNAPElementDriveMW",
    "SidebandSNAPGate",
]

_logger = logging.getLogger(__name__)


def _play_displacement(
    cavity_mode_drive,
    amplitude=None,
    alpha_re=None,
    alpha_im=None,
    length: Optional[int] = None,
) -> None:
    """QUA displacement pulse on *cavity_mode_drive*.

    Args:
        cavity_mode_drive: The ``XYDriveIQ`` / ``XYDriveMW`` channel to play on.
        amplitude: Real amplitude scale factor (Python ``float`` or QUA ``fixed``).
            Used for simple displacements where the phase is fixed by the pulse
            calibration.  Ignored when *alpha_re* or *alpha_im* is given.
        alpha_re: In-phase (I) amplitude component (Python float or QUA fixed variable).
            Together with *alpha_im* this sets an arbitrary complex displacement via the
            QUA ``amp()`` IQ matrix.
        alpha_im: Quadrature (Q) amplitude component, paired with *alpha_re*.
        length: Optional pulse duration override in QUA clock cycles (4 ns each).
    """
    dur_kwarg: dict = {"duration": length} if length is not None else {}

    if alpha_re is not None or alpha_im is not None:
        _re = alpha_re if alpha_re is not None else 0.0
        _im = alpha_im if alpha_im is not None else 0.0
        play("displacement" * amp(_re, 0, _im, 0), cavity_mode_drive.name, **dur_kwarg)
    elif amplitude is not None:
        cavity_mode_drive.play("displacement", amplitude_scale=amplitude, **dur_kwarg)
    else:
        cavity_mode_drive.play("displacement", **dur_kwarg)


@quam_dataclass
class SNAPElementDrive(XYDriveIQ):
    """XYDriveIQ element for a parallel SNAP gate at a fixed Fock level.

    The intermediate frequency is computed live from QUAM references rather than
    stored as a fixed integer.  This means it automatically stays correct whenever
    ``chi`` is re-calibrated — no need to recreate the elements.

    Fields ``chi_hz`` and ``delta_f_focka_hz`` should be set as absolute QUAM
    references when the element is created::

        el = SNAPElementDrive(
            opx_output_I=qubit.xy.opx_output_I,
            opx_output_Q=qubit.xy.opx_output_Q,
            frequency_converter_up=qubit.xy.frequency_converter_up,
            RF_frequency="#/qubits/q1/xy/RF_frequency",
            fock_level=k,
            chi_hz="#/cavity_transmon_pairs/q1_alice/chi",
            delta_f_focka_hz="#/cavity_transmon_pairs/q1_alice/transitions/f0g1/delta_f_focka",
        )

    When ``machine.generate_config()`` is called, QUAM resolves the references to
    their current values and ``inferred_intermediate_frequency`` computes::

        IF = (RF_frequency − LO_frequency) + fock_level × chi + delta_f_focka
           = qubit_IF + fock_level × chi + delta_f_focka

    Attributes:
        fock_level: Fock level index (0-based) this element addresses.
        chi_hz: Per-photon dispersive shift [Hz].  Set as a QUAM reference to
            ``CavityTransmonPair.chi`` so updates propagate automatically.
            ``None`` is treated as 0 Hz (vacuum, no shift).
        delta_f_focka_hz: Kerr correction [Hz] at Fock |fock_level⟩ (deviation
            from linear chi·n).  Set as a QUAM reference to
            ``SidebandTransition.delta_f_focka`` for Fock level ``fock_level − 1``
            (relevant for fock_level > 0).  ``None`` or null in state means 0 Hz
            (correction not yet calibrated — uses linear chi only).
    """

    fock_level: int = 0
    chi_hz: Optional[float] = None
    delta_f_focka_hz: Optional[float] = None

    @property
    def inferred_intermediate_frequency(self) -> int:
        """Compute IF = qubit_base_IF + fock_level × chi + delta_f_focka."""
        # base_if = RF_frequency (QUAM ref to qubit.xy.RF_frequency) - LO_frequency
        base_if = super().inferred_intermediate_frequency

        # Guard against QUAM returning an unresolvable reference string instead of a
        # float (e.g. when chi or a sideband transition hasn't been calibrated yet).
        # Treat any non-numeric resolved value as 0 so generate_config() stays valid.
        try:
            chi_raw = self.chi_hz
            chi = float(chi_raw) if chi_raw is not None else 0.0
        except (TypeError, ValueError):
            chi = 0.0

        try:
            delta_raw = self.delta_f_focka_hz
            delta = float(delta_raw) if delta_raw is not None else 0.0
        except (TypeError, ValueError):
            delta = 0.0

        return int(base_if + self.fock_level * chi + delta)


@quam_dataclass
class SNAPElementDriveMW(XYDriveMW):
    """XYDriveMW element for a parallel SNAP gate at a fixed Fock level (OPX1000 / MW FEM).

    Identical behaviour to :class:`SNAPElementDrive` but inherits from
    :class:`XYDriveMW` so it generates the correct QM config for MW FEM hardware.
    Use this class when ``qubit.xy`` is an ``XYDriveMW`` instance.

    See :class:`SNAPElementDrive` for full documentation of the chi-tracking
    mechanism and how to set the QUAM reference fields.
    """

    fock_level: int = 0
    chi_hz: Optional[float] = None
    delta_f_focka_hz: Optional[float] = None

    @property
    def inferred_intermediate_frequency(self) -> int:
        """Compute IF = qubit_base_IF + fock_level × chi + delta_f_focka."""
        base_if = super().inferred_intermediate_frequency
        try:
            chi_raw = self.chi_hz
            chi = float(chi_raw) if chi_raw is not None else 0.0
        except (TypeError, ValueError):
            chi = 0.0
        try:
            delta_raw = self.delta_f_focka_hz
            delta = float(delta_raw) if delta_raw is not None else 0.0
        except (TypeError, ValueError):
            delta = 0.0
        return int(base_if + self.fock_level * chi + delta)


@quam_dataclass
class SNAPGate(QuamComponent):
    """Parallel SNAP gate for a single cavity mode.

    Each Fock level is assigned a :class:`SNAPElementDrive` element whose
    intermediate frequency auto-tracks ``chi`` via QUAM references.  All
    elements share the same physical output port as ``qubit.xy``; their signals
    sum at the DAC, implementing simultaneous, frequency-division-multiplexed
    selective pi pulses.

    **Usage in QUA programs**::

        # Apply pi phase to Fock |1> (D-SNAP step):
        cavity_mode.snap_gate.apply_single(fock_level=1, theta=np.pi,
                                           pair=pair, qubit=qubit)

        # General SNAP with arbitrary phases on levels 0–2:
        cavity_mode.snap_gate.apply(thetas=[0, np.pi, np.pi/2],
                                    pair=pair, qubit=qubit)

    **Initialisation** — run the "Initialise SNAP gate elements" cell in the
    calibration notebook after chi is calibrated (node 25/28).  Uses
    :class:`SNAPElementDrive` so the IF stays in sync with future chi updates.

    Attributes:
        snap_elements: Dict keyed ``"n0"``, ``"n1"``, … for Fock levels 0, 1, …
            Each value is a :class:`SNAPElementDrive` whose ``chi_hz`` field is a
            QUAM reference to ``CavityTransmonPair.chi``.
    """

    snap_elements: Dict[str, Union[SNAPElementDrive, SNAPElementDriveMW]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        thetas: Sequence[float],
        pair,
        qubit,
        phi0: float = 0.0,
    ) -> None:
        """Apply the SNAP gate with per-Fock-level phases.

        For each Fock level *n* whose ``|thetas[n]| > 1e-12``:
          1. ``frame_rotation(phi0)``
          2. ``play("selective_x180")``  (at fixed IF of snap_elements["n{n}"])
          3. ``frame_rotation(phi0 + π − thetas[n])``  (cumulative)
          4. ``play("selective_x180")``
          5. ``reset_if_phase()``

        With ``phi0=0, thetas[n]=π`` (D-SNAP convention) the two
        ``frame_rotation(0)`` calls are no-ops, reproducing the bare two-pi-pulse
        behaviour.

        All alignment with ``qubit.xy`` and ``cavity_mode_drive`` is handled
        internally — callers need **no** ``align()`` around this call.

        Args:
            thetas: Phase angles [rad] indexed by Fock level.  Entries whose
                absolute value is below 1e-12 are skipped (element stays idle).
            pair: The :class:`~quam_builder.architecture.superconducting
                .qubit_pair.cavity_transmon_pair.CavityTransmonPair` connecting
                this cavity mode to *qubit*.  Kept for API consistency and
                validation.
            qubit: The coupled transmon qubit object (provides ``qubit.xy``).
            phi0: Global reference frame angle [rad] applied before each pair
                of pi pulses.  Default ``0.0``.
        """
        if not self.snap_elements:
            raise ValueError(
                "snap_gate.snap_elements is empty.  Run the 'Initialise SNAP gate "
                "elements' cell in the calibration notebook after calibrating chi "
                "(node 25/28)."
            )

        cavity_mode = self.parent  # CavityMode
        cav_drive = cavity_mode.cavity_mode_drive
        # Only include snap elements that have a non-zero theta in this call.
        # Passing all snap elements to align() forces the OPX1000 compiler to
        # allocate hardware slots for every element on the shared port, which
        # exhausts resources when many snap elements exist (e.g. 10 per mode).
        active_names = [
            el.name
            for n, el in enumerate(self.snap_elements.values())
            if n < len(thetas) and abs(float(thetas[n])) > 1e-12
        ]
        all_names = active_names + [cav_drive.name, qubit.xy.name]

        align(*all_names)

        with strict_timing_():
            for n, el in enumerate(self.snap_elements.values()):
                if n >= len(thetas):
                    break
                th = float(thetas[n])
                if abs(th) < 1e-12:
                    continue
                frame_rotation(phi0, el.name)
                el.play("selective_x180")
                frame_rotation(phi0 + np.pi - th, el.name)  # cumulative
                el.play("selective_x180")
                reset_if_phase(el.name)

        align(*all_names)

    def apply_single(
        self,
        fock_level: int,
        theta: float,
        pair,
        qubit,
        phi0: float = 0.0,
    ) -> None:
        """Convenience wrapper: apply SNAP to a single Fock level.

        Equivalent to ``apply([0]*fock_level + [theta], pair, qubit, phi0)``.

        Args:
            fock_level: Index of the Fock level to address (0-based).
            theta: Phase [rad] to apply to ``|fock_level⟩``.
            pair: ``CavityTransmonPair`` for the qubit-cavity coupling.
            qubit: The coupled transmon qubit object.
            phi0: Reference frame angle [rad].
        """
        thetas = [0.0] * fock_level + [float(theta)]
        self.apply(thetas, pair, qubit, phi0)



# ===========================================================================
# Sideband SNAP: one element per rung, playable in parallel
# ===========================================================================
#
# A sideband SNAP layer on transition f{k}g{k+1} is two back-to-back pi pulses
# on that rung with the second one's drive phase advanced by (pi - theta).  The
# closed loop |g,k+1> -> |f,k> -> |g,k+1> returns the transmon to |g> and leaves
# exp(i*theta) on Fock level |k+1>.  See
# ``CavityTransmonPair.play_sideband_snap_layer_qua`` for the single-rung,
# shared-element version and for where this sign convention comes from.
#
# Why a separate element per rung
# -------------------------------
# ``play_sideband_snap_layer_qua`` retunes the ONE shared ``sideband_drive``
# element, so rungs can only be driven one after another.  Giving every rung its
# own element -- exactly as ``SNAPGate`` does for the transmon-selective SNAP --
# lets several rungs be driven simultaneously (frequency-division multiplexed on
# the shared port), so a multi-level sideband SNAP costs the same wall-clock time
# as a single-level one.
#
# Why rungs must share a flat-top duration
# ----------------------------------------
# Parallel rungs are played inside one ``strict_timing_()`` block and must start
# and finish together, so every active rung uses the SAME flat-top length T.
# The calibrated pi length differs per rung (node 06b stores
# ``pi_flat_top_length_ns`` at the fixed 0.9 amplitude), so the pi condition is
# restored by scaling the amplitude instead of the time:
#
#     Omega_k * T_k = pi      (calibrated)        =>      Omega ~ amplitude
#     amplitude_scale_k = T_k / T
#
# No new calibration is needed; T only has to be at least the longest rung's
# calibrated pi length, and longer T buys frequency selectivity between rungs.
#
# Fock |0> has no sideband partner (there is no f{-1}g{0}), so it can never be
# addressed and acts as the phase reference.  ``apply`` rejects a non-zero
# thetas[0] rather than silently ignoring it.


@quam_dataclass
class SidebandSNAPElementDrive(XYDriveIQ):
    """IQ-upconverted drive element for ONE sideband rung ``f{rung}g{rung+1}``.

    Shares the physical port (and the pulses) of ``pair.sideband_drive``; only
    the intermediate frequency differs, so that several rungs can be driven at
    once.  ``transition_rf_hz`` should be a QUAM reference to
    ``cavity_transmon_pairs/<pair>/transitions/f{k}g{k+1}/RF_frequency`` so the
    IF re-derives itself whenever the sideband bring-up nodes re-fit that rung.

    Attributes:
        rung: ``k`` of the driven transition ``f{k}g{k+1}``.  The Fock level it
            imprints a phase on is ``k + 1``.
        transition_rf_hz: RF frequency [Hz] of that transition, normally a QUAM
            reference.  Falls back to the inherited ``RF_frequency`` when it
            cannot be resolved.
        pi_flat_top_length_ns: calibrated pi flat-top [ns] for this rung at the
            drive's nominal amplitude, normally a QUAM reference to
            ``transitions/f{k}g{k+1}/pi_flat_top_length_ns``.  Used to derive the
            amplitude scale when several rungs share a flat-top duration.
    """

    rung: int = 0
    transition_rf_hz: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None

    @property
    def addressed_fock_level(self) -> int:
        """The Fock level this rung writes a phase on (``rung + 1``)."""
        return int(self.rung) + 1

    @property
    def inferred_intermediate_frequency(self) -> int:
        """IF = transition RF - LO, falling back to the inherited RF - LO.

        Unresolved QUAM references come back as the reference *string*, so the
        conversions are guarded exactly as in :class:`SNAPElementDrive`.
        """
        try:
            rf = float(self.transition_rf_hz)
            lo = float(self.LO_frequency)
        except (TypeError, ValueError):
            return int(super().inferred_intermediate_frequency)
        return int(rf - lo)


@quam_dataclass
class SidebandSNAPElementDriveMW(XYDriveMW):
    """MW-FEM drive element for ONE sideband rung ``f{rung}g{rung+1}``.

    Identical behaviour to :class:`SidebandSNAPElementDrive`; use this one when
    ``pair.sideband_drive`` is an ``XYDriveMW`` so the generated QM config is
    correct for MW-FEM hardware.
    """

    rung: int = 0
    transition_rf_hz: Optional[float] = None
    pi_flat_top_length_ns: Optional[int] = None

    @property
    def addressed_fock_level(self) -> int:
        """The Fock level this rung writes a phase on (``rung + 1``)."""
        return int(self.rung) + 1

    @property
    def inferred_intermediate_frequency(self) -> int:
        """IF = transition RF - LO, falling back to the inherited RF - LO."""
        try:
            rf = float(self.transition_rf_hz)
            lo = float(self.LO_frequency)
        except (TypeError, ValueError):
            return int(super().inferred_intermediate_frequency)
        return int(rf - lo)


@quam_dataclass
class SidebandSNAPGate(QuamComponent):
    """Parallel sideband SNAP gate for a single cavity mode.

    Each rung ``f{k}g{k+1}`` gets its own element, keyed by the Fock level it
    addresses (``"alice_sb_n1"`` drives f0g1 and phases |1>).  All elements sit
    on the sideband drive's physical port and sum at the DAC, giving
    simultaneous frequency-division-multiplexed rungs.

    **Usage**::

        # phase only |1>:
        cavity_mode.sideband_snap_gate.apply_single(1, np.pi, pair)

        # phase |1> and |2> at once, in the time of a single layer:
        cavity_mode.sideband_snap_gate.apply([0, np.pi, np.pi/2], pair)

    ``thetas`` is indexed by Fock level so the signature matches
    :meth:`SNAPGate.apply`; ``thetas[0]`` must be zero because |0> has no
    sideband partner.

    Attributes:
        sideband_snap_elements: Dict keyed ``"<mode>_sb_n1"``, ``"<mode>_sb_n2"``,
            ... for the Fock levels 1, 2, ... that each rung addresses.
    """

    sideband_snap_elements: Dict[
        str, Union[SidebandSNAPElementDrive, SidebandSNAPElementDriveMW]
    ] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def element_for_level(self, fock_level: int):
        """Return the rung element addressing ``fock_level`` (or None)."""
        for el in self.sideband_snap_elements.values():
            if int(getattr(el, "rung", -1)) + 1 == int(fock_level):
                return el
        return None

    def addressable_levels(self) -> list:
        """Sorted Fock levels this gate can phase (never includes 0)."""
        return sorted(
            int(getattr(el, "rung", -1)) + 1
            for el in self.sideband_snap_elements.values()
        )

    def resolve_flat_top_ns(self, levels: Sequence[int], pair=None) -> int:
        """Smallest common flat-top [ns] that keeps every rung a pi pulse.

        Every active rung must be at least as long as its own calibrated pi
        length, otherwise the amplitude scale would have to exceed 1.
        """
        lengths = []
        for n in levels:
            el = self.element_for_level(n)
            t = None
            if el is not None:
                try:
                    t = int(el.pi_flat_top_length_ns)
                except (TypeError, ValueError):
                    t = None
            if t is None and pair is not None:
                tr = pair.transitions.get(f"f{n - 1}g{n}")
                t = getattr(tr, "pi_flat_top_length_ns", None) if tr else None
            if t is None:
                raise ValueError(
                    f"No calibrated pi_flat_top_length_ns for Fock level |{n}> "
                    f"(transition f{n - 1}g{n}). Run node 06b (fNgN1 time Rabi) "
                    f"for that rung first."
                )
            lengths.append(int(t))
        return int(max(lengths))

    def resolve_parallel_flat_top_ns(
        self,
        levels: Sequence[int],
        pair=None,
        max_amplitude_sum: Optional[float] = 1.0,
        granularity_ns: int = 4,
    ) -> int:
        """Shortest flat top that keeps the summed DAC amplitude within budget.

        Each rung needs a fixed pi area ``A_k = amp_k * (ramp + T_cal_k)``, so
        at a common flat top ``T`` its amplitude is ``A_k / (ramp + T)`` and

            sum_k A_k / (ramp + T) <= max_amplitude_sum
            =>  T >= (sum_k A_k) / max_amplitude_sum - ramp

        Lengthening the pulse therefore fixes the DAC budget and improves
        rung-to-rung selectivity at the same time, which is why the two
        constraints do not fight each other.
        """
        levels = list(levels)
        base = self.resolve_flat_top_ns(levels, pair=pair)  # also validates calibration
        if max_amplitude_sum is None:
            return int(base)

        total_area = 0.0
        for n in levels:
            el = self.element_for_level(n)
            ramp = self._ramp_length_ns(n)
            t_cal = self.resolve_flat_top_ns([n], pair=pair)
            try:
                amp = float(el.operations["sideband_square"].amplitude)
            except (AttributeError, KeyError, TypeError, ValueError):
                amp = 1.0
            total_area += amp * (ramp + t_cal)

        ramp = self._ramp_length_ns(levels[0]) if levels else 0.0
        needed = total_area / float(max_amplitude_sum) - ramp
        T = max(float(base), needed)
        g = max(int(granularity_ns), 1)
        return int(np.ceil(T / g) * g)

    def _amplitude_scale(self, fock_level: int, flat_top_ns: int,
                         pair=None, ramp_ns: Optional[float] = None) -> float:
        """Amplitude scale preserving the calibrated pi area at duration ``T``.

        A sin^2 ramp contributes ``ramp/2`` of area at each end, so the pulse
        area is ``amplitude * (ramp + T)``.  The calibrated pi condition fixes
        ``A_pi = amp_cal * (ramp + T_cal)``, hence at a new flat top ``T``::

            scale = (ramp + T_cal) / (ramp + T)

        Ignoring the ramp term (i.e. using ``T_cal / T``) is wrong by a couple
        of percent, which is a couple of percent of pi -- enough to matter.
        """
        t_k = self.resolve_flat_top_ns([fock_level], pair=pair)
        if ramp_ns is None:
            ramp_ns = self._ramp_length_ns(fock_level)
        scale = (float(ramp_ns) + float(t_k)) / (float(ramp_ns) + float(flat_top_ns))
        if scale > 1.0 + 1e-9:
            raise ValueError(
                f"Fock level |{fock_level}> needs a {t_k} ns pi flat top but the "
                f"layer is only {flat_top_ns} ns, which would require an "
                f"amplitude scale of {scale:.3f} > 1. Increase flat_top_ns."
            )
        return scale

    def _gaussian_length_ns(self, fock_level: int, pair=None) -> int:
        """Length [ns] of this rung's gaussian SNAP tone.

        Read from the rung element's own ``sideband_snap`` operation when it
        resolves, else from the owning transition via ``pair``.
        """
        el = self.element_for_level(fock_level)
        if el is not None:
            op = el.operations.get(SIDEBAND_SNAP_OP)
            try:
                return int(op.length)
            except (AttributeError, TypeError, ValueError):
                pass
        if pair is not None:
            return int(pair.snap_length_ns_for(int(fock_level) - 1))
        raise ValueError(
            f"Cannot determine the gaussian SNAP tone length for Fock level "
            f"|{fock_level}>: the rung element has no resolvable "
            f"{SIDEBAND_SNAP_OP!r} operation and no pair was passed."
        )

    def _gaussian_amplitude(self, fock_level: int, pair=None) -> float:
        """Peak amplitude [V] of this rung's gaussian SNAP tone, for the DAC budget."""
        el = self.element_for_level(fock_level)
        if el is not None:
            op = el.operations.get(SIDEBAND_SNAP_OP)
            try:
                return float(op.amplitude)
            except (AttributeError, TypeError, ValueError):
                pass
        if pair is not None:
            return float(pair.snap_amplitude_v(int(fock_level) - 1))
        raise ValueError(
            f"Cannot determine the gaussian SNAP tone amplitude for Fock level "
            f"|{fock_level}>: the rung element has no resolvable "
            f"{SIDEBAND_SNAP_OP!r} operation and no pair was passed. Run node 24 "
            f"(sideband SNAP amplitude) for the f{int(fock_level) - 1}g{fock_level} rung."
        )

    def _ramp_length_ns(self, fock_level: int) -> float:
        """Length [ns] of the sin^2 ramp on this rung's element (0 if absent)."""
        el = self.element_for_level(fock_level)
        if el is None:
            return 0.0
        op = el.operations.get("sideband_ramp_up")
        try:
            return float(op.length)
        except (AttributeError, TypeError, ValueError):
            return 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        thetas: Sequence[float],
        pair,
        flat_top_ns: Optional[int] = None,
        n_rep: int = 1,
        dphi_sign: int = 1,
        max_amplitude_sum: Optional[float] = 1.0,
        waveform: Literal["flattop", "gaussian"] = "flattop",
    ) -> None:
        """Apply a sideband SNAP layer with per-Fock-level phases, in parallel.

        For every Fock level *n* >= 1 whose ``|thetas[n]| > 1e-12``, the rung
        ``f{n-1}g{n}`` plays::

            flat-top pi  ->  frame_rotation_2pi((pi - theta_n)/2pi)  ->  flat-top pi

        all rungs simultaneously inside one ``strict_timing_()`` block, then the
        frames are reset.  Alignment with the cavity drive is handled here, so
        callers need no ``align()`` around this call.

        Args:
            thetas: Phase angles [rad] indexed by Fock level.  ``thetas[0]`` must
                be zero -- |0> has no sideband partner and is the phase
                reference.  Entries below 1e-12 leave that rung idle, which
                costs nothing.
            pair: The ``CavityTransmonPair`` owning the sideband transitions.
            flat_top_ns: Common flat-top duration [ns].  Defaults to the longest
                calibrated pi length among the active rungs.  Longer values buy
                selectivity between rungs; the amplitude is scaled down to keep
                each rung a pi pulse.
            n_rep: Repetitions of the two-pulse loop.  The imprinted phase
                multiplies, which is what node 22 uses to amplify it.
            dphi_sign: ``+1``/``-1`` convention knob, matching
                ``play_sideband_snap_layer_qua``; only hardware can decide which
                sign matches.
            max_amplitude_sum: Cap on the summed DAC amplitude of the
                simultaneous rungs (they share one physical port).  ``None``
                disables the check.  When ``flat_top_ns`` is not given, the
                flat top is chosen to satisfy this cap.
            waveform: Which sideband pulse each rung plays.  ``"flattop"``
                (default) composes ramp + square + ramp and reaches each rung's
                pi by scaling the amplitude to a shared duration.  ``"gaussian"``
                plays the dedicated fixed-length SNAP tone, which is already a
                calibrated pi at its own per-rung amplitude -- so no amplitude
                scaling is applied, ``flat_top_ns`` is ignored, and every active
                rung must share one tone length.
        """
        if not self.sideband_snap_elements:
            raise ValueError(
                "sideband_snap_elements is empty.  Run the 'Initialise sideband "
                "SNAP elements' cell after the sideband bring-up nodes (06/06b)."
            )

        thetas = [float(t) for t in thetas]
        if thetas and abs(thetas[0]) > 1e-12:
            raise ValueError(
                f"thetas[0] = {thetas[0]:.6g} but Fock |0> has no sideband "
                f"partner, so its phase cannot be set.  |0> is the phase "
                f"reference: shift the other phases instead (subtracting "
                f"thetas[0] from every entry leaves the state unchanged up to a "
                f"global phase)."
            )

        active = [(n, th) for n, th in enumerate(thetas)
                  if n >= 1 and abs(th) > 1e-12]
        if not active:
            return

        missing = [n for n, _ in active if self.element_for_level(n) is None]
        if missing:
            raise ValueError(
                f"No sideband SNAP element for Fock level(s) {missing}; "
                f"available: {self.addressable_levels()}.  Either calibrate the "
                f"f{{n-1}}g{{n}} rung and re-run the initialisation cell, or "
                f"restrict the decomposition to the addressable levels."
            )

        if waveform not in ("flattop", "gaussian"):
            raise ValueError(f"waveform must be 'flattop' or 'gaussian'; got {waveform!r}")

        levels = [n for n, _ in active]

        if waveform == "gaussian":
            # The gaussian tone is a fixed-length pulse that is already a pi at its
            # own per-rung amplitude, so the flat-top area arithmetic
            # (resolve_parallel_flat_top_ns / _amplitude_scale) does not apply and
            # must not be allowed to run: scaling a calibrated pi by
            # (ramp + T_cal)/(ramp + T) would simply detune it from pi.
            flat_top_clk = None
            scales = {n: None for n in levels}
            _amps = [self._gaussian_amplitude(n, pair=pair) for n in levels]
            # Parallel rungs start and finish together, so a shared length is not a
            # convenience but a requirement.
            _lengths = {n: self._gaussian_length_ns(n, pair=pair) for n in levels}
            if len(set(_lengths.values())) > 1:
                raise ValueError(
                    f"Parallel gaussian SNAP needs one tone length across the active "
                    f"rungs, but got {_lengths}. The rungs are played inside one "
                    f"strict_timing_() block and must start and finish together: set "
                    f"the same snap_length_ns on every transition involved, or drive "
                    f"them one at a time."
                )
        else:
            if flat_top_ns is None:
                flat_top_ns = self.resolve_parallel_flat_top_ns(
                    levels, pair=pair, max_amplitude_sum=max_amplitude_sum)
            flat_top_clk = int(flat_top_ns) // 4
            scales = {n: self._amplitude_scale(n, flat_top_ns, pair=pair) for n in levels}
            _amps = []
            for n in levels:
                el = self.element_for_level(n)
                try:
                    nominal = float(el.operations["sideband_square"].amplitude)
                except (AttributeError, KeyError, TypeError, ValueError):
                    nominal = 1.0
                _amps.append(nominal * scales[n])

        # Simultaneous rungs sum at the DAC.  The sideband drive normally runs
        # near full scale, so this is a real constraint, not a formality:
        # clipping would quietly distort every pulse in the layer.
        _total = float(np.sum(_amps))
        if max_amplitude_sum is not None and _total > float(max_amplitude_sum) + 1e-9:
            _fix = (
                "Drive fewer rungs at once, lengthen the tone (snap_length_ns -- a "
                "longer gaussian reaches pi at a lower amplitude), or raise "
                "max_amplitude_sum if the port genuinely has the headroom."
                if waveform == "gaussian" else
                "Lengthen flat_top_ns (amplitude falls as 1/(ramp+T)), drive fewer "
                "rungs at once, or raise max_amplitude_sum if the port genuinely has "
                "the headroom."
            )
            raise ValueError(
                f"Driving Fock levels {levels} together needs a summed DAC "
                f"amplitude of {_total:.3f} (per rung: "
                f"{[round(a, 3) for a in _amps]}), above the {max_amplitude_sum} "
                f"limit. The rungs sum on one physical port, so this would clip. "
                + _fix
            )

        cavity_mode = self.parent
        cav_drive = cavity_mode.cavity_mode_drive
        elements = {n: self.element_for_level(n) for n in levels}

        # Only the active rungs are aligned: every aligned element costs a
        # hardware slot on the shared port (same constraint as SNAPGate.apply).
        all_names = [elements[n].name for n in levels] + [cav_drive.name]

        align(*all_names)
        for n in levels:
            reset_frame(elements[n].name)

        with strict_timing_():
            for _ in range(int(n_rep)):
                for n, th in active:
                    _play_sideband_pi(elements[n], flat_top_clk, scales[n], waveform)
                for n, th in active:
                    dphi_turns = (int(dphi_sign) * (np.pi - float(th)) / (2 * np.pi)) % 1.0
                    frame_rotation_2pi(dphi_turns, elements[n].name)
                for n, th in active:
                    _play_sideband_pi(elements[n], flat_top_clk, scales[n], waveform)
                for n in levels:
                    reset_frame(elements[n].name)

        align(*all_names)

    def apply_single(
        self,
        fock_level: int,
        theta: float,
        pair,
        flat_top_ns: Optional[int] = None,
        n_rep: int = 1,
        dphi_sign: int = 1,
        waveform: Literal["flattop", "gaussian"] = "flattop",
    ) -> None:
        """Convenience wrapper: sideband SNAP on a single Fock level.

        Equivalent to ``apply([0]*fock_level + [theta], pair, ...)``.
        """
        if int(fock_level) < 1:
            raise ValueError(
                f"fock_level must be >= 1 (|0> has no sideband partner), "
                f"got {fock_level}."
            )
        thetas = [0.0] * int(fock_level) + [float(theta)]
        self.apply(thetas, pair, flat_top_ns=flat_top_ns, n_rep=n_rep,
                   dphi_sign=dphi_sign, waveform=waveform)


#: Operation key under which a per-rung element carries its gaussian SNAP tone.
#: The element is already rung-specific, so it needs no rung in the name; the
#: reference points at the pair's ``f{k}g{k+1}_snap`` operation.
SIDEBAND_SNAP_OP = "sideband_snap"


def _play_sideband_pi(
    element,
    flat_top_clk: Optional[int],
    amplitude_scale: Optional[float],
    waveform: Literal["flattop", "gaussian"] = "flattop",
) -> None:
    """One sideband pi-pulse on a per-rung element.

    ``"flattop"`` plays ramp_up + square(flat_top_clk) + ramp_down, mirroring
    ``CavityTransmonPair.play_sideband_flattop``.  ``"gaussian"`` plays the single
    fixed-length SNAP tone instead, at its own calibrated amplitude.

    Neither opens a ``strict_timing_()`` of its own, because the caller already
    holds one open across all rungs.
    """
    if waveform == "gaussian":
        element.play(SIDEBAND_SNAP_OP, amplitude_scale=amplitude_scale)
        return
    element.play("sideband_ramp_up", amplitude_scale=amplitude_scale)
    element.play("sideband_square", amplitude_scale=amplitude_scale,
                 duration=flat_top_clk)
    element.play("sideband_ramp_down", amplitude_scale=amplitude_scale)
