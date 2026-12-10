import math
from typing import Callable, Dict, Any, Union, Optional, Literal
from dataclasses import field
from logging import getLogger

from quam.core import quam_dataclass
from quam.components.quantum_components import Qubit
from quam_builder.architecture.superconducting.components.xy_drive import (
    XYDriveIQ,
    XYDriveMW,
)
from quam_builder.architecture.superconducting.cavity.cavity_operations import (
    SNAPGate,
    SidebandSNAPGate,
    _play_displacement,
)

import numpy as np
from qm.qua import (
    align,
    assign,
    declare,
    elif_,
    if_,
    save,
    StreamType,
    update_frequency,
    wait,
    while_,
)
from qualang_tools.macros import long_wait


__all__ = ["CavityMode"]


@quam_dataclass
class CavityMode(Qubit):
    """
    Example QUAM component for a transmon qubit.

    Attributes:
        id (Union[int, str]): The id of the Transmon, used to generate the name.
            Can be a string, or an integer in which case it will add `Channel._default_label`.
        xy (Union[MWChannel, IQChannel]): The xy drive component.
        resonator (Union[ReadoutResonatorIQ, ReadoutResonatorMW]): The readout resonator component.
        f_01 (float): The 0-1 transition frequency in Hz. Default is None.
        f_12 (float): The 1-2 transition frequency in Hz. Default is None.
        anharmonicity (int): The transmon anharmonicity in Hz. Default is None.
        T1 (float): The transmon T1 in seconds. Default is None.
        T2ramsey (float): The transmon T2* in seconds.
        T2echo (float): The transmon T2 in seconds.
        self_kerr_hz (float): The cavity mode self-Kerr K in Hz. Default is None.
        thermalization_time_factor (int): Thermalization time in units of T1. Default is 5.
        sigma_time_factor (int): Sigma time factor for pulse shaping. Default is 5.
        GEF_frequency_shift (int): The frequency shift for the GEF states. Default is None.
        grid_location (str): Qubit location in the plot grid as "column, row".
        gate_fidelity (Dict[str, Any]): Collection of single qubit gate fidelity.
        extras (Dict[str, Any]): Additional attributes for the transmon.

    Methods:
        name: Returns the name of the transmon.
        inferred_f_12: Returns the 0-2 (e-f) transition frequency in Hz, derived from f_01 and anharmonicity.
        inferred_anharmonicity: Returns the transmon anharmonicity in Hz, derived from f_01 and f_12.
        sigma: Returns the sigma value for a given pulse.
        thermalization_time: Returns the single-photon thermalization time in ns.
        thermalization_time_for_fock: Same, scaled to empty |n⟩ to the same residual.
        set_gate_shape: Sets the shape of the single qubit gates.
        reset: Reset the cavity mode with a chosen method ("thermal", "active_sideband",
            "active_sideband_v2" or "q_switch").
        reset_cavity_thermal: Wait for passive decay to vacuum, scaled by the photon
            number being cleared (fock_n).
        reset_cavity_q_switch: Pump the photons into the lossy readout resonator via the
            Q-switch drive (state-agnostic, leaves the transmon untouched).
        reset_cavity_sideband_cooling: Actively cool to vacuum via repeated f0g1 π-pulses (|n,g⟩→|n-1,f⟩).
    """

    id: Union[int, str]

    cavity_mode_drive: Union[XYDriveIQ, XYDriveMW] = None
    snap_gate: Optional[SNAPGate] = None
    sideband_snap_gate: Optional[SidebandSNAPGate] = None

    T1: float = None
    T2ramsey: float = None
    T2echo: float = None

    self_kerr_hz: Optional[float] = None
    """Cavity mode self-Kerr K [Hz], as an ordinary frequency (not angular).

    The mode Hamiltonian is ``H/h = f_c n + (K/2) n (n-1)``, so the cavity
    transition frequency drops by K per photon already present:

        f(n -> n+1) = f_c + K n

    **Sign convention: K < 0 means the 1->2 transition sits below 0->1**, which is
    the usual case for a cavity made nonlinear by a dispersively coupled transmon.
    The leading estimate is ``K = -chi^2 / (4 |anharmonicity|)``, which on this
    sample (chi = -495 kHz, anharmonicity = -146 MHz) gives about -420 Hz.

    This is the *self*-Kerr of the mode: a property of the cavity alone, not of any
    qubit-cavity pair.  Do not confuse it with the per-Fock *qubit* frequency
    corrections ``delta_f_focka`` / ``ef_delta_f_focka`` on
    :class:`SidebandTransition`, which are cross-Kerr terms and live on the pair.

    Calibrated by node 34 (cavity self-Kerr), which fits the coherent-state phase
    rotation rate against |alpha|^2; the slope is K and the intercept is the drive
    detuning.  ``None`` until first calibration.  The alphas, wait times and
    displacement calibration the fit relied on are not stored here -- they live in
    that node's saved run record alongside the fit uncertainty."""

    thermalization_time_factor: int = 5

    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def inferred_f_12(self) -> float:
        """The 0-2 (e-f) transition frequency in Hz, derived from f_01 and anharmonicity"""
        name = getattr(self, "name", self.__class__.__name__)
        if not isinstance(self.f_01, (float, int)):
            raise AttributeError(
                f"Error inferring f_12 for channel {name}: {self.f_01=} is not a number"
            )
        if not isinstance(self.anharmonicity, (float, int)):
            raise AttributeError(
                f"Error inferring f_12 for channel {name}: {self.anharmonicity=} is not a number"
            )
        return self.f_01 + self.anharmonicity

    @property
    def inferred_anharmonicity(self) -> float:
        """The transmon anharmonicity in Hz, derived from f_01 and f_12."""
        name = getattr(self, "name", self.__class__.__name__)
        if not isinstance(self.f_01, (float, int)):
            raise AttributeError(
                f"Error inferring anharmonicity for channel {name}: {self.f_01=} is not a number"
            )
        if not isinstance(self.f_12, (float, int)):
            raise AttributeError(
                f"Error inferring anharmonicity for channel {name}: {self.f_12=} is not a number"
            )
        return self.f_12 - self.f_01

    @property
    def thermalization_time(self):
        """Passive decay time [ns] for a single photon: ``thermalization_time_factor × T1``."""
        if self.T1 is not None:
            return int(self.thermalization_time_factor * self.T1 * 1e9 / 4) * 4
        else:
            return int(self.thermalization_time_factor * 10e-6 * 1e9 / 4) * 4

    def thermalization_time_for_fock(self, fock_n: int = 1) -> int:
        """Passive decay time [ns] to empty |fock_n⟩ as well as ``thermalization_time``
        empties |1⟩.

        Photons are independent in a linear lossy cavity, so |n⟩ evolves into a binomial
        over photon number and

            P(vacuum at t) = (1 - e^{-t/T1})^n

        The |n⟩ level itself empties n times faster (T1_n = T1/n), but that is not what
        gates the reset: what is left behind is the cascade's last photon, which decays
        at the bare rate.  So the residual *non-vacuum* population after the single-photon
        wait is ~n times larger, and clearing |n⟩ to the same residual needs

            t_n = -T1 · ln(1 - (1 - e^{-factor})^{1/n})   ≈   (factor + ln n) · T1

        which is only logarithmically more time: +0.69 T1 for n=2, +1.1 T1 for n=3.
        Getting this wrong is quiet — the leftover photon simply joins the next shot.

        Args:
            fock_n: Highest photon number the wait has to clear.  1 (the default)
                reproduces ``thermalization_time`` exactly, so existing callers are
                unaffected.

        Returns:
            The wait in ns, rounded down to a multiple of 4 (one QUA clock cycle).
        """
        n = int(fock_n) if fock_n else 1
        if n <= 1:
            return self.thermalization_time

        T1 = self.T1 if self.T1 is not None else 10e-6
        factor = float(self.thermalization_time_factor)
        residual = math.exp(-factor)  # non-vacuum population left for a single photon
        # Solve (1 - e^{-x})^n = 1 - residual for x, in units of T1.
        survivor = 1.0 - (1.0 - residual) ** (1.0 / n)
        if not (0.0 < survivor < 1.0):  # pathological factor; fall back to the estimate
            x = factor + math.log(n)
        else:
            x = -math.log(survivor)
        return int(x * T1 * 1e9 / 4) * 4

    def displacement(
        self,
        amplitude=None,
        alpha_re=None,
        alpha_im=None,
        length: Optional[int] = None,
    ) -> None:
        """Play a displacement pulse on the cavity drive.

        Args:
            amplitude: Real amplitude scale factor (Python ``float`` or QUA ``fixed``).
                Used for simple displacements; ignored when *alpha_re* or *alpha_im*
                is given.
            alpha_re: In-phase (I) component for complex displacement (Python float or
                QUA fixed variable).
            alpha_im: Quadrature (Q) component paired with *alpha_re*.
            length: Optional pulse duration override in QUA clock cycles (4 ns each).

        Examples::

            # Simple real displacement (D-SNAP step):
            cavity_mode.displacement(amplitude=amp_scale)

            # Complex displacement (Wigner probe, a_re/a_im are QUA variables):
            cavity_mode.displacement(alpha_re=a_re, alpha_im=a_im)
        """
        _play_displacement(self.cavity_mode_drive, amplitude, alpha_re, alpha_im, length)

    def set_gate_shape(self, gate_shape: str) -> None:
        """Set the shape fo the single qubit gates defined as ["x180", "x90" "-x90", "y180", "y90", "-y90"]"""
        for gate in ["x180", "x90", "-x90", "y180", "y90", "-y90"]:
            if f"{gate}_{gate_shape}" in self.xy.operations:
                self.xy.operations[gate] = f"#./{gate}_{gate_shape}"
            else:
                raise AttributeError(
                    f"The gate '{gate}_{gate_shape}' is not part of the existing operations for {self.xy.name} --> {self.xy.operations.keys()}."
                )

    #: Reset-type strings renamed in Nov 2026.  The old names encoded chronology
    #: ("v2") rather than mechanism, which invited the reading that v2 supersedes v1 —
    #: it does not, they are different trade-offs.  The old strings are still accepted
    #: so that runs saved under them keep loading; they log a deprecation notice.
    _RESET_TYPE_ALIASES = {
        "active_sideband": "sideband_cooling",
        "active_sideband_v2": "sideband_cooling_gef",
    }

    def reset(
        self,
        reset_type: Literal[
            "thermal",
            "sideband_cooling",
            "sideband_cooling_gef",
            "sideband_feedforward",
            "q_switch",
            # deprecated aliases, kept so saved runs still load
            "active_sideband",
            "active_sideband_v2",
        ] = "thermal",
        simulate: bool = False,
        log_callable: Optional[Callable] = None,
        **kwargs,
    ):
        """
        Reset the cavity mode with the specified method.

        The protocols differ in **how the photon is removed**, which is the axis that
        matters; how the transmon is returned to |g⟩ is a parameter of each, not a
        property of it.

        ==========================  =================================================
        ``reset_type``              mechanism
        ==========================  =================================================
        ``"thermal"``               passive cavity decay — wait
                                    ``thermalization_time_factor × T1``.
        ``"sideband_cooling"``      driven dissipation: hold the sideband drive on each
                                    rung for many transmon |f⟩ lifetimes, so the
                                    transmon's f→e decay makes photon removal
                                    irreversible.  Needs ``sideband_cooling_time``.
        ``"sideband_cooling_gef"``  the same dissipative hold, followed by blind
                                    sideband π retries with measurement-based transmon
                                    recycling between them.
        ``"sideband_feedforward"``  coherent swap plus a GEF **herald**: play the
                                    sideband π, read the transmon, and retry only when
                                    the readout says the photon did not leave.  No
                                    dissipative hold, so it needs the π length rather
                                    than ``sideband_cooling_time``.
        ``"q_switch"``              pump the photons into the lossy readout resonator.
                                    Faster than sideband cooling and independent of the
                                    transmon's state, at the cost of a dedicated pump
                                    line.
        ==========================  =================================================

        Args:
            reset_type: One of the names above.  ``"active_sideband"`` and
                ``"active_sideband_v2"`` are deprecated aliases for
                ``"sideband_cooling"`` and ``"sideband_cooling_gef"``.
            simulate: When ``True`` the reset is skipped so the simulation runs faster.
            log_callable: Called with a warning string when the reset is skipped in
                simulation mode, or when a deprecated alias is used.  Defaults to the
                module logger.
            **kwargs: Forwarded verbatim to the selected reset method.
        """
        warn = log_callable if log_callable is not None else getLogger(__name__).warning

        if reset_type in self._RESET_TYPE_ALIASES:
            new_name = self._RESET_TYPE_ALIASES[reset_type]
            warn(
                f"cavity reset_type {reset_type!r} is deprecated; use {new_name!r}. "
                "The old name still works and will keep working for saved runs."
            )
            reset_type = new_name

        if not simulate:
            if reset_type == "thermal":
                # Every call site already passes fock_n for the active protocols; the
                # thermal wait used to drop it and always clear a single photon, which
                # silently under-waited whenever the sequence left |n>1⟩ behind.
                self.reset_cavity_thermal(fock_n=kwargs.get("fock_n", 1))
            elif reset_type == "sideband_cooling":
                self.reset_cavity_sideband_cooling(log_callable=log_callable, **kwargs)
            elif reset_type == "sideband_cooling_gef":
                self.reset_cavity_sideband_cooling_gef(log_callable=log_callable, **kwargs)
            elif reset_type == "sideband_feedforward":
                self.reset_cavity_sideband_feedforward(log_callable=log_callable, **kwargs)
            elif reset_type == "q_switch":
                self.reset_cavity_q_switch(log_callable=log_callable, **kwargs)
            else:
                raise ValueError(
                    f"Unknown cavity reset_type {reset_type!r}. Expected one of "
                    "'thermal', 'sideband_cooling', 'sideband_cooling_gef', "
                    "'sideband_feedforward', 'q_switch'."
                )
        else:
            if log_callable is None:
                log_callable = getLogger(__name__).warning
            log_callable(
                "For simulating the QUA program, the cavity mode reset has been skipped."
            )

    def reset_cavity_thermal(self, fock_n: int = 1):
        """Wait for the cavity to decay to vacuum from |fock_n⟩.

        ``fock_n`` is the highest photon number the wait has to clear; see
        :meth:`thermalization_time_for_fock`.  The default of 1 gives exactly
        ``thermalization_time_factor * T1``, as before.
        """
        self.wait(self.thermalization_time_for_fock(fock_n) // 4)
        # The wait above advances the cavity's own channels only.  Without this the
        # qubit and resonator lines run straight through what is supposed to be a
        # cavity reset, and the caller's next pulse lands before the cavity is empty.
        align()

    def reset_cavity_q_switch(
        self,
        pair,
        qubit=None,
        reset_duration_ns: Optional[int] = None,
        amplitude_scale=None,
        settle_time_ns: Optional[int] = None,
        log_callable: Optional[Callable] = None,
    ):
        """Drain the cavity by switching its Q with the readout-assisted reset pump.

        A pump on ``pair.q_switch_drive`` turns on a beam-splitter coupling between this
        mode and the lossy readout resonator, so the mode decays at the engineered rate
        ``Gamma_qs = 4 g_bs^2 / kappa`` for as long as the pump is on.  The photons leave
        through the resonator's output line.

        Two properties make this the preferable pre-reset once it is calibrated:

        * it is **state-agnostic** — unlike sideband cooling it does not walk a ladder
          rung by rung, so one pulse drains an arbitrary photon distribution and the
          duration does not scale with the highest occupied level;
        * it leaves the **transmon alone** — nothing is routed through |f>, so there is
          no f→e→g cascade to wait out and no need for a GEF reset afterwards.

        The pump does leave the readout resonator ringing, so a settle wait is applied
        before returning unless ``settle_time_ns=0`` is passed explicitly.

        Args:
            pair: The ``CavityTransmonPair`` carrying ``q_switch_drive`` and the
                ``q_switch`` calibration.  Required, because the pump lives on the pair
                rather than on the mode.
            qubit: The coupled transmon, used only to read
                ``qubit.resonator.depletion_time`` for the default settle wait.  The pair
                stores ``qubit_name`` rather than the object, so pass it when the default
                should follow the resonator; omit it to accept the 1 µs fallback.
            reset_duration_ns: Flat-top duration [ns].  ``None`` uses the calibrated
                ``pair.q_switch.reset_time`` from node 30 and raises when that is unset.
            amplitude_scale: Pump ``amplitude_scale``.  ``None`` uses the calibrated
                ``pair.q_switch.amplitude_scale`` from node 29.
            settle_time_ns: Wait [ns] after the pump, for the readout resonator to ring
                down before anything is measured.  ``None`` uses the resonator's
                ``depletion_time`` when reachable, else 1 µs.  Pass 0 to skip.
            log_callable: Where to send the "no Q-switch wired" message.  Defaults to
                this module's logger at warning level.

        Raises:
            ValueError: When ``reset_duration_ns`` is omitted and node 30 has not run.
        """
        if pair is None or not getattr(pair, "has_q_switch", False):
            log = log_callable if log_callable is not None else getLogger(__name__).warning
            log(
                "reset_type='q_switch' requested but no calibrated Q-switch pump is "
                "available on this pair; falling back to a thermal reset. Wire a "
                "'q_switch' line and run nodes 28-30."
            )
            self.reset_cavity_thermal()
            return

        duration_clk = pair.resolve_q_switch_duration_clk(reset_duration_ns)

        align()
        pair.q_switch_drive.update_frequency(pair.q_switch_target_if())
        pair.play_q_switch_flattop(
            flat_top_duration_clk=duration_clk,
            amplitude_scale=amplitude_scale,
        )
        align()

        if settle_time_ns is None:
            # The pump dumps the photons into the resonator; measuring before it has
            # rung down reads the dump rather than the cavity.
            # depletion_time is the calibrated time for this resonator to empty, so it is
            # the right scale; the ring-down is exponential, so a large multiple buys
            # little and costs dead time in every shot.
            resonator = getattr(qubit, "resonator", None) if qubit is not None else None
            depletion_time = getattr(resonator, "depletion_time", None) if resonator is not None else None
            settle_time_ns = int(depletion_time) if depletion_time else 1000

        if settle_time_ns:
            wait(max(int(settle_time_ns) // 4, 4), pair.q_switch_drive.name)
            align()

    def reset_cavity_sideband_cooling(
        self,
        sideband_drive,
        qubit_thermalization_time: int,
        f0g1_pi_pulse_name: str = "sideband_square",
        fock_n: int = 1,
        sideband_pulse_duration_ns: int = None,
        amplitude_scale=None,
        chi_hz: float = None,
        pair=None,
        qubit=None,
        qubit_reset: Literal["thermal", "active_gef"] = "thermal",
        # Accepted for call-site symmetry with sideband_feedforward, which every node
        # passes unconditionally.  Unused here: this protocol does not retry.
        max_attempts: int = None,
        log_callable: Optional[Callable] = None,
    ):
        """
        Actively cool the cavity mode to vacuum using sideband π-pulses.

        The protocol removes photons one at a time, starting from Fock state |fock_n⟩
        down to vacuum:

          For n = fock_n, fock_n-1, …, 1:
            1. Update the sideband drive IF to target the photon-number-resolved
               |n, g⟩ ↔ |n-1, f⟩ transition (i.e. the f{n-1}g{n} transition).
               When ``pair`` is supplied, the calibrated RF frequency from
               ``pair.transitions["f{n-1}g{n}"].RF_frequency`` is used.
               Otherwise falls back to ``IF_base - (n-1) × |chi_hz|``.
            2. Play the sideband π-pulse  →  maps |n, g⟩ → |n-1, f⟩.
               When ``pair`` is supplied and the sideband drive has
               ``"sideband_ramp_up"`` / ``"sideband_ramp_down"`` operations,
               the flat-top structure is used: ramp_up + flat_top + ramp_down.
               If ``sideband_pulse_duration_ns`` is set it overrides the flat-top
               duration (use a long value to ensure photon decoherence).
            3. Wait ``2 × qubit_thermalization_time`` for the transmon to relax
               |f⟩ → |e⟩ → |g⟩, taking the cavity from |n-1, f⟩ to |n-1, g⟩.

        After the loop the sideband drive IF is restored to its original value.

        Args:
            sideband_drive: The sideband drive channel — typically
                ``pair.sideband_drive``.
            qubit_thermalization_time: Time (ns) for a single qubit decay step.
                Pass ``qubit.thermalization_time``.  Waits
                ``2 × qubit_thermalization_time`` per step.
            f0g1_pi_pulse_name: Fallback pulse name (flat-top middle segment) when
                per-level operations are absent.  Default is ``"sideband_square"``.
            fock_n: Starting photon number.  Default is 1.
            sideband_pulse_duration_ns: Override the flat-top duration [ns] for every
                cooling step.  When ``None`` the duration is resolved per rung by
                :meth:`~quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair.CavityTransmonPair.resolve_cooling_flat_top_clk`:
                the rung's own calibrated ``sideband_cooling_time`` (t95 from node 12),
                else the f0g1 value as a surrogate, else ``pi_flat_top_length_ns`` with
                a warning, else the pulse's own length.  Must be a multiple of 4 ns.
            amplitude_scale: Scale applied uniformly to ramp_up + flat_top + ramp_down.
                ``None`` (the default) uses the calibrated amplitude unchanged, so every
                existing caller is unaffected.

                Turning this DOWN is the lever that makes this reset usable.  Measured on
                q1/alice: the tone at full amplitude drives an *empty* cavity back out of
                vacuum, so draining and refilling reach a steady state well short of
                vacuum.  Lowering the scale suppresses the refill faster than it slows the
                cooling, and the steady-state vacuum population improves monotonically::

                    scale   steady-state P(vacuum)   refill depth   hold for best P(vac)
                    1.00            0.29                0.46              75 us
                    0.60            0.38                0.30              75 us
                    0.35            0.53                0.23             300 us
                    0.20            0.70                0.02             600 us

                (raw probe units, ceiling ~0.75; "refill depth" is how far an initially
                empty cavity falls over the sweep.)  At 0.20 the refill is gone within
                error.  Cooling slows roughly as the square of the scale, so the hold has
                to grow to match -- still far below the ~76 ms thermal wait on this cavity.
            chi_hz: Per-photon qubit frequency shift [Hz] (``pair.chi``).
                Used only as fallback when ``pair`` is not supplied or calibrated
                frequencies are unavailable.  Stored negative for typical
                transmon-cavity systems.
            pair: ``CavityTransmonPair`` instance.  When provided, calibrated
                sideband RF frequencies (``pair.transitions["f{k}g{k+1}"].RF_frequency``)
                and π-pulse lengths (``pair.transitions[...].pi_flat_top_length_ns``)
                are used, and the flat-top pulse structure is applied automatically
                when the ramp operations are present.
            qubit: The transmon this cavity mode is coupled to.  Required when
                ``qubit_reset="active_gef"``.  Every barrier here is a program-wide
                ``align()``, so the transmon's lines are held across the relaxation
                wait whether or not it is passed; in a multiplexed program that also
                synchronises unrelated qubits, which is the deliberate trade for not
                letting an unnamed element emit during the cooling drive.
            qubit_reset: How to return the transmon to |g⟩ after each rung's cooling
                pulse.  ``"thermal"`` waits ``2 × qubit_thermalization_time``;
                ``"active_gef"`` calls ``qubit.reset_qubit_active_gef()`` instead and
                needs ``qubit``.  The latter is roughly an order of magnitude faster,
                but on any rung except the last it reads the transmon out while photons
                remain in the cavity, where vacuum-calibrated ``gef_centers``
                misclassify.  Clean at ``fock_n = 1``; above that prefer ``"thermal"``
                unless photon-number-dependent readout calibration exists.
            log_callable: Where to send the cooling-duration fallback warnings (e.g.
                ``node.log``).  Defaults to the ``cavity_transmon_pair`` module logger.
        """
        if qubit_reset not in ("thermal", "active_gef"):
            raise ValueError(
                f"Unknown qubit_reset={qubit_reset!r}; expected 'thermal' or 'active_gef'."
            )
        if qubit_reset == "active_gef" and qubit is None:
            raise ValueError(
                "qubit_reset='active_gef' needs the `qubit` argument, since the "
                "measurement-based reset runs on the transmon's own xy and resonator "
                "elements. Pass qubit=<transmon>, or use qubit_reset='thermal'."
            )

        base_if = int(sideband_drive.intermediate_frequency)
        use_ramps = (
            "sideband_ramp_up" in sideband_drive.operations
            and "sideband_ramp_down" in sideband_drive.operations
        )

        # Every barrier in this method is a program-wide align().  An element-restricted
        # align only holds the elements it names, so anything left off the list keeps its
        # own timeline and can emit while the cooling drive is still playing -- and the
        # longer the drive, the wider that window.  On this system the sideband and the
        # SNAP/number-resolved elements share physical output ports, so a stray emission
        # is not merely mistimed, it lands on the same port.  Naming the elements saved
        # nothing worth that risk, so the method no longer tries.

        # Fallback chi step (positive) used when pair.transitions are unavailable
        chi_step = int(-chi_hz) if chi_hz is not None else 0

        for n in range(fock_n, 0, -1):
            # f{k}g{k+1} with k = n-1 is the transition that removes the nth photon:
            # |g, n⟩ ↔ |f, n-1⟩
            k = n - 1
            tr_key = f"f{k}g{k+1}"
            op_name = tr_key + "_pi"

            # Don't let the cooling pulse overlap whatever the caller was doing — a
            # readout still ringing down on the resonator, for instance.
            align()

            # -- Resolve target IF ---------------------------------------------
            target_if = base_if
            if pair is not None:
                tr = pair.transitions.get(tr_key)
                if tr is not None and tr.RF_frequency is not None:
                    target_if = base_if + int(float(tr.RF_frequency) - float(sideband_drive.RF_frequency))
            if target_if == base_if and chi_step != 0:
                # chi-linear approximation: sideband IF shifts by chi_step per photon
                target_if = base_if - k * chi_step

            # Emitted unconditionally. Comparing target_if against base_if was wrong:
            # the element may still be parked on the *previous* rung's frequency. On a
            # top-down sweep with fock_n > 1 the final rung (k = 0) usually resolves to
            # target_if == base_if, which skipped the update and left the drive sitting
            # on rung k = 1 - ~896 kHz off, i.e. not cooling that rung at all.
            update_frequency(sideband_drive.name, target_if)

            # -- Resolve pulse operation name -----------------------------------
            play_name = op_name if op_name in sideband_drive.operations else f0g1_pi_pulse_name

            # -- Resolve flat-top duration --------------------------------------
            # Cooling needs the long driven-dissipation duration, not a pi length.
            # resolve_cooling_flat_top_clk walks the
            #   override -> per-rung t95 -> f0g1 t95 -> pi length -> None
            # chain and warns once when it has to settle for a gate duration.
            if pair is not None:
                flat_top_clk = pair.resolve_cooling_flat_top_clk(
                    k,
                    override_ns=sideband_pulse_duration_ns,
                    log_callable=log_callable,
                )
            else:
                flat_top_clk = (
                    sideband_pulse_duration_ns // 4
                    if sideband_pulse_duration_ns is not None
                    else None
                )

            # -- Play sideband pulse --------------------------------------------
            # "How hard" is resolved per rung exactly as "how long" is just above: an
            # explicit argument wins, else the rung's stored
            # sideband_cooling_amplitude_scale, else None (the calibrated amplitude).
            # The stored duration is only valid at the stored amplitude, so the two must
            # be resolved together or not at all.
            if pair is not None:
                amp_k = pair.resolve_cooling_amplitude_scale(k, override=amplitude_scale)
            else:
                amp_k = amplitude_scale

            if pair is not None and use_ramps:
                pair.play_sideband_flattop(
                    flat_top_duration_clk=flat_top_clk,
                    amplitude_scale=amp_k,
                )
            elif use_ramps:
                sideband_drive.play("sideband_ramp_up", amplitude_scale=amp_k)
                if flat_top_clk is not None:
                    sideband_drive.play(
                        play_name, amplitude_scale=amp_k, duration=flat_top_clk
                    )
                else:
                    sideband_drive.play(play_name, amplitude_scale=amp_k)
                sideband_drive.play("sideband_ramp_down", amplitude_scale=amp_k)
            else:
                if flat_top_clk is not None:
                    sideband_drive.play(
                        play_name, amplitude_scale=amp_k, duration=flat_top_clk
                    )
                else:
                    sideband_drive.play(play_name, amplitude_scale=amp_k)

            # -- Return the transmon to |g⟩ before the next rung -----------------
            if qubit_reset == "active_gef":
                # Measurement-based: a few GEF readouts (~200 µs) instead of two
                # transmon lifetimes of passive waiting.  `qubit` is guaranteed
                # non-None here by the check at the top.
                align()
                qubit.reset_qubit_active_gef()
                align()
            else:
                # Wait for the transmon to relax |f⟩ → |e⟩ → |g⟩ (two decay steps)
                wait(2 * qubit_thermalization_time // 4, sideband_drive.name)

                # The wait above advances the sideband element only.  This align is
                # what makes it a real dead time for every other line too, so the
                # caller's next operation cannot begin while the transmon is still
                # excited.
                align()

        # Restore the original IF
        update_frequency(sideband_drive.name, base_if)

    def reset_cavity_sideband_cooling_gef(
        self,
        sideband_drive,
        qubit,
        qubit_thermalization_time: int,
        f0g1_pi_pulse_name: str = "sideband_square",
        fock_n: int = 1,
        sideband_pulse_duration_ns: int = None,
        amplitude_scale=None,
        chi_hz: float = None,
        pair=None,
        n_repeats: int = 1,
        # Accepted for call-site symmetry with sideband_feedforward.  Unused here:
        # this protocol retries blindly n_repeats times rather than on a herald.
        max_attempts: int = None,
        log_callable: Optional[Callable] = None,
    ):
        """
        Actively cool the cavity mode to vacuum using a long sideband pulse followed by
        repeated (GEF active reset → calibrated f0g1 π → GEF active reset) cycles.

        Protocol per Fock level n = fock_n, …, 1  (transition f{k}g{k+1}, k = n-1):
          1. Update sideband drive IF to the photon-number-resolved transition.
          2. Play a long sideband pulse (uses this rung's sideband_cooling_time / t95 from
             node 12 when available, otherwise sideband_pulse_duration_ns or the fallbacks
             in CavityTransmonPair.resolve_cooling_flat_top_clk).
          3. Repeat n_repeats times:
               align all elements
               qubit.reset_qubit_active_gef()   # ensures |g⟩ before π
               align all elements
               play calibrated f0g1 π-pulse      # |g,n⟩ → |f,n-1⟩
               align all elements
               qubit.reset_qubit_active_gef()   # relaxes |f⟩ → |g⟩ actively
               align all elements
        After the loop the sideband drive IF is restored.

        Args:
            sideband_drive: The sideband drive channel (typically pair.sideband_drive).
            qubit: The transmon Qubit object; must expose reset_qubit_active_gef().
            qubit_thermalization_time: Qubit T1-based wait [ns] — kept for API symmetry
                with reset_cavity_sideband_cooling; not used for passive waits here.
            f0g1_pi_pulse_name: Fallback flat-top pulse name when per-level ops are absent.
            fock_n: Starting photon number. Default is 1.
            sideband_pulse_duration_ns: Override for the long sideband pulse flat-top [ns].
                When None the duration is resolved per rung by
                CavityTransmonPair.resolve_cooling_flat_top_clk: this rung's
                sideband_cooling_time → the f0g1 value → pi_flat_top_length_ns (with a
                warning) → the pulse's own length. Must be a multiple of 4 ns.
            chi_hz: Per-photon qubit frequency shift [Hz]. Used as fallback when pair
                transitions lack calibrated RF frequencies.
            pair: CavityTransmonPair instance. When provided, calibrated RF frequencies and
                π-pulse lengths from pair.transitions are used.
            n_repeats: Number of (GEF reset → π → GEF reset) cycles per Fock level.
            log_callable: Where to send the cooling-duration fallback warnings (e.g.
                ``node.log``).  Defaults to the ``cavity_transmon_pair`` module logger.
        """
        base_if = int(sideband_drive.intermediate_frequency)
        use_ramps = (
            "sideband_ramp_up" in sideband_drive.operations
            and "sideband_ramp_down" in sideband_drive.operations
        )

        chi_step = int(-chi_hz) if chi_hz is not None else 0

        # Program-wide barriers throughout, for the reason given in
        # reset_cavity_sideband_cooling: an element left off a restricted align keeps
        # its own timeline and can emit while the long cooling pulse is still playing.

        for n in range(fock_n, 0, -1):
            k = n - 1
            tr_key = f"f{k}g{k+1}"
            op_name = tr_key + "_pi"

            # Don't let this rung's pulse overlap whatever came before it.  The loop
            # body ends aligned, but the first rung inherits the caller's timeline.
            align()

            # -- Resolve target IF ------------------------------------------------
            target_if = base_if
            if pair is not None:
                tr = pair.transitions.get(tr_key)
                if tr is not None and tr.RF_frequency is not None:
                    target_if = base_if + int(
                        float(tr.RF_frequency) - float(sideband_drive.RF_frequency)
                    )
            if target_if == base_if and chi_step != 0:
                target_if = base_if - k * chi_step

            # Unconditional, for the same reason as in reset_cavity_sideband_cooling:
            # a target equal to base_if does not mean the element is already there.
            update_frequency(sideband_drive.name, target_if)

            # -- Resolve operation name -------------------------------------------
            play_name = (
                op_name if op_name in sideband_drive.operations else f0g1_pi_pulse_name
            )

            # -- Resolve long-pulse flat-top (clock cycles) -----------------------
            # Same cooling-duration fallback chain as reset_cavity_sideband_cooling;
            # see CavityTransmonPair.resolve_cooling_flat_top_clk.
            if pair is not None:
                long_flat_top_clk = pair.resolve_cooling_flat_top_clk(
                    k,
                    override_ns=sideband_pulse_duration_ns,
                    log_callable=log_callable,
                )
            else:
                long_flat_top_clk = (
                    sideband_pulse_duration_ns // 4
                    if sideband_pulse_duration_ns is not None
                    else None
                )

            # -- Resolve precise π flat-top (clock cycles) ------------------------
            pi_flat_top_clk = None
            if pair is not None:
                tr = pair.transitions.get(tr_key)
                if tr is not None and tr.pi_flat_top_length_ns is not None:
                    pi_flat_top_clk = tr.pi_flat_top_length_ns // 4

            # -- Play long sideband pulse -----------------------------------------
            # The amplitude scale applies to THIS dissipative hold only.  The pi pulses
            # further down are coherent gates calibrated at the full amplitude, so
            # scaling them would simply stop them being pi pulses.
            if pair is not None:
                amp_k = pair.resolve_cooling_amplitude_scale(k, override=amplitude_scale)
            else:
                amp_k = amplitude_scale

            if pair is not None and use_ramps:
                pair.play_sideband_flattop(
                    flat_top_duration_clk=long_flat_top_clk,
                    amplitude_scale=amp_k,
                )
            elif use_ramps:
                sideband_drive.play("sideband_ramp_up", amplitude_scale=amp_k)
                if long_flat_top_clk is not None:
                    sideband_drive.play(
                        play_name, amplitude_scale=amp_k, duration=long_flat_top_clk
                    )
                else:
                    sideband_drive.play(play_name, amplitude_scale=amp_k)
                sideband_drive.play("sideband_ramp_down", amplitude_scale=amp_k)
            else:
                if long_flat_top_clk is not None:
                    sideband_drive.play(
                        play_name, amplitude_scale=amp_k, duration=long_flat_top_clk
                    )
                else:
                    sideband_drive.play(play_name, amplitude_scale=amp_k)

            # -- One GEF reset, then n_repeats × (π → GEF reset) ------------------
            # The long pulse above leaves the transmon in |e⟩ (decayed out of |f⟩), so
            # one reset is needed before the first π. Every loop iteration then ends
            # with the transmon in |g⟩, so a leading reset inside the loop would only
            # re-measure |g⟩ twice and exit - hence it is hoisted out. n_repeats + 1
            # resets instead of 2 × n_repeats, identical behaviour.
            align()
            qubit.reset_qubit_active_gef()
            align()
            for _ in range(n_repeats):
                if pair is not None and use_ramps:
                    pair.play_sideband_flattop(flat_top_duration_clk=pi_flat_top_clk)
                elif use_ramps:
                    sideband_drive.play("sideband_ramp_up")
                    if pi_flat_top_clk is not None:
                        sideband_drive.play(play_name, duration=pi_flat_top_clk)
                    else:
                        sideband_drive.play(play_name)
                    sideband_drive.play("sideband_ramp_down")
                else:
                    if pi_flat_top_clk is not None:
                        sideband_drive.play(play_name, duration=pi_flat_top_clk)
                    else:
                        sideband_drive.play(play_name)
                align()
                qubit.reset_qubit_active_gef()
                align()

        # Restore original IF
        update_frequency(sideband_drive.name, base_if)

    def reset_cavity_sideband_feedforward(
        self,
        sideband_drive,
        qubit,
        pair,
        fock_n: int = 1,
        max_attempts: int = 3,
        pi_duration_override_ns: int = None,
        final_qubit_reset: Literal["none", "active_gef", "thermal"] = "active_gef",
        save_attempts: Optional[StreamType] = None,
        save_success: Optional[StreamType] = None,
        # Accepted for call-site symmetry with the cooling variants, which every node
        # passes unconditionally.  Not used here: this protocol is coherent, so there
        # is no dissipative hold to size and no chi extrapolation to fall back on.
        qubit_thermalization_time: int = None,
        sideband_pulse_duration_ns: int = None,
        chi_hz: float = None,
        f0g1_pi_pulse_name: str = None,
        log_callable: Optional[Callable] = None,
    ):
        """
        Empty the cavity with a **heralded** sideband swap — the inverse of the
        measurement-feedforward Fock preparation in
        :meth:`~quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair.CavityTransmonPair.fock_prep_qua_sfp`.

        Unlike the two cooling variants this is a *coherent* protocol: it plays the
        calibrated sideband π, measures the transmon in the g/e/f basis, and uses that
        outcome to decide whether the photon actually left.  There is no long
        dissipative hold, so it needs ``pi_flat_top_length_ns`` and **not**
        ``sideband_cooling_time``.

        Per rung n = fock_n … 1 (transition ``f{k}g{k+1}``, k = n-1), repeat up to
        ``max_attempts`` times until the herald reports success:

          1. Play the sideband π:  |g,n⟩ → |f,n-1⟩.
          2. Read the transmon with ``readout_state_gef`` (0 = |g⟩, 1 = |e⟩, 2 = |f⟩).
          3. Branch on the outcome:

             * **|f⟩** — the swap fired, so the photon is out of the cavity.  Clear the
               transmon with ``EF_x180`` then ``x180`` at the Fock-(n-1) frequencies
               (two pulses, ~100 ns, rather than another ~120 µs GEF reset — the state
               is already known) and move to the next rung.
             * **|g⟩** — the swap did not fire and the photon is still in the cavity.
               The transmon is already where it needs to be, so retry immediately.
             * **|e⟩** — ambiguous: the transmon may have decayed out of |f⟩ (photon
               gone) or been thermally excited (photon still there).  Treated as a
               failure and retried, which is the safe choice — a wasted attempt costs
               one readout, whereas a false success leaves a photon behind.  The
               repair pulse is the fast broadband ``x180``, whose ~19 MHz bandwidth is
               far wider than chi, so it flips the transmon whatever the photon number.

        The branch table is :meth:`...fock_prep_qua_sfp`'s with |g⟩ and |f⟩ swapped,
        as you would expect from driving the same two-photon swap in reverse.

        .. warning::
           On every rung except the last, the herald reads the transmon out while
           ``n-1`` photons remain in the cavity, where readout discriminators
           calibrated in vacuum (``resonator.gef_centers``) misclassify.  A misread
           here is worse than a blind retry: it can report a success that did not
           happen.  At ``fock_n = 1`` the herald always fires with the cavity already
           empty and this does not arise.  Above that, either supply
           photon-number-dependent readout calibration or prefer ``sideband_cooling``.

        Args:
            sideband_drive: The sideband drive channel (typically ``pair.sideband_drive``).
            qubit: The transmon.  Required — the herald runs on its xy and resonator.
            pair: ``CavityTransmonPair``, for the per-rung frequencies, π lengths and
                the Fock-resolved qubit frequencies.  Required.
            fock_n: Highest photon number to remove.  Default 1.
            max_attempts: Attempts per rung before giving up and moving on.  Default 3.
                Each attempt costs roughly one GEF readout (~60 µs) plus the π.
            pi_duration_override_ns: Override the sideband π flat-top [ns] on every
                rung.  When ``None`` each rung uses its calibrated
                ``pi_flat_top_length_ns``.  Must be a multiple of 4 ns.
            final_qubit_reset: What to do once the ladder is done — ``"active_gef"``
                (one measurement-based reset, the default, cheap insurance against a
                failed two-pulse clear), ``"thermal"`` (wait two decay steps), or
                ``"none"``.
            save_attempts: Optional stream; receives the attempt count for each rung.
                The distribution is a direct read on sideband π fidelity.
            save_success: Optional stream; receives 1 if that rung's herald ever
                reported the photon removed, else 0.  A per-shot flag you can
                post-select on.
            log_callable: Where to send warnings.  Defaults to the module logger.
        """
        warn = log_callable if log_callable is not None else getLogger(__name__).warning

        if qubit is None or pair is None:
            raise ValueError(
                "reset_cavity_sideband_feedforward needs both `qubit` and `pair`: the "
                "herald runs on the transmon, and the per-rung frequencies and pi "
                "lengths come from the pair."
            )
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}.")
        if sideband_pulse_duration_ns is not None:
            warn(
                "sideband_pulse_duration_ns is ignored by sideband_feedforward: it "
                "sizes the dissipative hold of the cooling variants, and this protocol "
                "has none. Use pi_duration_override_ns to override the sideband pi."
            )
        if final_qubit_reset not in ("none", "active_gef", "thermal"):
            raise ValueError(
                f"Unknown final_qubit_reset={final_qubit_reset!r}; expected 'none', "
                "'active_gef' or 'thermal'."
            )

        base_if = int(sideband_drive.intermediate_frequency)
        nominal_ge_if = int(qubit.xy.intermediate_frequency)

        # Program-wide barriers throughout, for the reason given in
        # reset_cavity_sideband_cooling: an element left off a restricted align keeps
        # its own timeline and can emit while the sideband pulse is still playing.

        # Declared once and reused across rungs; QUA hoists these to the program top.
        state = declare(int)
        done = declare(int)
        attempts = declare(int)

        for n in range(fock_n, 0, -1):
            k = n - 1
            tr_key = f"f{k}g{k+1}"
            tr = pair.transitions.get(tr_key)

            # -- Per-rung static resolution (Python side) -------------------------
            target_if = base_if + int(
                float(pair.get_transition_rf(k)) - float(sideband_drive.RF_frequency)
            )

            if pi_duration_override_ns is not None:
                pi_clk = int(pi_duration_override_ns) // 4
            elif tr is not None and tr.pi_flat_top_length_ns:
                pi_clk = int(tr.pi_flat_top_length_ns) // 4
            else:
                pi_clk = None
                warn(
                    f"{tr_key} has no calibrated pi_flat_top_length_ns; the sideband "
                    "pulse will play at its own configured length, which is unlikely "
                    "to be a pi. Run the sideband time-Rabi node for this rung."
                )

            # The herald tells us the photon number, so the correction pulses can use
            # the Fock-resolved qubit frequencies for the branch that knows it.
            ge_if_k = pair.ge_if_at_fock(qubit, k)
            ef_if_k = pair.ef_if_at_fock(qubit, k)

            # -- Heralded retry loop ----------------------------------------------
            align()
            update_frequency(sideband_drive.name, target_if)
            assign(done, 0)
            assign(attempts, 0)

            with while_((done == 0) & (attempts < max_attempts)):
                # attempt the swap |g,n> -> |f,n-1>
                pair.play_sideband_flattop(flat_top_duration_clk=pi_clk)
                align()
                assign(attempts, attempts + 1)

                # herald
                qubit.readout_state_gef(state)
                align()

                with if_(state == 2):
                    # |f> : the photon left. Clear the transmon with known-state pulses.
                    qubit.xy.update_frequency(ef_if_k)
                    qubit.xy.play("EF_x180")
                    qubit.xy.update_frequency(ge_if_k)
                    qubit.xy.play("x180")
                    qubit.xy.update_frequency(nominal_ge_if)
                    assign(done, 1)
                with elif_(state == 1):
                    # |e> : ambiguous, repair and retry. x180 is broadband enough to
                    # flip regardless of how many photons are actually in the cavity.
                    qubit.xy.update_frequency(nominal_ge_if)
                    qubit.xy.play("x180")
                # state == 0 (|g>) : swap did not fire, transmon already correct.

                align()

            if save_attempts is not None:
                save(attempts, save_attempts)
            if save_success is not None:
                save(done, save_success)

        # Restore the original IF
        update_frequency(sideband_drive.name, base_if)

        if final_qubit_reset == "active_gef":
            align()
            qubit.reset_qubit_active_gef()
            align()
        elif final_qubit_reset == "thermal":
            qubit.xy.wait(2 * qubit.thermalization_time // 4)
            align()

    # ------------------------------------------------------------------
    # Deprecated method names, kept so notebooks and scripts keep working.
    # ------------------------------------------------------------------
    def reset_cavity_active_sideband(self, *args, **kwargs):
        """Deprecated alias for :meth:`reset_cavity_sideband_cooling`."""
        getLogger(__name__).warning(
            "reset_cavity_active_sideband is deprecated; use reset_cavity_sideband_cooling."
        )
        return self.reset_cavity_sideband_cooling(*args, **kwargs)

    def reset_cavity_active_sideband_v2(self, *args, **kwargs):
        """Deprecated alias for :meth:`reset_cavity_sideband_cooling_gef`."""
        getLogger(__name__).warning(
            "reset_cavity_active_sideband_v2 is deprecated; use "
            "reset_cavity_sideband_cooling_gef."
        )
        return self.reset_cavity_sideband_cooling_gef(*args, **kwargs)

    def wait(self, duration: int):
        """Wait for a given duration on all channels of the cavity mode.

        Long waits are rolled into a QUA loop by ``qualang_tools.macros.long_wait``
        rather than emitted as one instruction.  This is not about the hardware
        ceiling -- that is ``MAX_WAIT = 2**31 - 1`` clock cycles, i.e. 8.6 s, which a
        cavity thermalization never approaches.  It is about *compile* time: literal
        constants above ~1e6 inflate it badly, and a cavity reset is
        ``thermalization_time_factor x T1``, tens of ms, so millions of clock cycles
        every time.  That is the same effect that once pushed node 12 past the 60 s
        ``add_to_queue`` deadline.  ``long_wait`` leaves anything under its 1 ms
        threshold as a single ``wait``, and splits the rest exactly -- the loop plus
        remainder sum to ``duration`` with no truncation.

        A QUA variable is passed straight through, since ``long_wait`` requires a
        Python integer and cannot unroll something only known at runtime.

        Args:
            duration (int): The duration to wait for in unit of clock cycles (4ns).
        """
        channel_names = [channel.name for channel in self.channels.values()]
        if isinstance(duration, (int, np.integer)):
            long_wait(int(duration), *channel_names)
        else:
            wait(duration, *channel_names)
