import logging

from quam.components import pulses
from qualang_tools.units import unit
from quam_builder.architecture.superconducting.components.pulses import SineSqRampPulse
from quam_builder.architecture.superconducting.qubit import (
    FixedFrequencyTransmon,
    FluxTunableTransmon,
)
from quam_builder.architecture.superconducting.qubit_pair import (
    FixedFrequencyTransmonPair,
    FluxTunableTransmonPair,
)
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    DEFAULT_SNAP_LENGTH_NS,
    SNAP_GAUSSIAN_CHOP,
    QSwitchReset,
    snap_operation_name,
)
import numpy as np
from typing import Union

_logger = logging.getLogger(__name__)

# Class containing tools to help handling units and conversions.
u = unit(coerce_to_integer=True)


def add_DragGaussian_pulses(
    transmon: Union[FixedFrequencyTransmon, FluxTunableTransmon],
    amplitude: float,
    length: int,
    sigma: int,
    alpha: float,
    detuning: float,
    anharmonicity: float = None,
    subtracted: bool = True,
    digital_marker: str = None,
):
    """Adds a set of DragGaussian pulses to a transmon qubit and sets the gate shape as 'DragGaussian'.
    The function will create the 6 operations corresponding to the set of single qubit gates:
    ["x180_DragGaussian", "x90_DragGaussian", "-x90_DragGaussian", "y180_DragGaussian", "y90_DragGaussian", "-y90_DragGaussian"].

    The specified parameters are the parameters for x180 and will be propagated to the other gates, except for the
    amplitude which is halved for the "x90", "-x90", "y90" and "-y90" gates.

    Args:
        transmon (Union[FixedFrequencyTransmon, FluxTunableTransmon]): The transmon qubit to which the pulses will be added.
        amplitude (float): The amplitude of the pulses in Volts.
        length (int): The length of the pulses in ns. Must be above 16ns and a multiple of 4ns.
        sigma (int): The gaussian standard deviation.
        alpha (float): The alpha parameter (DRAG coefficient) for the DragGaussian pulses.
        detuning (float): The detuning frequency for the pulses in Hz.
        anharmonicity (float): The anharmonicity of the qubit in Hz. Defaults to None which means that the anharmonicity is set to `transmon.anharmonicity`.
        digital_marker (str, optional): The digital marker for the pulses. Defaults to None. Can be set to "ON".
        subtracted (bool): If true, returns a subtracted Gaussian, such that the first and last points will be at 0 volts.
            This reduces high-frequency components due to the initial and final points offset. Default is true.
    """
    if transmon.xy is not None:
        if anharmonicity is None:
            anharmonicity = f"#/qubits/{transmon.name}/anharmonicity"
        transmon.xy.operations["x180_DragGaussian"] = pulses.DragGaussianPulse(
            length=length,
            sigma=sigma,
            amplitude=amplitude,
            alpha=alpha,
            anharmonicity=anharmonicity,
            detuning=detuning,
            digital_marker=digital_marker,
            subtracted=subtracted,
            axis_angle=0,
        )
        transmon.xy.operations["x90_DragGaussian"] = pulses.DragGaussianPulse(
            length="#../x180_DragGaussian/length",
            sigma="#../x180_DragGaussian/sigma",
            amplitude=amplitude / 2,
            alpha="#../x180_DragGaussian/alpha",
            anharmonicity="#../x180_DragGaussian/anharmonicity",
            detuning="#../x180_DragGaussian/detuning",
            digital_marker="#../x180_DragGaussian/digital_marker",
            subtracted="#../x180_DragGaussian/subtracted",
            axis_angle=0,
        )
        transmon.xy.operations["-x90_DragGaussian"] = pulses.DragGaussianPulse(
            length="#../x180_DragGaussian/length",
            sigma="#../x180_DragGaussian/sigma",
            amplitude="#../x90_DragGaussian/amplitude",
            alpha="#../x180_DragGaussian/alpha",
            anharmonicity="#../x180_DragGaussian/anharmonicity",
            detuning="#../x180_DragGaussian/detuning",
            digital_marker="#../x180_DragGaussian/digital_marker",
            subtracted="#../x180_DragGaussian/subtracted",
            axis_angle=np.pi,
        )
        transmon.xy.operations["y180_DragGaussian"] = pulses.DragGaussianPulse(
            length="#../x180_DragGaussian/length",
            sigma="#../x180_DragGaussian/sigma",
            amplitude="#../x180_DragGaussian/amplitude",
            alpha="#../x180_DragGaussian/alpha",
            anharmonicity="#../x180_DragGaussian/anharmonicity",
            detuning="#../x180_DragGaussian/detuning",
            digital_marker="#../x180_DragGaussian/digital_marker",
            subtracted="#../x180_DragGaussian/subtracted",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["y90_DragGaussian"] = pulses.DragGaussianPulse(
            length="#../x180_DragGaussian/length",
            sigma="#../x180_DragGaussian/sigma",
            amplitude="#../x90_DragGaussian/amplitude",
            alpha="#../x90_DragGaussian/alpha",
            anharmonicity="#../x180_DragGaussian/anharmonicity",
            detuning="#../x90_DragGaussian/detuning",
            digital_marker="#../x180_DragGaussian/digital_marker",
            subtracted="#../x180_DragGaussian/subtracted",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["-y90_DragGaussian"] = pulses.DragGaussianPulse(
            length="#../x180_DragGaussian/length",
            sigma="#../x180_DragGaussian/sigma",
            amplitude="#../x90_DragGaussian/amplitude",
            alpha="#../x90_DragGaussian/alpha",
            anharmonicity="#../x180_DragGaussian/anharmonicity",
            detuning="#../x90_DragGaussian/detuning",
            digital_marker="#../x180_DragGaussian/digital_marker",
            subtracted="#../x180_DragGaussian/subtracted",
            axis_angle=-np.pi / 2,
        )
        transmon.set_gate_shape("DragGaussian")


def add_DragCosine_pulses(
    transmon: Union[FixedFrequencyTransmon, FluxTunableTransmon],
    amplitude: float,
    length: int,
    alpha: float,
    detuning: float,
    anharmonicity: float = None,
    digital_marker: str = None,
):
    """Adds a set of DragCosine pulses to a transmon qubit and sets the gate shape as 'DragCosine'.
    The function will create the 6 operations corresponding to the set of single qubit gates:
    ["x180_DragCosine", "x90_DragCosine", "-x90_DragCosine", "y180_DragCosine", "y90_DragCosine", "-y90_DragCosine"].

    The specified parameters are the parameters for x180 and will be propagated to the other gates, except for the
    amplitude which is halved for the "x90", "-x90", "y90" and "-y90" gates.

    Args:
        transmon (Union[FixedFrequencyTransmon, FluxTunableTransmon]): The transmon qubit to which the pulses will be added.
        amplitude (float): The amplitude of the pulses in Volts.
        length (int): The length of the pulses in ns. Must be above 16ns and a multiple of 4ns.
        alpha (float): The alpha parameter (DRAG coefficient) for the DragCosine pulses.
        detuning (float): The detuning frequency for the pulses in Hz.
        anharmonicity (float): The anharmonicity of the qubit in Hz. Defaults to None which means that the anharmonicity is set to `transmon.anharmonicity`.
        digital_marker (str, optional): The digital marker for the pulses. Defaults to None. Can be set to "ON".
    """
    if transmon.xy is not None:
        if anharmonicity is None:
            anharmonicity = f"#/qubits/{transmon.name}/anharmonicity"
        transmon.xy.operations["x180_DragCosine"] = pulses.DragCosinePulse(
            length=length,
            amplitude=amplitude,
            alpha=alpha,
            anharmonicity=anharmonicity,
            detuning=detuning,
            digital_marker=digital_marker,
            axis_angle=0,
        )
        transmon.xy.operations["x90_DragCosine"] = pulses.DragCosinePulse(
            length="#../x180_DragCosine/length",
            amplitude=amplitude / 2,
            alpha="#../x180_DragCosine/alpha",
            anharmonicity="#../x180_DragCosine/anharmonicity",
            detuning="#../x180_DragCosine/detuning",
            digital_marker="#../x180_DragCosine/digital_marker",
            axis_angle=0,
        )
        transmon.xy.operations["-x90_DragCosine"] = pulses.DragCosinePulse(
            length="#../x180_DragCosine/length",
            amplitude="#../x90_DragCosine/amplitude",
            alpha="#../x180_DragCosine/alpha",
            anharmonicity="#../x180_DragCosine/anharmonicity",
            detuning="#../x180_DragCosine/detuning",
            digital_marker="#../x180_DragCosine/digital_marker",
            axis_angle=np.pi,
        )
        transmon.xy.operations["y180_DragCosine"] = pulses.DragCosinePulse(
            length="#../x180_DragCosine/length",
            amplitude="#../x180_DragCosine/amplitude",
            alpha="#../x180_DragCosine/alpha",
            anharmonicity="#../x180_DragCosine/anharmonicity",
            detuning="#../x180_DragCosine/detuning",
            digital_marker="#../x180_DragCosine/digital_marker",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["y90_DragCosine"] = pulses.DragCosinePulse(
            length="#../x180_DragCosine/length",
            amplitude="#../x90_DragCosine/amplitude",
            alpha="#../x90_DragCosine/alpha",
            anharmonicity="#../x180_DragCosine/anharmonicity",
            detuning="#../x90_DragCosine/detuning",
            digital_marker="#../x180_DragCosine/digital_marker",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["-y90_DragCosine"] = pulses.DragCosinePulse(
            length="#../x180_DragCosine/length",
            amplitude="#../x90_DragCosine/amplitude",
            alpha="#../x90_DragCosine/alpha",
            anharmonicity="#../x180_DragCosine/anharmonicity",
            detuning="#../x90_DragCosine/detuning",
            digital_marker="#../x180_DragCosine/digital_marker",
            axis_angle=-np.pi / 2,
        )
        transmon.set_gate_shape("DragCosine")


def add_Square_pulses(
    transmon: Union[FixedFrequencyTransmon, FluxTunableTransmon],
    amplitude: float,
    length: int,
    digital_marker: str = None,
):
    """Adds a set of Square pulses to a transmon qubit and sets the gate shape as 'Square'.
    The function will create the 6 operations corresponding to the set of single qubit gates:
    ["x180_Square", "x90_Square", "-x90_Square", "y180_Square", "y90_Square", "-y90_Square"].

    The specified parameters are the parameters for x180 and will be propagated to the other gates, except for the
    amplitude which is halved for the "x90", "-x90", "y90" and "-y90" gates.

    Args:
        transmon (Union[FixedFrequencyTransmon, FluxTunableTransmon]): The transmon qubit to which the pulses will be added.
        amplitude (float): The amplitude of the pulses in Volts.
        length (int): The length of the pulses in ns. Must be above 16ns and a multiple of 4ns.
        digital_marker (str, optional): The digital marker for the pulses. Defaults to None. Can be set to "ON".
    """
    if transmon.xy is not None:
        transmon.xy.operations["x180_Square"] = pulses.SquarePulse(
            length=length,
            amplitude=amplitude,
            digital_marker=digital_marker,
            axis_angle=0,
        )
        transmon.xy.operations["x90_Square"] = pulses.SquarePulse(
            length="#../x180_Square/length",
            amplitude=amplitude / 2,
            digital_marker="#../x180_Square/digital_marker",
            axis_angle=0,
        )
        transmon.xy.operations["-x90_Square"] = pulses.SquarePulse(
            length="#../x180_Square/length",
            amplitude="#../x90_Square/amplitude",
            digital_marker="#../x180_Square/digital_marker",
            axis_angle=np.pi,
        )
        transmon.xy.operations["y180_Square"] = pulses.SquarePulse(
            length="#../x180_Square/length",
            amplitude="#../x180_Square/amplitude",
            digital_marker="#../x180_Square/digital_marker",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["y90_Square"] = pulses.SquarePulse(
            length="#../x180_Square/length",
            amplitude="#../x90_Square/amplitude",
            digital_marker="#../x180_Square/digital_marker",
            axis_angle=np.pi / 2,
        )
        transmon.xy.operations["-y90_Square"] = pulses.SquarePulse(
            length="#../x180_Square/length",
            amplitude="#../x90_Square/amplitude",
            digital_marker="#../x180_Square/digital_marker",
            axis_angle=-np.pi / 2,
        )
        transmon.set_gate_shape("Square")


def add_default_transmon_pulses(
    transmon: Union[FixedFrequencyTransmon, FluxTunableTransmon]
):
    """Adds default pulses to a transmon qubit:
        * transmon.xy.operations["saturation"] = pulses.SquarePulse(amplitude=0.25, length=20 * u.us, axis_angle=0)
        * transmon.z.operations["const"] = pulses.SquarePulse(amplitude=0.1, length=100)
        * transmon.resonator.operations["readout"] = pulses.SquareReadoutPulse(length=2000, amplitude=0.01, threshold=0.0, digital_marker="ON")

    Args:
        transmon (Union[FixedFrequencyTransmon, FluxTunableTransmon]): The transmon qubit to which the pulses will be added.
    """
    if hasattr(transmon, "xy"):
        if transmon.xy is not None:
            transmon.xy.operations["saturation"] = pulses.SquarePulse(
                amplitude=0.25, length=20 * u.us, axis_angle=0
            )

    if hasattr(transmon, "z"):
        if transmon.z is not None:
            transmon.z.operations["const"] = pulses.SquarePulse(
                amplitude=0.1, length=100
            )

    if hasattr(transmon, "resonator"):
        if transmon.resonator is not None:
            transmon.resonator.operations["readout"] = pulses.SquareReadoutPulse(
                length=2000, amplitude=0.01, threshold=0.0, digital_marker="ON"
            )


def add_EF_DragCosine_pulses(
    transmon: Union[FixedFrequencyTransmon, FluxTunableTransmon],
    amplitude: float,
    length: int,
    alpha: float,
    detuning: float,
    anharmonicity: float = None,
    digital_marker: str = None,
):
    """Adds a set of DragCosine EF gates to transmon.xy.operations.

    EF pulses share the same xy drive channel as GE pulses.  The QUA program
    must call qubit.xy.update_frequency(qubit.xy.intermediate_frequency +
    qubit.anharmonicity) before playing any EF gate, then reset afterwards.

    Creates: EF_x180, EF_x90, EF_-x90, EF_y180, EF_y90, EF_-y90.

    Args:
        transmon: A transmon qubit instance with a .xy attribute.
        amplitude (float): Amplitude of the EF_x180 pulse in Volts.
        length (int): Length of the EF_x180 pulse in ns.
        alpha (float): DRAG coefficient.
        detuning (float): Detuning for DRAG pulses in Hz.
        anharmonicity (float): Anharmonicity in Hz; defaults to transmon.anharmonicity.
        digital_marker (str, optional): Digital marker name, or None.
    """
    if transmon.xy is None:
        return

    if anharmonicity is None:
        anharmonicity = f"#/qubits/{transmon.name}/anharmonicity"

    transmon.xy.operations["EF_x180"] = pulses.DragCosinePulse(
        length=length,
        amplitude=amplitude,
        alpha=alpha,
        anharmonicity=anharmonicity,
        detuning=detuning,
        digital_marker=digital_marker,
        axis_angle=0,
    )
    transmon.xy.operations["EF_x90"] = pulses.DragCosinePulse(
        length="#../EF_x180/length",
        amplitude=amplitude / 2,
        alpha="#../EF_x180/alpha",
        anharmonicity="#../EF_x180/anharmonicity",
        detuning="#../EF_x180/detuning",
        digital_marker="#../EF_x180/digital_marker",
        axis_angle=0,
    )
    transmon.xy.operations["EF_-x90"] = pulses.DragCosinePulse(
        length="#../EF_x180/length",
        amplitude="#../EF_x90/amplitude",
        alpha="#../EF_x180/alpha",
        anharmonicity="#../EF_x180/anharmonicity",
        detuning="#../EF_x180/detuning",
        digital_marker="#../EF_x180/digital_marker",
        axis_angle=np.pi,
    )
    transmon.xy.operations["EF_y180"] = pulses.DragCosinePulse(
        length="#../EF_x180/length",
        amplitude="#../EF_x180/amplitude",
        alpha="#../EF_x180/alpha",
        anharmonicity="#../EF_x180/anharmonicity",
        detuning="#../EF_x180/detuning",
        digital_marker="#../EF_x180/digital_marker",
        axis_angle=np.pi / 2,
    )
    transmon.xy.operations["EF_y90"] = pulses.DragCosinePulse(
        length="#../EF_x180/length",
        amplitude="#../EF_x90/amplitude",
        alpha="#../EF_x90/alpha",
        anharmonicity="#../EF_x180/anharmonicity",
        detuning="#../EF_x90/detuning",
        digital_marker="#../EF_x180/digital_marker",
        axis_angle=np.pi / 2,
    )
    transmon.xy.operations["EF_-y90"] = pulses.DragCosinePulse(
        length="#../EF_x180/length",
        amplitude="#../EF_x90/amplitude",
        alpha="#../EF_x90/alpha",
        anharmonicity="#../EF_x180/anharmonicity",
        detuning="#../EF_x90/detuning",
        digital_marker="#../EF_x180/digital_marker",
        axis_angle=-np.pi / 2,
    )


def add_selective_x180_pulse(
    transmon,
    amplitude: float,
    length: int,
    digital_marker: str = None,
):
    """Adds a selective_x180 SquarePulse to transmon.xy.operations.

    A long square pulse at the ge frequency provides narrow bandwidth (1/length),
    enabling photon-number-resolved single-qubit rotations.

    Args:
        transmon: A transmon qubit instance with a .xy attribute.
        amplitude (float): Pulse amplitude in Volts.
        length (int): Pulse length in ns (e.g. 10000 for 10 us → ~100 kHz bandwidth).
    """
    if transmon.xy is not None:
        transmon.xy.operations["selective_x180"] = pulses.SquarePulse(
            length=length,
            amplitude=amplitude,
            axis_angle=0,
            digital_marker=digital_marker,
        )


def add_cavity_mode_displacement_pulse(
    cavity_mode,
    amplitude: float,
    length: int,
    digital_marker: str = None,
):
    """Adds a displacement SquarePulse to cavity_mode.cavity_mode_drive.operations.

    Args:
        cavity_mode: A CavityMode instance with a .cavity_mode_drive attribute.
        amplitude (float): Pulse amplitude in Volts.
        length (int): Pulse length in ns.
    """
    drive = getattr(cavity_mode, "cavity_mode_drive", None)
    if drive is not None:
        drive.operations["displacement"] = pulses.SquarePulse(
            length=length,
            amplitude=amplitude,
            axis_angle=0,
            digital_marker=digital_marker
        )


def add_default_transmon_pair_pulses(
    transmon_pair: Union[FixedFrequencyTransmonPair, FluxTunableTransmonPair]
):
    """Adds default pulses to a transmon qubit pair depending on its attributes:
        * transmon_pair.coupler.operations["const"] = pulses.SquarePulse(amplitude=0.1, length=100)
        * transmon_pair.cross_resonance.operations["square"] = pulses.SquarePulse(amplitude=0.1, length=100)
        * transmon_pair.zz_drive.operations["square"] = pulses.SquarePulse(amplitude=0.1, length=100)

    Args:
        transmon_pair (Union[FixedFrequencyTransmonPair, FluxTunableTransmonPair]): The transmon qubit pair to which the pulses will be added.
    """
    if hasattr(transmon_pair, "coupler"):
        if transmon_pair.coupler is not None:
            transmon_pair.coupler.operations["const"] = pulses.SquarePulse(
                amplitude=0.1, length=100
            )
    if hasattr(transmon_pair, "cross_resonance"):
        if transmon_pair.cross_resonance is not None:
            transmon_pair.cross_resonance.operations["square"] = pulses.SquarePulse(
                amplitude=0.1, length=100
            )
    if hasattr(transmon_pair, "zz_drive"):
        if transmon_pair.zz_drive is not None:
            transmon_pair.zz_drive.operations["square"] = pulses.SquarePulse(
                amplitude=0.1, length=100
            )


def add_default_twpa_pulses(twpa):
    """Adds default pump pulses to a TWPA's pump/pump_ MW channels.

    Matches the known-good KRISS TWPA state: a long square pump at full operation amplitude
    (scaled at play time by the calibrated ``pump_amplitude``). ``axis_angle=0`` because the
    pump runs on an MW (complex) channel.

    Args:
        twpa: The TWPA to which the pump pulses will be added.
    """
    if getattr(twpa, "pump", None) is not None:
        twpa.pump.operations["pump"] = pulses.SquarePulse(
            length=20000, amplitude=1, axis_angle=0, digital_marker="ON"
        )
    if getattr(twpa, "pump_", None) is not None:
        twpa.pump_.operations["pump_"] = pulses.SquarePulse(
            length=20000, amplitude=1, axis_angle=0, digital_marker="ON"
        )


def add_q_switch_pulses(
    pair,
    amplitude: float = 0.4,
    square_length_ns: int = 1000,
    ramp_length_ns: int = 40,
    saturation_length_ns: int = 20000,
    digital_marker: str = "ON",
):
    """Adds the Q-switch pump flat-top pulse set to ``pair.q_switch_drive``.

    The Q-switch pump bridges the storage cavity mode and the lossy readout resonator,
    draining photons at an engineered rate ``Gamma_qs = 4 g_bs^2 / kappa``.  Since that
    rate is quadratic in the pump amplitude and the drain is exponential in time, the
    pump is shaped exactly like the sideband flat-top -- ``q_switch_ramp_up`` (sin^2),
    ``q_switch_square``, ``q_switch_ramp_down`` (sin^2) -- with the *duration* swept by
    node 30 and the amplitude set once by node 29.

    The sin^2 ramps are not cosmetic here.  The pump is strong and lands within a few
    hundred MHz of the readout band, so a hard edge sprays power across the resonator
    and shows up as a pump-frequency-dependent readout offset that mimics reset.  The
    default 40 ns ramp matches the run-8 reference device.

    Also creates ``pair.q_switch`` (a :class:`QSwitchReset`) when absent, so nodes 28-30
    have somewhere to write their results, and a long ``saturation`` square for
    continuous-pump spectroscopy.

    Every operation is created only when absent, so this is safe to re-run against an
    existing state: it adds what is missing and leaves calibrated values alone.  Pairs
    without a ``q_switch_drive`` are skipped.

    Args:
        pair: The ``CavityTransmonPair`` to add Q-switch pulses to.
        amplitude: Amplitude [V] of ``q_switch_square`` and ``saturation``.  Node 29
            sweeps ``amplitude_scale`` around this, so leave headroom below the
            converter ceiling rather than starting at it.
        square_length_ns: Default length [ns] of ``q_switch_square``.  Node 30 plays it
            with an explicit duration, so this only matters for a bare
            ``play("q_switch_square")``.
        ramp_length_ns: Length [ns] of one sin^2 ramp.  The total pulse is
            ``flat_top + 2 * ramp_length_ns``.
        saturation_length_ns: Length [ns] of the ``saturation`` square.
        digital_marker: Digital marker for every created pulse.
    """
    q_switch_drive = getattr(pair, "q_switch_drive", None)
    if q_switch_drive is None:
        return

    if getattr(pair, "q_switch", None) is None:
        pair.q_switch = QSwitchReset()

    ops = q_switch_drive.operations

    if "saturation" not in ops:
        ops["saturation"] = pulses.SquarePulse(
            length=saturation_length_ns,
            amplitude=amplitude,
            digital_marker=digital_marker,
        )
    if "q_switch_square" not in ops:
        ops["q_switch_square"] = pulses.SquarePulse(
            length=square_length_ns,
            amplitude=amplitude,
            axis_angle=0.0,
            digital_marker=digital_marker,
        )
    if "q_switch_ramp_up" not in ops:
        ops["q_switch_ramp_up"] = SineSqRampPulse(
            length=ramp_length_ns,
            amplitude="#../q_switch_square/amplitude",
            axis_angle="#../q_switch_square/axis_angle",
            direction="up",
            digital_marker=digital_marker,
        )
    if "q_switch_ramp_down" not in ops:
        ops["q_switch_ramp_down"] = SineSqRampPulse(
            length="#../q_switch_ramp_up/length",
            amplitude="#../q_switch_square/amplitude",
            axis_angle="#../q_switch_square/axis_angle",
            direction="down",
            digital_marker=digital_marker,
        )


def add_sideband_pulses(
    pair,
    amplitude: float = 0.4,
    square_length_ns: int = 600,
    ramp_length_ns: int = 200,
    saturation_length_ns: int = 20000,
    snap_length_ns: int = None,
    max_amplitude: float = 0.5,
    amplitude_headroom: float = 1.5,
    digital_marker: str = "ON",
    add_snap_tones: bool = True,
    log_callable=None,
):
    """Add both sideband waveforms to a ``CavityTransmonPair``'s sideband drive.

    A sideband transition carries two pulses, and they are parameterised in
    opposite ways because they are asked to do opposite things:

    **1. The regular sideband (flat-top).**  Three operations played as one
    envelope inside ``strict_timing_()`` -- ``sideband_ramp_up`` (sin^2),
    ``sideband_square``, ``sideband_ramp_down`` (sin^2).  Amplitude is fixed and
    shared; each rung reaches its pi by varying the flat-top *duration*
    (``SidebandTransition.pi_flat_top_length_ns``, from node 06b).  This drives the
    ladder: Fock preparation, back-swaps and active cooling.  Plus a long
    ``saturation`` square for spectroscopy.

    **2. The sideband SNAP tone (gaussian).**  One operation per rung, named
    ``f{k}g{k+1}_snap``.  Length is fixed and shared; each rung reaches its pi by
    varying the *amplitude* (``SidebandTransition.snap_amplitude``, from node 24).
    A SNAP layer is two of these back to back, and layers on different rungs have to
    compose, so a single common duration matters more than a per-rung one.

    The gaussian's ``length`` and ``amplitude`` are QuAM *references* into the owning
    transition, so a calibration node writes the transition field and the pulse
    follows.  Because a reference cannot be ``None`` at config-generation time, each
    rung's ``snap_amplitude`` is seeded here with the equal-area value derived from
    that rung's calibrated flat-top pi (see
    ``CavityTransmonPair.snap_seed_amplitude``) and flagged as a seed via
    ``snap_amplitude_calibrated = False``.

    Every operation is created only when absent, so this is safe to run against an
    existing state: it adds what is missing and leaves calibrated values alone.

    Args:
        pair: The ``CavityTransmonPair`` to add pulses to.  Pairs without a
            ``sideband_drive`` are skipped.
        amplitude: Amplitude [V] of ``sideband_square`` and ``saturation``.
        square_length_ns: Default length [ns] of ``sideband_square``.  Node 06b
            overwrites this with the calibrated pi flat top.
        ramp_length_ns: Length [ns] of one sin^2 ramp.  The total flat-top pulse is
            ``flat_top + 2 * ramp_length_ns``.
        saturation_length_ns: Length [ns] of the ``saturation`` square.
        snap_length_ns: Length [ns] of the gaussian SNAP tone, shared across rungs.
            ``None`` (default) solves for the shortest length that keeps every
            rung's seed amplitude within ``max_amplitude``, floored at
            ``DEFAULT_SNAP_LENGTH_NS``.  An explicit value that cannot reach a pi
            on some rung is rejected rather than silently clipped.  Must be a
            multiple of 4.
        max_amplitude: Converter ceiling [V] the tone must respect.
        amplitude_headroom: Factor by which a node may scale the tone above its
            seed before clipping.  Node 24 sweeps ``amplitude_scale`` up to about
            1.5 to find the pi, so the seed is placed at
            ``max_amplitude / amplitude_headroom`` rather than at the ceiling.
            Pass 1.0 for the shortest possible tone and no sweep room.
        digital_marker: Digital marker for every created pulse.
        add_snap_tones: Set False to create only the flat-top set.
        log_callable: Where to send the per-rung seeding messages (e.g. ``node.log``).
            Defaults to this module's logger at INFO level.
    """
    sideband_drive = getattr(pair, "sideband_drive", None)
    if sideband_drive is None:
        return

    log = log_callable if log_callable is not None else _logger.info
    ops = sideband_drive.operations

    # -- 1. The regular sideband: flat-top (sin^2 ramps + square) --------------
    if "saturation" not in ops:
        ops["saturation"] = pulses.SquarePulse(
            length=saturation_length_ns,
            amplitude=amplitude,
            digital_marker=digital_marker,
        )
    if "sideband_square" not in ops:
        ops["sideband_square"] = pulses.SquarePulse(
            length=square_length_ns,
            amplitude=amplitude,
            axis_angle=0.0,
            digital_marker=digital_marker,
        )
    if "sideband_ramp_up" not in ops:
        ops["sideband_ramp_up"] = SineSqRampPulse(
            length=ramp_length_ns,
            amplitude="#../sideband_square/amplitude",
            axis_angle="#../sideband_square/axis_angle",
            direction="up",
            digital_marker=digital_marker,
        )
    if "sideband_ramp_down" not in ops:
        ops["sideband_ramp_down"] = SineSqRampPulse(
            length="#../sideband_ramp_up/length",
            amplitude="#../sideband_square/amplitude",
            axis_angle="#../sideband_square/axis_angle",
            direction="down",
            digital_marker=digital_marker,
        )

    if not add_snap_tones:
        return

    # -- 2. The sideband SNAP tone: one gaussian per rung ----------------------
    pair_name = getattr(pair, "name", None) or f"{pair.qubit_name}_{pair.cavity_mode_name}"

    # Which rungs can have a tone at all: the equal-area seed needs a calibrated
    # flat-top pi to match against, so a rung that has not been through node 06b
    # gets no tone rather than a made-up one.
    candidates = {}
    for tr_key, tr in pair.transitions.items():
        if not tr_key.startswith("f") or "g" not in tr_key:
            continue
        k = int(tr_key[1:tr_key.index("g")])
        if snap_operation_name(k) in ops:
            continue
        try:
            # Area is length-independent, so any probe length gives it.
            probe = int(DEFAULT_SNAP_LENGTH_NS)
            area = pair.snap_seed_amplitude(k, probe) * pair.snap_gaussian_unit_area(probe)
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            log(
                f"[{pair_name}] {tr_key}: no gaussian SNAP tone created -- cannot "
                f"seed its amplitude ({exc}). Run node 06b (fNgN1 time Rabi) for "
                f"this rung first."
            )
            continue
        candidates[tr_key] = (k, float(area))

    if not candidates:
        return

    # The tone length is a DAC-budget problem, not a free choice.  A gaussian of
    # length L encloses only ~0.598 * L of area at unit peak, so matching a
    # flat-top pi of area A needs a peak of A / (0.598 L) -- and that has to stay
    # under the converter's ceiling.  Hence
    #
    #     L >= A_max * amplitude_headroom / (max_amplitude * area_per_ns)
    #
    # On a weakly coupled sideband (this sample's f0g1 pi is 4132 ns at 0.9 V) the
    # answer is far longer than the reference device's 1000 ns: the tone comes out
    # *longer* than the flat-top pi, not shorter.  Getting this wrong is not a
    # rounding error, it is a pulse that silently clips, so it is solved rather
    # than defaulted.  One shared length across rungs, because the parallel gate
    # plays rungs together and layers on different rungs have to compose.
    area_per_ns = pair.snap_gaussian_unit_area(DEFAULT_SNAP_LENGTH_NS) / DEFAULT_SNAP_LENGTH_NS
    seed_ceiling = float(max_amplitude) / max(float(amplitude_headroom), 1.0)
    worst_key, (_, worst_area) = max(candidates.items(), key=lambda kv: kv[1][1])
    needed_ns = worst_area / (seed_ceiling * area_per_ns)

    if snap_length_ns is None:
        solved = max(float(DEFAULT_SNAP_LENGTH_NS), needed_ns)
        snap_length_ns = int(np.ceil(solved / 4) * 4)
        if snap_length_ns > DEFAULT_SNAP_LENGTH_NS:
            log(
                f"[{pair_name}] gaussian SNAP tone length set to {snap_length_ns} ns, "
                f"up from the {DEFAULT_SNAP_LENGTH_NS} ns default: {worst_key} needs "
                f"at least {needed_ns:.0f} ns to reach a pi at {seed_ceiling:.3f} V "
                f"({max_amplitude} V ceiling with {amplitude_headroom}x sweep "
                f"headroom). Pass snap_length_ns explicitly to override."
            )
    else:
        snap_length_ns = int(snap_length_ns)
        if snap_length_ns % 4:
            raise ValueError(
                f"snap_length_ns must be a multiple of 4 ns; got {snap_length_ns}."
            )
        if snap_length_ns < needed_ns - 1e-9:
            raise ValueError(
                f"[{pair_name}] snap_length_ns = {snap_length_ns} ns cannot reach a pi "
                f"on {worst_key} at {seed_ceiling:.3f} V ({max_amplitude} V ceiling "
                f"with {amplitude_headroom}x sweep headroom): its flat-top pi encloses "
                f"{worst_area:.0f} V.ns, which needs at least {needed_ns:.0f} ns of "
                f"gaussian. Lengthen the tone, lower amplitude_headroom, raise "
                f"max_amplitude if the converter has the headroom, or exclude that rung."
            )

    for tr_key, (k, area) in candidates.items():
        tr = pair.transitions[tr_key]
        if tr.snap_length_ns is None:
            tr.snap_length_ns = snap_length_ns
        if tr.snap_amplitude is None:
            seed = pair.snap_seed_amplitude(k, tr.snap_length_ns)
            tr.snap_amplitude = float(seed)
            tr.snap_amplitude_calibrated = False
            log(
                f"[{pair_name}] {tr_key}: seeded snap_amplitude = {seed:.6f} V at "
                f"{tr.snap_length_ns} ns (equal area to the flat-top pi, good to "
                f"~10-20 %). Run node 24 to measure it."
            )

        tr_ref = f"#/cavity_transmon_pairs/{pair_name}/transitions/{tr_key}"
        ops[snap_operation_name(k)] = pulses.GaussianPulse(
            length=f"{tr_ref}/snap_length_ns",
            amplitude=f"{tr_ref}/snap_amplitude",
            # sigma = length / 4, truncated and NOT baseline-subtracted: the same
            # envelope the reference implementation uses for this tone.
            sigma=int(tr.snap_length_ns) / SNAP_GAUSSIAN_CHOP,
            subtracted=False,
            axis_angle=0.0,
            digital_marker=digital_marker,
        )
