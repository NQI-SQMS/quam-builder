# Copyright 2026 Fermi Forward Discovery Group, LLC.
# Authors: Leonardo Bove, Taeyoon Kim, Joey Yaker.
# Licensed under the terms in ../../architecture/superconducting/cavity/LICENSE (BSD-3-Clause-style, DOE/SQMS-funded work).

from typing import Dict, Optional

from quam_builder.architecture.superconducting.components.xy_drive import XYDriveIQ, XYDriveMW
from quam_builder.architecture.superconducting.qubit_pair.cavity_transmon_pair import (
    CavityTransmonPair,
)
from quam_builder.builder.qop_connectivity.channel_ports import (
    iq_out_channel_ports,
    mw_out_channel_ports,
)
from quam_builder.builder.qop_connectivity.get_digital_outputs import get_digital_outputs


def add_cavity_q_switch_drive_component(
    pair: CavityTransmonPair,
    wiring_path: str,
    ports: Dict[str, str],
    upconverter: Optional[int] = None,
):
    """Adds a Q-switch pump component to a CavityTransmonPair.

    Mirrors :func:`add_cavity_sideband_drive_component` but targets
    ``pair.q_switch_drive`` — the pump that converts storage-cavity photons into the
    lossy readout resonator (Q-switch / readout-assisted cavity reset).

    The pump's frequency is not free: it is fixed by the cavity-to-resonator detuning,
    which is typically far from the sideband drive and the cavity mode drive.  Two ways
    to provide it:

    * **Its own output port**, with its own LO.  Wire a separate ``q_switch`` line.
    * **A second upconverter on an existing MW-FEM port** (band 1 supports two), with the
      ``q_switch`` wiring line pointing at the *same* ``opx_output`` as the line it shares
      with, and ``upconverter`` set to the free index.  The physical SMA is shared, so the
      two tones can never be played at the same instant — which the Q-switch sequence does
      not need, since the pump always runs between sideband pulses.

    Args:
        pair: The CavityTransmonPair to which the Q-switch pump will be added.
        wiring_path: The wiring JSON reference path
            (e.g. "#/wiring/cavity_transmon_pairs/q1_alice/q_switch").
        ports: Dictionary mapping port names to their wiring references.
        upconverter: MW-FEM upconverter index on the output port.  Required when sharing
            a port with another channel, so the two can hold different LOs; leave
            ``None`` for a dedicated port that carries only this pump.  Ignored for an
            IQ/Octave channel, which has no upconverter index.

    Raises:
        ValueError: If the port keys do not match any implemented mapping.
    """
    digital_outputs = get_digital_outputs(wiring_path, ports)

    if all(key in ports for key in iq_out_channel_ports):
        # OPX+ + Octave or LF-FEM + MW-FEM
        pair.q_switch_drive = XYDriveIQ(
            opx_output_I=f"{wiring_path}/opx_output_I",
            opx_output_Q=f"{wiring_path}/opx_output_Q",
            frequency_converter_up=f"{wiring_path}/frequency_converter_up",
            RF_frequency=None,
            digital_outputs=digital_outputs,
        )
        RF_out = pair.q_switch_drive.frequency_converter_up
        RF_out.channel = pair.q_switch_drive.get_reference()
        RF_out.output_mode = "always_on"

    elif all(key in ports for key in mw_out_channel_ports):
        # OPX1000 MW-FEM single channel
        kwargs = {} if upconverter is None else {"upconverter": upconverter}
        pair.q_switch_drive = XYDriveMW(
            opx_output=f"{wiring_path}/opx_output",
            digital_outputs=digital_outputs,
            RF_frequency=None,
            **kwargs,
        )

    else:
        raise ValueError(
            f"Unimplemented mapping of port keys to channel for cavity Q-switch ports: {ports}"
        )
