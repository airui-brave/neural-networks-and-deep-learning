"""
Simplified UFM-inspired fracture simulation utilities.

This module provides dataclasses representing fractures and simulation parameters
along with a light-weight numerical routine that approximates interaction modes
between a hydraulic fracture and a set of natural fractures.  The goal is not to
provide field-ready physics but to give engineers an intuitive desktop tool
that explores how spacing, orientation, pressure, and viscosity influence
probable outcomes such as activation, crossing, or turning.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np


@dataclass
class SimulationParameters:
    """High-level parameters defining a hydraulic fracturing stage."""

    stage_length: float = 300.0  # m
    injection_rate: float = 12.0  # m^3/min
    viscosity: float = 2.5  # cP
    net_pressure: float = 8.0  # MPa
    toughness: float = 1.0  # MPa * m^0.5
    stress_anisotropy: float = 3.0  # MPa
    fluid_efficiency: float = 0.35  # fraction of fluid contributing to growth
    time_step: float = 10.0  # seconds


@dataclass
class NaturalFracture:
    """Representation of a natural fracture in the reservoir."""

    center: float  # position along the hydraulic fracture (m)
    orientation: float  # degrees relative to x-axis
    length: float  # total fracture length (m)
    aperture: float  # aperture in mm
    cohesion: float = 2.0  # MPa
    friction_coeff: float = 0.6

    def slip_moment(self, differential_pressure: float) -> float:
        """Approximate seismic moment released if the fracture slips."""

        traction = differential_pressure * math.cos(math.radians(self.orientation))
        frictional_resistance = self.cohesion + self.friction_coeff * traction
        slip = max(differential_pressure - frictional_resistance, 0.0)
        return 0.5 * slip * self.length


@dataclass
class InteractionResult:
    fracture: NaturalFracture
    mode: str
    activation_index: float
    crossing_index: float
    turning_angle: float
    slip: float
    description: str


@dataclass
class SimulationResult:
    parameters: SimulationParameters
    fractures: List[NaturalFracture]
    interactions: List[InteractionResult] = field(default_factory=list)
    propagated_length: float = 0.0


def generate_fracture_set(
    count: int,
    spacing: float,
    stage_length: float,
    orientation_deg: float,
    orientation_std: float,
    min_length: float,
    max_length: float,
    aperture: float,
    seed: int | None = None,
) -> List[NaturalFracture]:
    """Create a simple synthetic set of natural fractures.

    Fractures are distributed along the hydraulic fracture with the requested
    spacing and normally distributed orientations.
    """

    rng = random.Random(seed)
    centers = np.linspace(spacing, min(stage_length - spacing, spacing * count), num=count)
    fractures: List[NaturalFracture] = []
    for center in centers:
        orientation = max(-90.0, min(90.0, rng.gauss(orientation_deg, orientation_std)))
        length = max(min_length, min(max_length, rng.uniform(min_length, max_length)))
        fractures.append(
            NaturalFracture(
                center=float(center),
                orientation=orientation,
                length=length,
                aperture=aperture,
            )
        )
    return fractures


def _crossing_metric(params: SimulationParameters, fracture: NaturalFracture) -> float:
    viscosity_term = params.viscosity * 0.25
    rate_term = params.injection_rate * 0.05
    aperture_term = max(fracture.aperture, 0.1)
    toughness_term = params.toughness / max(aperture_term, 0.1)
    return (params.net_pressure + viscosity_term + rate_term) / (toughness_term + 1.0)


def _activation_metric(params: SimulationParameters, fracture: NaturalFracture) -> float:
    driving = params.net_pressure + params.fluid_efficiency * params.injection_rate * 0.2
    shear_resistance = fracture.cohesion + fracture.friction_coeff * params.stress_anisotropy
    return driving / max(shear_resistance, 0.1)


def _turning_angle(params: SimulationParameters, fracture: NaturalFracture) -> float:
    bias = max(params.stress_anisotropy, 0.2)
    deviation = abs(90.0 - fracture.orientation)
    return min(90.0, deviation * math.exp(-bias * 0.05))


def select_interaction(params: SimulationParameters, fracture: NaturalFracture) -> InteractionResult:
    """Select the most probable interaction mode for a fracture."""

    activation_index = _activation_metric(params, fracture)
    crossing_index = _crossing_metric(params, fracture)
    turning_angle = _turning_angle(params, fracture)

    if activation_index >= 1.2 and crossing_index < 1.0:
        mode = "activate"
        description = "Natural fracture activates and dilates"
    elif crossing_index >= 1.1 and params.net_pressure > params.stress_anisotropy:
        mode = "cross"
        description = "Hydraulic fracture crosses and maintains direction"
    elif activation_index >= 0.8:
        mode = "turn"
        description = "Fracture turns and partially follows natural plane"
    else:
        mode = "damped"
        description = "Interaction damped; fracture slows"

    slip = fracture.slip_moment(params.net_pressure)
    return InteractionResult(
        fracture=fracture,
        mode=mode,
        activation_index=activation_index,
        crossing_index=crossing_index,
        turning_angle=turning_angle,
        slip=slip,
        description=description,
    )


def simulate_fracturing(
    params: SimulationParameters, fractures: Sequence[NaturalFracture]
) -> SimulationResult:
    """Run a simple stepwise propagation to evaluate each interaction."""

    interactions: List[InteractionResult] = []
    propagated_length = 0.0

    sorted_fracs = sorted(fractures, key=lambda f: f.center)
    for fracture in sorted_fracs:
        while propagated_length < fracture.center and propagated_length < params.stage_length:
            propagated_length += params.time_step * params.injection_rate * 0.1
            if propagated_length >= params.stage_length:
                propagated_length = params.stage_length
                break
        interactions.append(select_interaction(params, fracture))

    propagated_length = min(params.stage_length, propagated_length)
    return SimulationResult(
        parameters=params,
        fractures=list(sorted_fracs),
        interactions=interactions,
        propagated_length=propagated_length,
    )
