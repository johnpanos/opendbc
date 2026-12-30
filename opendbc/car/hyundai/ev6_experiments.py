"""Steering experiments for the EV6 HDA II (Wind) long port. All off is the steering that was driven Dec 20-30, 2026.

openpilot reads its settings once when a drive starts and sets WindLateral.experiments. Nothing here changes the panda's
limits: every combination stays inside what the panda already allows.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SteeringExperiments:
  strong_steering: bool = False  # more boost, and full strength from lower speed
  command_cap: bool = False      # at most 220 deg/s, and each model step spread over five frames
  torque_filter: bool = False    # keep column-torque shake from lowering the strength
