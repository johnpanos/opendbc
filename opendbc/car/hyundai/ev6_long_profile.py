"""2025 Kia EV6 HDA II ("Wind") openpilot longitudinal: car-parameter side.

Wind long is the phase-1 HDA II identity with the LONG bit of the safety word (0x7895 = 0x7891 | 0x04). The interface
only selects it when openpilot longitudinal is requested and the identity is detected, and alphaLongitudinalAvailable
is never set on release builds. Taking over the ECU is a separate startup step (the startup gate in ev6_long_gate.py).
"""
from opendbc.car.hyundai.ev6_hda2 import EV6_HDA2_LONG_PARAM
from opendbc.car.hyundai.values import CAR

# Planner pulls the MPC this far closer behind a stopped lead (STOP_DISTANCE 6 m -> ~4.5 m gap). Bounded to (0, 2] by the MPC.
EV6_CLOSER_STOPPED_GAP_M = 1.5


def is_wind_long(CP) -> bool:
  return (CP.carFingerprint == CAR.KIA_EV6_2025 and len(CP.safetyConfigs) == 1 and
          CP.safetyConfigs[0].safetyParam == EV6_HDA2_LONG_PARAM and bool(CP.openpilotLongitudinalControl))


def ev6_closer_stopped_gap_m(CP) -> float | None:
  """Extra metres the planner may close on a stopped lead for the EV6 HDA II Wind long profile.

  The openpilot planner (longitudinal_planner.py) should pass this value to long_mpc as closer_stopped_gap_m.
  None means the car is not Wind long, so the planner keeps the stock STOP_DISTANCE.
  """
  return EV6_CLOSER_STOPPED_GAP_M if is_wind_long(CP) else None


def apply_wind_long_tuning(CP) -> None:
  """CarParams for Wind long: PE-style start/stop tuning, pcmCruise off, 0.35 s actuator delay."""
  CP.pcmCruise = False
  CP.longitudinalActuatorDelay = 0.35
  CP.deprecated.startingState = True
  CP.deprecated.startAccel = 1.0
  CP.deprecated.vEgoStarting = 0.4
  CP.deprecated.vEgoStopping = 0.3
  CP.deprecated.stoppingDecelRate = 0.4
