"""EV6 HDA II (Wind) lead for SCC_CONTROL ACC_ObjDist and the cluster LEAD / LEAD_DISTANCE.

The stock ADAS ECU sent the radar's primary lead on both (on stock 2026 drives 0x162 LEAD_DISTANCE equals ACC_ObjDist).
The host (openpilot/selfdrive/car/ev6_takeover.py) owns the clock: it calls set_radar() once per card tick with
whether radarState.leadOne is present, radar-matched and fresh. This module only holds that value. There is no
camera fallback (FR_CMR_03_50ms reads Longitudinal_Distance 0 on these drives) and no HUD-only fallback: a lead the
radar does not report is neither shown nor sent.
"""
import math
from dataclasses import dataclass

MIN_DISTANCE = 0.1  # m


@dataclass(frozen=True)
class WindLead:
  visible: bool
  distance: float
  relative_speed: float


ABSENT = WindLead(False, 0., 0.)


class WindRadarLead:
  def __init__(self):
    self._lead = ABSENT

  def set_radar(self, valid: bool, distance: float, relative_speed: float) -> None:
    """valid: present, radar-matched and fresh (host decides). distance in m, relative speed in m/s."""
    if (valid and math.isfinite(distance) and math.isfinite(relative_speed) and distance > MIN_DISTANCE):
      self._lead = WindLead(True, min(max(distance, 0.), 204.7), min(max(relative_speed, -16.4), 34.7))
    else:
      self._lead = ABSENT

  def current(self) -> WindLead:
    return self._lead
