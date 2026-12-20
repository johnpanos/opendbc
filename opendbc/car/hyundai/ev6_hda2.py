"""2025 Kia EV6 with HDA II (ccNC camera) stock-SCC angle steering.

Only the stock-SCC profile is ported: openpilot steers with LKAS_ALT (0x110) while the
stock radar keeps longitudinal control. Safety param 0x7891 identifies this profile.
"""
import numpy as np

from opendbc.car import rate_limit, structs
from opendbc.car.hyundai.angle_steering_reference import AngleSteeringReference
from opendbc.car.hyundai.values import CAR, CarControllerParams, EV6_2026_HDA2_CAMERA_FW, EV6_2026_HDA2_RADAR_FW
from opendbc.car.lateral import apply_steer_angle_limits_vm, get_max_angle_vm
from opendbc.car.structs import CarParams
from opendbc.car.vehicle_model import VehicleModel

Ecu = CarParams.Ecu
GearShifter = structs.CarState.GearShifter

# EV | LKA steer msg | LKA steer msg ALT | CANFD angle steering | EV6 model bank (bits 11-13)
EV6_HDA2_STOCK_PARAM = 0x7891
# Wind long: the same HDA II safety word with the LONG bit (HyundaiSafetyFlags.LONG = 4) added.
EV6_HDA2_LONG_PARAM = 0x7895


def is_ev6_hda2(CP) -> bool:
  return (CP.carFingerprint == CAR.KIA_EV6_2025 and len(CP.safetyConfigs) == 1 and
          CP.safetyConfigs[0].safetyParam == EV6_HDA2_STOCK_PARAM)


def ev6_hda2_identity(candidate, fingerprint, car_fw, CAN, require_adas_scc: bool = True) -> bool:
  """Firmware and bus topology of the 2025-26 EV6 HDA II camera/radar pair, independent of the safety word.

  require_adas_scc=False drops the ADAS ECU's own SCC_CONTROL (0x1A0) from the bus check. After a Wind long drive the
  ECU stays silent (the long safety only passes tester-present, so it can't be restored) until its session times out
  or the car powers down; a quick restart fingerprints without 0x1A0. Long replaces 0x1A0 itself, so it doesn't need it,
  and upstream deletes AlphaLongitudinalEnabled whenever alphaLongitudinalAvailable is False."""
  ev6_camera = {bytes(fw.fwVersion) for fw in car_fw if fw.ecu == Ecu.fwdCamera and fw.address == 0x7c4 and
                fw.subAddress == 0 and bytes(fw.fwVersion).startswith(b"\xf1\x00")}
  ev6_radar = {bytes(fw.fwVersion) for fw in car_fw if fw.ecu == Ecu.fwdRadar and fw.address == 0x7d0 and
               fw.subAddress == 0 and bytes(fw.fwVersion).startswith(b"\xf1\x00")}

  return (candidate == CAR.KIA_EV6_2025 and ev6_camera == {EV6_2026_HDA2_CAMERA_FW} and
          ev6_radar == {EV6_2026_HDA2_RADAR_FW} and
          (CAN.ACAN, CAN.ECAN, CAN.CAM) == (0, 1, 2) and
          all(fingerprint[CAN.CAM].get(address) == 32 for address in (0x110, 0x362)) and
          all(fingerprint[CAN.ECAN].get(address) == length for address, length in
              ((0x35, 32), (0xa0, 24), (0xea, 24), (0x175, 24), (0x1cf, 8))) and
          (not require_adas_scc or fingerprint[CAN.ECAN].get(0x1a0) == 32))


# 2025-26 EV6 HDA II ADAS ECU (0x730) firmware: required, with the camera and radar, before Wind long is allowed
EV6_HDA2_ADAS_FW = b"\xf1\x00CV1 FBL6 1.00 1.03 250923"


def ev6_hda2_adas_fw(car_fw) -> bool:
  return any(fw.ecu == Ecu.adas and fw.address == 0x730 and fw.subAddress == 0 and bytes(fw.fwVersion) == EV6_HDA2_ADAS_FW
             for fw in car_fw)


def ev6_hda2_detected(ret, candidate, fingerprint, car_fw, CAN) -> bool:
  """Exact identity check, run after the safety param is fully composed (EV gas bit included).

  The LONG bit is only present when openpilot longitudinal was selected (Wind long, 0x7895).
  """
  if len(ret.safetyConfigs) != 1:
    return False
  safety_param = ret.safetyConfigs[0].safetyParam
  # stock SCC needs the ECU's own 0x1A0 on the bus; Wind long replaces it
  if not ev6_hda2_identity(candidate, fingerprint, car_fw, CAN, require_adas_scc=safety_param != EV6_HDA2_LONG_PARAM):
    return False
  if safety_param == EV6_HDA2_LONG_PARAM:
    return bool(ret.openpilotLongitudinalControl)
  return safety_param == EV6_HDA2_STOCK_PARAM


def replacement_requested(CP, CC, out) -> bool:
  """Stock-SCC gate: openpilot steers only while stock cruise is engaged, the car is driving, and no pedal or fault is active."""
  return (is_ev6_hda2(CP) and not CP.dashcamOnly and CC.latActive and out.cruiseState.enabled and out.canValid and
          not out.canTimeout and out.gearShifter == GearShifter.drive and not out.standstill and
          not (out.brakePressed or out.gasPressed or out.steerFaultTemporary or out.steerFaultPermanent))


def angle_torque_reduction_gain(steering_torque, v_ego, lat_active, last_gain, high_speed_ceiling=0.85):
  # The angle protocol scales driver torque into a reduction gain (byte 12 of the LKAS_ALT frame)
  if not lat_active:
    return 0.0

  ceiling = np.interp(v_ego, [0.5, 1.5], [1.0, high_speed_ceiling])
  shelf = np.interp(v_ego, [2.0, 11.0], [0.45, 0.6])
  floor = np.interp(v_ego, [2.0, 22.0], [0.1, 0.3])
  bp1 = np.interp(v_ego, [2.0, 11.0], [75.0, 125.0])
  bp2 = np.interp(v_ego, [2.0, 11.0], [125.0, 150.0])
  bp3 = np.interp(v_ego, [2.0, 11.0], [175.0, 275.0])
  bp4 = np.interp(v_ego, [2.0, 22.0], [400.0, 700.0])
  target = np.interp(abs(steering_torque), [bp1, bp2, bp3, bp4], [ceiling, shelf, shelf, floor])
  return round(rate_limit(target, last_gain, -0.014, 0.004) / 0.004) * 0.004


class EV6HDA2AngleSteering:
  """Stock-SCC (0x7891) angle controller: produces the LKAS_ALT angle command while replacement is requested."""

  def __init__(self, CP):
    self.CP = CP
    self.VM = VehicleModel(CP)
    self.params = CarControllerParams(CP)
    self.reference = AngleSteeringReference()
    self.apply_angle_last = 0.
    self.gain_last = 0.

  def update(self, CC, CS, now_nanos) -> bool:
    out = CS.out
    active = replacement_requested(self.CP, CC, out)
    measured = CS.angle_steering_angle
    safety_speed = max(out.vEgoRaw - 1.0, 1.0)

    max_angle = self.params.ANGLE_LIMITS.STEER_ANGLE_MAX
    desired = float(np.clip(CC.actuators.steeringAngleDeg, -max_angle, max_angle))
    desired = self.correct_angle_reference(desired, active, CS, CC, now_nanos)

    self.apply_angle_last = apply_steer_angle_limits_vm(desired, self.apply_angle_last, safety_speed, measured, active,
                                                        self.params, self.VM)
    self.gain_last = angle_torque_reduction_gain(out.steeringTorque, out.vEgoRaw, active, self.gain_last)
    return active

  def correct_angle_reference(self, desired, active, CS, CC, now_nanos):
    reference = CS.angle_reference
    out = CS.out
    if reference is None or not active or out.vEgo < 23.:
      self.reference.reset()
      return desired

    bound = get_max_angle_vm(max(out.vEgoRaw - 1., 1.), self.VM, self.params)
    stamp, eps_angle, difference = reference
    lateral_accel = abs(CC.actuators.curvature) * out.vEgo**2
    healthy = (out.gearShifter == GearShifter.drive and out.canValid and not out.canTimeout and
               not (out.brakePressed or out.gasPressed or out.steeringPressed or out.steerFaultTemporary or
                    out.steerFaultPermanent or out.leftBlinker or out.rightBlinker) and
               abs(out.steeringTorque) < 125. and lateral_accel < .8 and
               abs(desired) + AngleSteeringReference.MAX_CORRECTION <= bound)
    tracking = (lateral_accel <= .55 and abs(out.steeringRateDeg) <= 1.5 and self.gain_last >= .8 and
                abs(eps_angle - self.apply_angle_last) <= .4)
    return desired - self.reference.update((stamp, difference), now_nanos, healthy=healthy, tracking=tracking)
