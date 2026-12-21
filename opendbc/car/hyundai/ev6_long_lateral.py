"""EV6 HDA II (Wind) long lateral: openpilot's model angle goes to the LFA_ALT (0xCB) angle request.

Like Tesla and the stock-SCC profile, the model angle is not low-pass filtered above 10 mph, and the EV6 vehicle model
sets the envelope (the panda checks the same geometry). Limits: 175 deg target, 5 deg/frame rate. The gas keeps lateral
control, the brake, standstill, gear and faults still withdraw it.

Tracking (route 00000083, 2026-12-20): at the stock 0.85 torque-reduction gain the MDPS settles at ~88% of the 0xCB
angle at freeway speed (StarPilot measured the same, 88.6%), so long curves ran wide. Above ~20 m/s the gain ceiling
rises to 0.95, and from ~15 m/s the command is boosted by a few percent (at most 2 deg), both by speed. Below 10 mph
the command is lightly smoothed, because the unfiltered model angle felt jerky in slow traffic.
"""
import numpy as np

from opendbc.car import DT_CTRL, structs
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.hyundai.angle_steering_reference import AngleSteeringReference
from opendbc.car.hyundai.angle_tx_recovery import AngleTxRecovery
from opendbc.car.hyundai.ev6_hda2 import angle_torque_reduction_gain
from opendbc.car.hyundai.values import CarControllerParams
from opendbc.car.lateral import apply_steer_angle_limits_vm, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.vehicle_model import VehicleModel

GearShifter = structs.CarState.GearShifter

WIND_TARGET_ANGLE_MAX = 175.0  # deg, the model target bound for Wind long

# speed (m/s) -> command boost; makes up the MDPS shortfall in steady curves. Tuned on route 0000008b against the IMU
# (deviceMotion yaw rate / desired curvature, steady curves): the first schedule left the car at 91-95% of the desired
# curvature, worst at 16-25 m/s; this one targets ~98%, just short of turning in more than asked.
BOOST_BP, BOOST_V = [4.5, 10.0, 16.0, 25.0], [1.06, 1.06, 1.07, 1.11]
BOOST_MAX_DEG = 2.0
# speed (m/s) -> torque-reduction gain ceiling at speed (the stock profile uses 0.85 everywhere above 1.5 m/s)
GAIN_CEILING_BP, GAIN_CEILING_V = [12.0, 18.0], [0.85, 0.95]
# speed (m/s) -> low-pass time constant (s); 10 mph = 4.47 m/s
SMOOTH_BP, SMOOTH_V = [2.0, 4.47], [0.2, 0.0]


def boosted_angle(desired: float, v_ego: float) -> float:
  extra = desired * (float(np.interp(v_ego, BOOST_BP, BOOST_V)) - 1.0)
  return desired + float(np.clip(extra, -BOOST_MAX_DEG, BOOST_MAX_DEG))


def lateral_request_allowed(control, state, angle_fault) -> bool:
  """Wind long lateral: the gas does not withdraw steering; brake, standstill, gear, faults and CAN health do."""
  return (control.enabled and state.canValid and not state.canTimeout and not state.standstill and
          state.gearShifter == GearShifter.drive and
          not (state.brakePressed or state.steerFaultTemporary or state.steerFaultPermanent or angle_fault))


class WindLateral:
  def __init__(self, CP, CAN):
    self.VM = VehicleModel(CP)
    self.params = CarControllerParams(CP)
    self.reference = AngleSteeringReference()
    self.recovery = AngleTxRecovery(0xCB, CAN.ECAN)
    self.apply_angle_last = 0.0
    self.gain_last = 0.0
    self.driver_override = False
    self.smooth = FirstOrderFilter(0.0, 0.0, DT_CTRL)

  def update(self, CC, CS, now_nanos: int, frame: int) -> bool:
    """Returns whether the request is active this tick. apply_angle_last and gain_last are the frame values."""
    out = CS.out
    measured = CS.angle_steering_angle
    self.driver_override = bool(out.steeringPressed and (self.driver_override or out.steerFaultTemporary or
                                                         out.steerFaultPermanent))
    rejected = self.recovery.take_rejection(frame)
    if rejected:
      self.apply_angle_last = float(np.clip(measured, -self.params.ANGLE_LIMITS.STEER_ANGLE_MAX,
                                            self.params.ANGLE_LIMITS.STEER_ANGLE_MAX))
      self.gain_last = 0.0

    safety_speed = max(out.vEgoRaw - 1.0, 1.0)
    bound = min(get_max_angle_vm(safety_speed, self.VM, self.params), WIND_TARGET_ANGLE_MAX)
    active = bool(lateral_request_allowed(CC, out, CS.angle_steering_fault) and CC.latActive and not self.driver_override and
                  abs(measured) <= bound and abs(self.apply_angle_last) <= bound)

    desired = float(np.clip(CC.actuators.steeringAngleDeg, -WIND_TARGET_ANGLE_MAX, WIND_TARGET_ANGLE_MAX))
    desired = self._correct_reference(desired, active, CS, CC, bound, rejected, now_nanos)
    desired = boosted_angle(desired, out.vEgoRaw) if active else desired
    # light smoothing below 10 mph, starting from where the wheel is whenever the request (re)starts
    if active and not rejected:
      self.smooth.update_alpha(float(np.interp(out.vEgoRaw, SMOOTH_BP, SMOOTH_V)))
      desired = self.smooth.update(desired)
    else:
      self.smooth.x = measured
    angle = apply_steer_angle_limits_vm(desired, self.apply_angle_last, out.vEgoRaw, measured, active, self.params, self.VM)
    angle = apply_steer_angle_limits_vm(angle or desired, self.apply_angle_last, out.vEgoRaw, measured, active,
                                        self.params, self.VM)
    if active:
      delta = min(get_max_angle_delta_vm(safety_speed, self.VM, self.params), self.params.ANGLE_LIMITS.MAX_ANGLE_RATE)
      angle = float(np.clip(angle, self.apply_angle_last - delta, self.apply_angle_last + delta))
    self.apply_angle_last = apply_steer_angle_limits_vm(angle, self.apply_angle_last, safety_speed, measured, active,
                                                        self.params, self.VM)
    self.gain_last = angle_torque_reduction_gain(out.steeringTorque, out.vEgoRaw, active, self.gain_last,
                                                 high_speed_ceiling=float(np.interp(out.vEgoRaw, GAIN_CEILING_BP, GAIN_CEILING_V)))
    return active

  def _correct_reference(self, desired, active, CS, CC, bound, rejected, now_nanos):
    reference = CS.angle_reference
    out = CS.out
    if reference is None or not active or rejected or out.vEgo < 23.:
      self.reference.reset()
      return desired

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
