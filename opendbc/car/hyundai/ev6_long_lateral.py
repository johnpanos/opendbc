"""EV6 HDA II (Wind) long lateral: openpilot's model angle goes to the LFA_ALT (0xCB) angle request.

Like Tesla and the stock-SCC profile, the model angle is not low-pass filtered above 10 mph, and the EV6 vehicle model
sets the envelope (the panda checks the same geometry). Limits: 175 deg target, 5 deg/frame rate. The gas keeps lateral
control, the brake, standstill, gear and faults still withdraw it.

Tracking (route 00000083, 2026-12-20): at the stock 0.85 torque-reduction gain the MDPS settles at ~88% of the 0xCB
angle at freeway speed (StarPilot measured the same, 88.6%), so long curves ran wide. Above ~20 m/s the gain ceiling
rises to 0.95, and from ~15 m/s the command is boosted by a few percent (at most 2 deg), both by speed. Below 10 mph
the command is lightly smoothed, because the unfiltered model angle felt jerky in slow traffic.

Four experiments change this, all off by default (see ev6_experiments.py).

Command cap: the MDPS drops the request for a moment after the 0xCB angle moves too fast. On 2026-12-20..23 it did so
three times at 11-12 mph, each after 280-350 deg/s for ~0.12 s. Other forks report a 2.33 deg per frame step check and
stay at 2.2. The model angle is new only every 5th frame, so it is also spread over those frames instead of being sent as
one step.
"""
from collections import deque

import numpy as np

from opendbc.car import DT_CTRL, structs
from opendbc.car.carlog import carlog
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.hyundai.angle_steering_reference import AngleSteeringReference
from opendbc.car.hyundai.angle_tx_recovery import AngleTxRecovery
from opendbc.car.hyundai.ev6_experiments import SteeringExperiments
from opendbc.car.hyundai.ev6_hda2 import angle_torque_reduction_gain
from opendbc.car.hyundai.ev6_raw_steering import ANGLE_STEPS, STRENGTH_STEPS, RawCommand, RawInput, RawSteering
from opendbc.car.hyundai.values import CarControllerParams
from opendbc.car.lateral import apply_steer_angle_limits_vm, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.vehicle_model import VehicleModel

GearShifter = structs.CarState.GearShifter

WIND_TARGET_ANGLE_MAX = 175.0  # deg, the model target bound for Wind long
CAPPED_ANGLE_RATE = 2.2  # deg/frame (220 deg/s), command cap experiment: below the reported 2.33 deg/frame step check of the MDPS

# The mean of the last 5 frames of a target that is held for 5 frames is a straight line from one model output to the
# next. It is 20 ms late, so it fades out between 25 and 34 mph, where the steps are small and the timing matters more.
RAMP_FRAMES = 5  # 100 Hz control / 20 Hz model
RAMP_BP, RAMP_V = [11.0, 15.0], [1.0, 0.0]  # speed (m/s) -> share of the ramped angle

# speed (m/s) -> command boost; makes up part of the MDPS shortfall in steady curves
BOOST_BP, BOOST_V = [8.0, 15.0, 25.0], [1.0, 1.05, 1.08]
BOOST_MAX_DEG = 2.0
# speed (m/s) -> torque-reduction gain ceiling at speed (the stock profile uses 0.85 everywhere above 1.5 m/s)
GAIN_CEILING_BP, GAIN_CEILING_V = [20.0, 25.0], [0.85, 0.95]
# speed (m/s) -> low-pass time constant (s); 10 mph = 4.47 m/s
SMOOTH_BP, SMOOTH_V = [2.0, 4.47], [0.2, 0.0]
# The column torque sensor shakes at 5-7 Hz while the MDPS turns the wheel. Each peak lowers the steering strength, which
# falls 3.5x faster than it recovers. A short low-pass removes the shake; a real hold still gets through (see _driver_torque).
TORQUE_FILTER_RC = 0.05  # s
# speed (m/s) -> share of the filter used: full up to 36 mph, none from 45 mph
TORQUE_FILTER_BP, TORQUE_FILTER_V = [16.1, 20.1], [1.0, 0.0]
# Hands-off strength experiment. The MDPS stops short of the angle in proportion to how far the strength is below 1.0: 88% at
# 0.85 and 95.5% at 0.95 on the freeway. 0.95 was driven for 227 min above 56 mph; below 45 mph nothing over 0.86 was, and
# 0.99 was never driven. So this stops at 0.95. It only ever adds to the driven strength, and only while no hand is felt.
# Below 22 mph it adds nothing: there are too few hands-off curves in the recordings to judge the overshoot.
HANDS_OFF_CEILING = 0.95
HANDS_OFF_SPEED_BP, HANDS_OFF_SPEED_V = [9.84, 11.2], [0.0, 1.0]  # m/s -> share of the rise
HANDS_OFF_WAIT_FRAMES = 100   # 1 s without a hand before it rises
HANDS_OFF_UP = 0.0005         # per frame: 0.85 to 0.95 in 2 s
HANDS_OFF_DOWN = 0.014        # per frame, on top of the driven strength's own fall: gone in 80 ms
HAND_TORQUE = 60.0            # column torque after HAND_TORQUE_RC. The wheel's touch sensor read "off" for 99% of the time under it
HAND_TORQUE_RC = 0.3          # s

# Wheel correction experiment, in place of the boost and the older reference correction. Two things leave the wheel short of the
# angle asked: strength below 1.0, and give in the steering (the MDPS angle runs 0.10 deg per Nm of motor torque ahead of the
# wheel sensor, which openpilot's vehicle model is calibrated to). Both show up in the wheel sensor, so this slowly adds the
# difference between where the wheel should be by now and where it is.
CORRECTION_KI = 2.0  # 1/s, and twice that while the wheel is past the angle asked
CORRECTION_MAX_DEG, CORRECTION_BASE_DEG, CORRECTION_SHARE = 2.0, 0.5, 0.12  # at most 0.5 deg + 12% of the angle, and 2 deg
# m/s -> share of the correction; the rest is the driven boost. Below 22 mph the recordings have too little hands-off driving to
# show that the correction doesn't overshoot, so there the steering is the driven one. All of it from 25 mph.
CORRECTION_SPEED_BP, CORRECTION_SPEED_V = [9.84, 11.2], [0.0, 1.0]
RESPONSE_FRAMES = 4  # the wheel follows a command 40 ms later,
RESPONSE_BP, RESPONSE_V = [9.0, 13.0], [0.08, 0.12]  # then with this time constant (s), by speed (m/s)
CORRECTION_HAND_TORQUE, CORRECTION_HAND_RC = 60.0, 0.3  # column torque after this low-pass (s): a hand, so it holds still
CORRECTION_BLEED = 0.02  # share lost per frame while the driver is steering: gone in about a second


def boosted_angle(desired: float, v_ego: float) -> float:
  extra = desired * (float(np.interp(v_ego, BOOST_BP, BOOST_V)) - 1.0)
  return desired + float(np.clip(extra, -BOOST_MAX_DEG, BOOST_MAX_DEG))


def gain_ceiling(v_ego: float) -> float:
  return float(np.interp(v_ego, GAIN_CEILING_BP, GAIN_CEILING_V))


def lateral_request_allowed(control, state, angle_fault) -> bool:
  """Wind long lateral: the gas does not withdraw steering; brake, standstill, gear, faults and CAN health do."""
  return (control.enabled and state.canValid and not state.canTimeout and not state.standstill and
          state.gearShifter == GearShifter.drive and
          not (state.brakePressed or state.steerFaultTemporary or state.steerFaultPermanent or angle_fault))


class ModelRamp:
  """Spreads each 20 Hz model step over the control frames until the next one."""

  def __init__(self):
    self.history: deque[float] = deque([0.0] * RAMP_FRAMES, maxlen=RAMP_FRAMES)

  def reset(self, angle: float) -> None:
    self.history.extend([angle] * RAMP_FRAMES)

  def update(self, desired: float, v_ego: float) -> float:
    self.history.append(desired)
    share = float(np.interp(v_ego, RAMP_BP, RAMP_V))
    return desired + share * (sum(self.history) / RAMP_FRAMES - desired) if share > 0.0 else desired


class WheelCorrection:
  """Slow correction from the steering wheel sensor. Holds still when a hand is felt, the strength is low or a limit is hit."""

  def __init__(self):
    self.torque = FirstOrderFilter(0.0, CORRECTION_HAND_RC, DT_CTRL)
    self.expected = FirstOrderFilter(0.0, RESPONSE_V[0], DT_CTRL)
    self.history: deque[float] = deque([0.0] * RESPONSE_FRAMES, maxlen=RESPONSE_FRAMES)
    self.value = 0.0

  def reset(self, wheel: float) -> None:
    self.history.extend([wheel] * RESPONSE_FRAMES)
    self.expected.x = wheel
    self.value = 0.0

  def update(self, desired: float, wheel: float, v_ego: float, torque: float, pressed: bool, can_learn: bool) -> float:
    self.expected.update_alpha(float(np.interp(v_ego, RESPONSE_BP, RESPONSE_V)))
    last = self.expected.x
    expected = self.expected.update(self.history[0])
    self.history.append(desired)
    hand = abs(self.torque.update(torque)) >= CORRECTION_HAND_TORQUE
    # what a curve needed goes away with the curve, so it isn't left over when the wheel comes back
    if abs(last) > 1.0 and abs(expected) < abs(last) and expected * last > 0.0 and self.value * expected > 0.0:
      self.value *= expected / last
    if pressed:
      self.value *= 1.0 - CORRECTION_BLEED
    elif not hand and can_learn:
      error = expected - wheel
      self.value += CORRECTION_KI * (2.0 if error * expected < 0.0 else 1.0) * DT_CTRL * error
    limit = min(CORRECTION_BASE_DEG + CORRECTION_SHARE * abs(desired), CORRECTION_MAX_DEG)
    share = float(np.interp(v_ego, CORRECTION_SPEED_BP, CORRECTION_SPEED_V))
    self.value = float(np.clip(self.value, -limit * share, limit * share))
    return desired + self.value


class HandsOffStrength:
  """Strength added to the driven one while no hand is felt. Zero whenever the driven rule sees a hand."""

  def __init__(self):
    self.torque = FirstOrderFilter(0.0, HAND_TORQUE_RC, DT_CTRL)
    self.quiet_frames = 0
    self.extra = 0.0

  def reset(self) -> None:
    self.quiet_frames = 0
    self.extra = 0.0

  def update(self, raw_torque: float, pressed: bool, base: float, base_ceiling: float, last: float, v_ego: float) -> float:
    hand = pressed or abs(self.torque.update(raw_torque)) >= HAND_TORQUE or base < base_ceiling - 0.004
    self.quiet_frames = 0 if hand else self.quiet_frames + 1
    room = max(HANDS_OFF_CEILING - base, 0.0) * float(np.interp(v_ego, HANDS_OFF_SPEED_BP, HANDS_OFF_SPEED_V))
    if hand:
      self.extra = max(self.extra - HANDS_OFF_DOWN, 0.0)
    elif self.quiet_frames > HANDS_OFF_WAIT_FRAMES:
      self.extra += HANDS_OFF_UP
    self.extra = min(self.extra, room)
    if self.extra <= 0.0:
      return base
    # in the frame's own steps, never up by more than one of them per message, like the driven rule
    return max(base, min(int((base + self.extra) / 0.004 + 1e-6) * 0.004, last + 0.004))


class WindLateral:
  def __init__(self, CP, CAN):
    self.experiments = SteeringExperiments()  # set once by openpilot when a drive starts
    self.VM = VehicleModel(CP)
    self.params = CarControllerParams(CP)
    self.reference = AngleSteeringReference()
    self.recovery = AngleTxRecovery(0xCB, CAN.ECAN)
    self.torque_filter = FirstOrderFilter(0.0, TORQUE_FILTER_RC, DT_CTRL)
    self.apply_angle_last = 0.0
    self.gain_last = 0.0
    self.driven_gain = 0.0  # the strength without the hands-off experiment
    self.hands_off = HandsOffStrength()
    self.driver_override = False
    self.smooth = FirstOrderFilter(0.0, 0.0, DT_CTRL)
    self.ramp = ModelRamp()
    self.correction = WheelCorrection()
    self.limited = False  # the last angle was held back by a limit
    self.raw: RawSteering | None = None  # the raw steering test, attached by openpilot only while one is chosen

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
      self.driven_gain = 0.0

    if self.raw is not None:
      raw_active = self._raw_step(self.raw, CC, CS, now_nanos, rejected)
      if raw_active is not None:
        return raw_active

    safety_speed = max(out.vEgoRaw - 1.0, 1.0)
    bound = min(get_max_angle_vm(safety_speed, self.VM, self.params), WIND_TARGET_ANGLE_MAX)
    active = bool(lateral_request_allowed(CC, out, CS.angle_steering_fault) and CC.latActive and not self.driver_override and
                  abs(measured) <= bound and abs(self.apply_angle_last) <= bound)

    desired = float(np.clip(CC.actuators.steeringAngleDeg, -WIND_TARGET_ANGLE_MAX, WIND_TARGET_ANGLE_MAX))
    if not self.experiments.wheel_correction:
      desired = self._correct_reference(desired, active, CS, CC, bound, rejected, now_nanos)
      desired = boosted_angle(desired, out.vEgoRaw) if active else desired
    elif active:
      share = float(np.interp(out.vEgoRaw, CORRECTION_SPEED_BP, CORRECTION_SPEED_V))
      desired += (1.0 - share) * (boosted_angle(desired, out.vEgoRaw) - desired)
    # the ramp (command cap only), then light smoothing below 10 mph; both start from where the wheel is whenever the request (re)starts
    if active and not rejected:
      if self.experiments.command_cap:
        desired = self.ramp.update(desired, out.vEgoRaw)
      self.smooth.update_alpha(float(np.interp(out.vEgoRaw, SMOOTH_BP, SMOOTH_V)))
      desired = self.smooth.update(desired)
      if self.experiments.wheel_correction:
        full_strength = self.gain_last >= gain_ceiling(out.vEgoRaw) - 0.1
        desired = self.correction.update(desired, out.steeringAngleDeg, out.vEgoRaw, out.steeringTorque, out.steeringPressed,
                                         full_strength and not self.limited)
    else:
      self.correction.reset(out.steeringAngleDeg)
      self.smooth.x = measured
      self.ramp.reset(measured)
    angle = apply_steer_angle_limits_vm(desired, self.apply_angle_last, out.vEgoRaw, measured, active, self.params, self.VM)
    angle = apply_steer_angle_limits_vm(angle or desired, self.apply_angle_last, out.vEgoRaw, measured, active,
                                        self.params, self.VM)
    if active:
      max_rate = CAPPED_ANGLE_RATE if self.experiments.command_cap else self.params.ANGLE_LIMITS.MAX_ANGLE_RATE
      delta = min(get_max_angle_delta_vm(safety_speed, self.VM, self.params), max_rate)
      angle = float(np.clip(angle, self.apply_angle_last - delta, self.apply_angle_last + delta))
    self.apply_angle_last = apply_steer_angle_limits_vm(angle, self.apply_angle_last, safety_speed, measured, active,
                                                        self.params, self.VM)
    self.limited = abs(self.apply_angle_last - desired) > 0.1
    last_gain = self.gain_last
    self.driven_gain = angle_torque_reduction_gain(self._driver_torque(out, active), out.vEgoRaw, active, self.driven_gain,
                                                   high_speed_ceiling=gain_ceiling(out.vEgoRaw))
    self.gain_last = self.driven_gain
    if self.experiments.hands_off_strength:
      if active:
        self.gain_last = self.hands_off.update(out.steeringTorque, out.steeringPressed, self.driven_gain,
                                                gain_ceiling(out.vEgoRaw), last_gain, out.vEgoRaw)
      else:
        self.hands_off.reset()
    return active

  def _raw_step(self, raw: RawSteering, CC, CS, now_nanos: int, rejected: bool) -> bool | None:
    """The raw steering test's command goes to the frame as it is. None: no run is on, so the steering below goes on."""
    out, measured = CS.out, CS.angle_steering_angle
    allowed = lateral_request_allowed(CC, out, CS.angle_steering_fault) and CC.latActive and not self.driver_override
    try:
      command = raw.step(RawInput(now_ns=now_nanos, allowed=bool(allowed), wheel=measured, v_ego=out.vEgoRaw, torque=out.steeringTorque,
                                  pressed=out.steeringPressed, fault=CS.angle_steering_fault, rejected=rejected, sent_angle=self.apply_angle_last))
    except Exception:
      carlog.exception("raw steering test removed")
      self.raw = None
      command = RawCommand(False, 0, 0)  # let go for this step, then steer normally
    if command is None:
      return None
    limit = self.params.ANGLE_LIMITS.STEER_ANGLE_MAX
    self.apply_angle_last = command.angle / ANGLE_STEPS if command.active else float(np.clip(measured, -limit, limit))
    self.gain_last = self.driven_gain = command.strength / STRENGTH_STEPS if command.active else 0.0
    # the normal steering starts again from here, not from what it remembers
    self.reference.reset()
    self.hands_off.reset()
    self.correction.reset(out.steeringAngleDeg)
    self.smooth.x = self.apply_angle_last
    self.ramp.reset(self.apply_angle_last)
    self.limited = False
    return command.active

  def _driver_torque(self, out, active) -> float:
    """Driver torque for the strength. With the torque filter: raw when the driver is on the wheel, else lightly filtered."""
    raw = out.steeringTorque
    filtered = self.torque_filter.update(raw)
    if not self.experiments.torque_filter or not active or out.steeringPressed or abs(raw) >= self.params.STEER_THRESHOLD:
      return raw
    return raw + float(np.interp(out.vEgoRaw, TORQUE_FILTER_BP, TORQUE_FILTER_V)) * (filtered - raw)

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
