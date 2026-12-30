import math
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.car import structs
from opendbc.car.hyundai.angle_tx_recovery import AngleTxRecovery
from opendbc.car.hyundai.ev6_hda2 import angle_torque_reduction_gain
from opendbc.car.hyundai.ev6_long_lateral import (BOOST_MAX_DEG, RAMP_FRAMES, WIND_MAX_ANGLE_RATE, WIND_TARGET_ANGLE_MAX,
                                                   ModelRamp, WindLateral, boosted_angle, lateral_request_allowed)
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.tests.test_ev6_long_profile import wind_cp
from opendbc.car.hyundai.ev6_long_lateral import GAIN_CEILING_BP, GAIN_CEILING_V

GearShifter = structs.CarState.GearShifter
NS = 1_000_000_000


def make_cs(*, v_ego=20.0, angle=0.0, reference=None, gas=False, brake=False, torque=0.0, gear=GearShifter.drive,
            standstill=False, can_valid=True, fault=False):
  out = structs.CarState.new_message()
  out.vEgo = out.vEgoRaw = v_ego
  out.steeringAngleDeg = angle
  out.steeringTorque = torque
  out.gasPressed = gas
  out.brakePressed = brake
  out.gearShifter = gear
  out.standstill = standstill
  out.canValid = can_valid
  out.canTimeout = False
  out.steerFaultTemporary = False
  out.steerFaultPermanent = False
  return SimpleNamespace(out=out, angle_steering_angle=angle, angle_steering_fault=fault, angle_reference=reference)


def make_cc(*, enabled=True, lat=True, angle_deg=0.0, curvature=0.0):
  cc = structs.CarControl.new_message()
  cc.enabled = enabled
  cc.latActive = lat
  cc.actuators.steeringAngleDeg = angle_deg
  cc.actuators.curvature = curvature
  return cc


def wind_lateral():
  CP = wind_cp()
  return WindLateral(CP, CanBus(CP))


class TestLateralRequest(unittest.TestCase):
  def test_gas_keeps_lateral(self):
    cs = make_cs(gas=True)
    self.assertTrue(lateral_request_allowed(make_cc(), cs.out, False))

  def test_brake_withdraws_lateral(self):
    self.assertFalse(lateral_request_allowed(make_cc(), make_cs(brake=True).out, False))

  def test_failure_paths_withdraw_lateral(self):
    cc = make_cc()
    self.assertFalse(lateral_request_allowed(make_cc(enabled=False), make_cs().out, False))
    self.assertFalse(lateral_request_allowed(cc, make_cs(standstill=True).out, False))
    self.assertFalse(lateral_request_allowed(cc, make_cs(gear=GearShifter.park).out, False))
    self.assertFalse(lateral_request_allowed(cc, make_cs(can_valid=False).out, False))
    self.assertFalse(lateral_request_allowed(cc, make_cs().out, True))  # angle fault


class TestWindLateralCommand(unittest.TestCase):
  def test_model_angle_is_not_filtered_above_10_mph(self):
    lat = wind_lateral()
    # 5 m/s: no smoothing and no boost yet, so a model step is complete when the next model output is due
    for frame in range(1, RAMP_FRAMES + 1):
      self.assertTrue(lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=5.0), frame * 10_000_000, frame=frame))
      self.assertAlmostEqual(lat.apply_angle_last, 3.0 * frame / RAMP_FRAMES, places=3)

  def test_command_is_smoothed_below_10_mph(self):
    lat = wind_lateral()
    # 3 m/s: a 0.2 s first-order filter, starting from the measured wheel angle (0)
    lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=2.0), 0, frame=1)
    self.assertAlmostEqual(lat.apply_angle_last, 3.0 / RAMP_FRAMES * 0.01 / 0.21, places=3)
    for frame in range(2, 100):
      lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=2.0), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat.apply_angle_last, 3.0, delta=0.05)  # settles on the model angle within ~1 s

  def test_smoothing_restarts_from_the_measured_angle(self):
    lat = wind_lateral()
    lat.update(make_cc(lat=False, angle_deg=0.0), make_cs(v_ego=2.0, angle=10.0), 0, frame=1)
    lat.update(make_cc(angle_deg=10.0), make_cs(v_ego=2.0, angle=10.0), 10_000_000, frame=2)
    self.assertAlmostEqual(lat.apply_angle_last, 10.0, places=3)  # no jump toward zero on (re)activation

  def test_boost_by_speed(self):
    self.assertEqual(boosted_angle(4.0, 5.0), 4.0)  # none below 8 m/s
    self.assertAlmostEqual(boosted_angle(4.0, 15.0), 4.2)
    self.assertAlmostEqual(boosted_angle(-4.0, 30.0), -4.32)
    self.assertAlmostEqual(boosted_angle(50.0, 30.0), 50.0 + BOOST_MAX_DEG)  # capped
    self.assertAlmostEqual(boosted_angle(-50.0, 30.0), -50.0 - BOOST_MAX_DEG)

  def test_freeway_command_settles_boosted(self):
    lat = wind_lateral()
    for frame in range(1, 300):
      lat.update(make_cc(angle_deg=4.0), make_cs(v_ego=30.0, angle=lat.apply_angle_last), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat.apply_angle_last, 4.32, places=2)

  def test_gain_ceiling_rises_at_freeway_speed(self):
    lat = wind_lateral()
    for frame in range(1, 400):
      lat.update(make_cc(angle_deg=0.0), make_cs(v_ego=30.0), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat.gain_last, 0.948, places=3)  # 0.95 quantized down to 0.004 steps; panda allows up to 1.0
    lat2 = wind_lateral()
    for frame in range(1, 400):
      lat2.update(make_cc(angle_deg=0.0), make_cs(v_ego=15.0), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat2.gain_last, 0.848, places=3)

  def test_driver_torque_still_lowers_the_freeway_gain(self):
    self.assertLess(angle_torque_reduction_gain(400.0, 30.0, True, 0.95, high_speed_ceiling=0.95), 0.95)

  def test_stock_profile_gain_unchanged(self):
    self.assertAlmostEqual(angle_torque_reduction_gain(0.0, 30.0, True, 0.85), 0.848, places=3)

  def test_command_rate_stays_below_the_mdps_step_check(self):
    self.assertLess(WIND_MAX_ANGLE_RATE, 2.33)
    for v_ego in (3.0, 5.0, 6.0, 7.0, 9.0):  # the vehicle model alone allows up to 5 deg/frame and more here
      for sign in (1, -1):
        lat = wind_lateral()
        last, steps = 0.0, []
        for frame in range(1, 60):
          angle = sign * (100.0 if frame < 30 else -100.0)
          lat.update(make_cc(angle_deg=angle), make_cs(v_ego=v_ego, angle=last), frame * 10_000_000, frame=frame)
          steps.append(abs(round(lat.apply_angle_last, 1) - round(last, 1)))  # as sent, in 0.1 deg
          last = lat.apply_angle_last
        self.assertLess(max(steps), 2.33)
        if v_ego == 5.0:
          self.assertAlmostEqual(max(steps), WIND_MAX_ANGLE_RATE, places=3)  # the cap is what binds

  def test_model_steps_become_a_straight_line(self):
    lat = wind_lateral()
    sent = []
    for frame in range(1, 101):
      model = 5.0 * ((frame - 1) // 5)  # 5 deg per 20 Hz model output: 100 deg/s
      lat.update(make_cc(angle_deg=model), make_cs(v_ego=5.0), frame * 10_000_000, frame=frame)
      sent.append(lat.apply_angle_last)
    for a, b in zip(sent[10:], sent[11:], strict=False):
      self.assertAlmostEqual(b - a, 1.0, places=3)

  def test_ramp_fades_out_by_34_mph(self):
    ramp = ModelRamp()
    self.assertAlmostEqual(ramp.update(5.0, 5.0), 1.0)
    ramp.reset(0.0)
    self.assertAlmostEqual(ramp.update(5.0, 13.0), 3.0)
    ramp.reset(0.0)
    self.assertEqual(ramp.update(5.0, 15.0), 5.0)  # the model angle itself

  def test_ramp_restarts_from_the_measured_angle(self):
    lat = wind_lateral()
    for frame in range(1, 10):
      lat.update(make_cc(angle_deg=-40.0), make_cs(v_ego=5.0, angle=-40.0), frame * 10_000_000, frame=frame)
    lat.update(make_cc(lat=False), make_cs(v_ego=5.0, angle=30.0), 100_000_000, frame=10)
    lat.update(make_cc(angle_deg=30.0), make_cs(v_ego=5.0, angle=30.0), 110_000_000, frame=11)
    self.assertAlmostEqual(lat.apply_angle_last, 30.0, places=3)  # nothing left of the earlier turn

  def test_vehicle_model_rate_binds_at_speed(self):
    lat = wind_lateral()
    lat.update(make_cc(angle_deg=100.0), make_cs(v_ego=20.0), 0, frame=1)
    self.assertLess(lat.apply_angle_last, 1.0)  # ~0.29 deg/frame at 20 m/s from the EV6 model

  def test_target_bounded_at_175(self):
    self.assertEqual(WIND_TARGET_ANGLE_MAX, 175.0)
    lat = wind_lateral()
    for frame in range(60):
      lat.update(make_cc(angle_deg=500.0), make_cs(v_ego=20.0, angle=0.0), frame * 10_000_000, frame=frame)
    self.assertLessEqual(lat.apply_angle_last, WIND_TARGET_ANGLE_MAX + 1e-6)

  def _strengths(self, torque, v_ego, frames=300):
    """Strength per frame after 4 s of quiet driving; torque(i) is the sensor reading on frame i."""
    lat = wind_lateral()
    out, over = [], 0
    for i in range(-400, frames):
      raw = torque(i) if i >= 0 else 0.0
      over = min(max(over + (1 if abs(raw) > 250 else -1), 0), 11)  # CarState.update_steering_pressed
      cs = make_cs(v_ego=v_ego, torque=raw)
      cs.out.steeringPressed = over > 5
      lat.update(make_cc(angle_deg=0.0), cs, (i + 401) * 10_000_000, frame=i + 401)
      if i >= 0:
        out.append(lat.gain_last)
    return out

  @staticmethod
  def _unfiltered(torque, v_ego, frames=300):
    ceiling = float(np.interp(v_ego, GAIN_CEILING_BP, GAIN_CEILING_V))
    out, gain = [], round(ceiling / 0.004 - 0.5) * 0.004
    for i in range(frames):
      gain = angle_torque_reduction_gain(torque(i), v_ego, True, gain, high_speed_ceiling=ceiling)
      out.append(gain)
    return out

  def test_sensor_shake_keeps_the_strength(self):
    def shake(i):
      return 160.0 * math.sin(2 * math.pi * 6 * i / 100)
    self.assertLess(min(self._unfiltered(shake, 12.0)), 0.80)
    self.assertGreater(min(self._strengths(shake, 12.0)), 0.84)

  def test_light_steady_push_still_lowers_the_strength(self):
    new, old = self._strengths(lambda i: 200.0, 12.0), self._unfiltered(lambda i: 200.0, 12.0)
    self.assertAlmostEqual(new[-1], old[-1], places=3)
    reach = [next(i for i, g in enumerate(x) if g < 0.61) for x in (new, old)]
    self.assertLessEqual(reach[0] - reach[1], 6)  # at most 60 ms later

  def test_hard_push_is_not_delayed(self):
    self.assertEqual(self._strengths(lambda i: 500.0, 12.0), self._unfiltered(lambda i: 500.0, 12.0))

  def test_no_torque_filter_from_45_mph(self):
    def push(i):
      return 150.0 + 80.0 * math.sin(2 * math.pi * 6 * i / 100)
    self.assertEqual(self._strengths(push, 20.2), self._unfiltered(push, 20.2))

  def test_brake_inactive_and_neutral_angle(self):
    lat = wind_lateral()
    active = lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=20.0, brake=True), 0, frame=1)
    self.assertFalse(active)

  def test_gas_keeps_request_active(self):
    lat = wind_lateral()
    self.assertTrue(lat.update(make_cc(angle_deg=2.0), make_cs(v_ego=20.0, gas=True), 0, frame=1))

  def test_not_lat_active_is_inactive(self):
    lat = wind_lateral()
    self.assertFalse(lat.update(make_cc(lat=False, angle_deg=2.0), make_cs(v_ego=20.0), 0, frame=1))

  def test_gain_ramps_up_by_step(self):
    lat = wind_lateral()
    for frame in range(1, 11):
      lat.update(make_cc(angle_deg=0.0), make_cs(v_ego=20.0, torque=0.0), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat.gain_last, 0.04, places=6)

  def test_reference_not_applied_below_23_mps(self):
    lat = wind_lateral()
    reference = (1_000_000_000, 0.5, 0.2)
    lat.update(make_cc(angle_deg=2.0), make_cs(v_ego=15.0, reference=reference), 1 * NS, frame=1)
    self.assertEqual(lat.reference.offset, 0.0)

  def test_rejection_snaps_to_measured_angle(self):
    lat = wind_lateral()
    lat.recovery.pending_frame = 7
    lat.recovery.pending_sent_ns = lat.recovery.clock()
    lat.update(make_cc(angle_deg=2.0), make_cs(v_ego=7.0, angle=2.0), 0, frame=7)  # below the boost and smoothing
    self.assertAlmostEqual(lat.apply_angle_last, 2.0, places=3)
    self.assertEqual(lat.recovery.pending_frame, -1)


class TestAngleTxRecovery(unittest.TestCase):
  def setUp(self):
    self.now = 0
    self.rec = AngleTxRecovery(0xCB, 1, clock=lambda: self.now)

  def _cmd(self, level=2, angle=1.0):
    data = bytearray(24)
    data[3] = (level << 4) & 0xF0
    data[4] = int(angle * 10) & 0xFF
    return bytes(data)

  def test_only_active_level_two_frames_are_recorded(self):
    self.rec.record([(0xCB, self._cmd(level=2), 1)], frame=10)
    self.rec.record([(0xCB, self._cmd(level=1), 1)], frame=11)
    self.rec.record([(0xCB, self._cmd(level=2), 0)], frame=12)  # wrong bus
    self.assertEqual(len(self.rec.sent), 1)

  def test_exact_echo_within_window_is_rejection_once(self):
    cmd = self._cmd()
    self.rec.record([(0xCB, cmd, 1)], frame=10)
    self.rec.observe([(5, [(0xCB, cmd, 1 + 0xC0)])], frame=12)
    self.assertTrue(self.rec.take_rejection(12))
    self.assertFalse(self.rec.take_rejection(12))

  def test_echo_after_three_frames_is_not_a_match(self):
    cmd = self._cmd()
    self.rec.record([(0xCB, cmd, 1)], frame=10)
    self.rec.observe([(5, [(0xCB, cmd, 1 + 0xC0)])], frame=14)
    self.assertFalse(self.rec.take_rejection(14))

  def test_echo_after_thirty_ms_is_not_a_match(self):
    cmd = self._cmd()
    self.rec.record([(0xCB, cmd, 1)], frame=10)
    self.now = 31_000_000
    self.rec.observe([(5, [(0xCB, cmd, 1 + 0xC0)])], frame=11)
    self.assertFalse(self.rec.take_rejection(11))

  def test_different_payload_or_bus_does_not_match(self):
    cmd = self._cmd(angle=1.0)
    self.rec.record([(0xCB, cmd, 1)], frame=10)
    self.rec.observe([(5, [(0xCB, self._cmd(angle=2.0), 1 + 0xC0)])], frame=11)
    self.rec.observe([(6, [(0xCB, cmd, 1)])], frame=11)  # our own bus is not an echo
    self.assertFalse(self.rec.take_rejection(11))

  def test_stale_packet_stamp_is_ignored(self):
    cmd = self._cmd()
    self.rec.record([(0xCB, cmd, 1)], frame=10)
    self.rec.last_packet_ns = 10
    self.rec.observe([(5, [(0xCB, cmd, 1 + 0xC0)])], frame=11)
    self.assertFalse(self.rec.take_rejection(11))


if __name__ == "__main__":
  unittest.main()
