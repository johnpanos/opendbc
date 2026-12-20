import unittest
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.car.hyundai.angle_tx_recovery import AngleTxRecovery
from opendbc.car.hyundai.ev6_long_lateral import WIND_TARGET_ANGLE_MAX, WindLateral, lateral_request_allowed
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.tests.test_ev6_long_profile import wind_cp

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
  def test_model_angle_is_not_filtered(self):
    lat = wind_lateral()
    # 3 m/s: the EV6 vehicle model allows ~9.5 deg per frame, so the model's 3 deg passes straight through
    active = lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=3.0), 0, frame=1)
    self.assertTrue(active)
    self.assertAlmostEqual(lat.apply_angle_last, 3.0, places=3)

  def test_rate_limited_to_five_degrees_per_frame(self):
    lat = wind_lateral()
    lat.update(make_cc(angle_deg=100.0), make_cs(v_ego=3.0), 0, frame=1)
    self.assertAlmostEqual(lat.apply_angle_last, 5.0, places=3)  # 5 deg/frame cap binds below ~9.5 deg/frame of the VM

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
    lat.update(make_cc(angle_deg=2.0), make_cs(v_ego=20.0, angle=2.0), 0, frame=7)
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
