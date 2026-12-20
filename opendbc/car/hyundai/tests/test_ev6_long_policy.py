import unittest

from opendbc.car import DT_CTRL, structs
from opendbc.car.hyundai import ev6_long_policy as policy_mod
from opendbc.car.hyundai.ev6_long_policy import (AccelRequest, BlindspotWarningState, StopState, WindLongPolicy,
                                                 jerk_limited_integrator, update_blindspot_warning, update_stop_latch)

LongCtrlState = structs.CarControl.Actuators.LongControlState


class TestTuningConstants(unittest.TestCase):
  def test_smoothing_steps(self):
    self.assertAlmostEqual(policy_mod.DECEL_STEP, 0.36)
    self.assertAlmostEqual(policy_mod.ACCEL_STEP, 0.144)

  def test_stop_sequence_values(self):
    self.assertAlmostEqual(policy_mod.STOP_REQUEST_SPEED, 0.2)
    self.assertAlmostEqual(policy_mod.STOP_SOFT_SPEED, 0.5)
    self.assertAlmostEqual(policy_mod.STOP_ACCEL, -0.5)
    self.assertEqual(policy_mod.STANDSTILL_DELAY_FRAMES, 178)
    self.assertEqual(policy_mod.STOP_RELEASE_DELAY_FRAMES, 6)
    self.assertAlmostEqual(policy_mod.SENDER_ACCEL_MAX, 2.0)
    self.assertAlmostEqual(policy_mod.ACCEL_MAX_TAKEOFF, 3.5)


class TestStopLatch(unittest.TestCase):
  def test_no_latch_while_still_moving(self):
    state = update_stop_latch(StopState(), True, True, 2.0)
    self.assertFalse(state.stop_request)

  def test_latches_at_request_speed(self):
    state = update_stop_latch(StopState(), True, True, 0.2)
    self.assertTrue(state.stop_request)
    self.assertFalse(state.cruise_standstill)

  def test_cruise_standstill_after_178_frames(self):
    state = StopState()
    for call in range(1, 180):
      state = update_stop_latch(state, True, True, 0.0)
      if call < 179:
        self.assertFalse(state.cruise_standstill, call)
    self.assertTrue(state.cruise_standstill)

  def test_release_holds_stop_request_six_frames(self):
    state = update_stop_latch(StopState(), True, True, 0.0)
    released = []
    for _ in range(7):
      state = update_stop_latch(state, True, False, 0.0)
      released.append(state.stop_request)
    self.assertEqual(released, [True] * 6 + [False])

  def test_disabled_clears_latch(self):
    state = update_stop_latch(StopState(stop_request=True, cruise_standstill=True, stop_request_frames=200), False, True, 0.0)
    self.assertEqual(state, StopState())


class TestJerkLimitedIntegrator(unittest.TestCase):
  def test_step_bounded_by_jerk(self):
    out = jerk_limited_integrator(2.0, 0.0, 2.4, 5.0)
    self.assertAlmostEqual(out, 2.4 * DT_CTRL * 5.0)

  def test_lower_jerk_used_when_decelerating(self):
    out = jerk_limited_integrator(-2.0, 0.0, 2.4, 1.0)
    self.assertAlmostEqual(out, -1.0 * DT_CTRL * 5.0)


class TestAccelRequest(unittest.TestCase):
  def test_inactive_outputs_zero(self):
    policy = WindLongPolicy()
    req = policy.accel_request(0, active=False, override=False, accel=1.0, speed=5.0, measured_accel=0.0,
                               control_state=LongCtrlState.pid, last_sent_accel=0.5)
    self.assertEqual(req, AccelRequest(0.0, False, 1.0, 1.0))

  def test_gas_override_outputs_zero(self):
    policy = WindLongPolicy()
    req = policy.accel_request(0, active=True, override=True, accel=1.0, speed=5.0, measured_accel=0.0,
                               control_state=LongCtrlState.pid, last_sent_accel=0.5)
    self.assertEqual(req.accel, 0.0)

  def test_rising_accel_is_jerk_limited(self):
    policy = WindLongPolicy()
    req = policy.accel_request(0, active=True, override=False, accel=2.0, speed=0.0, measured_accel=0.0,
                               control_state=LongCtrlState.pid, last_sent_accel=0.0)
    self.assertAlmostEqual(req.accel, 2.4 * DT_CTRL * 5.0)  # first 20 Hz step at 2.4 m/s^3 upper jerk

  def test_falling_accel_is_rate_limited(self):
    policy = WindLongPolicy()
    req = policy.accel_request(1, active=True, override=False, accel=-1.0, speed=5.0, measured_accel=0.0,
                               control_state=LongCtrlState.pid, last_sent_accel=1.0)
    self.assertAlmostEqual(req.accel, 1.0 - policy_mod.DECEL_STEP)


class TestSccCommand(unittest.TestCase):
  def test_pre_stop_clamp_limits_braking_below_half_metre_per_second(self):
    policy = WindLongPolicy()
    cmd = policy.scc_command(enabled=True, override=False, stopping=True, speed=0.3, accel=-2.0,
                             control_state=LongCtrlState.stopping, actuator_accel=-2.0, standstill=False)
    self.assertAlmostEqual(cmd.accel, -0.5)
    self.assertFalse(cmd.stop_request)
    self.assertIsNone(cmd.stop_accel)

  def test_disabled_sends_zero_and_resets(self):
    policy = WindLongPolicy()
    cmd = policy.scc_command(enabled=False, override=False, stopping=False, speed=5.0, accel=1.0,
                             control_state=LongCtrlState.off, actuator_accel=1.0, standstill=False)
    self.assertEqual(cmd.accel, 0.0)
    self.assertFalse(cmd.stop_request)
    self.assertEqual(cmd.jerk_lower, 1.0)
    self.assertEqual(cmd.jerk_upper, 1.0)

  def test_gas_override_sends_zero_without_stop_request(self):
    policy = WindLongPolicy()
    cmd = policy.scc_command(enabled=True, override=True, stopping=True, speed=0.1, accel=-1.0,
                             control_state=LongCtrlState.stopping, actuator_accel=-1.0, standstill=False)
    self.assertEqual(cmd.accel, 0.0)
    self.assertFalse(cmd.stop_request)
    self.assertIsNone(cmd.stop_accel)

  def test_brake_held_under_stop_request_until_standstill(self):
    policy = WindLongPolicy()
    policy.scc_command(enabled=True, override=False, stopping=True, speed=0.15, accel=-1.0,
                       control_state=LongCtrlState.stopping, actuator_accel=-2.0, standstill=False)
    cmd = policy.scc_command(enabled=True, override=False, stopping=True, speed=0.1, accel=-1.0,
                             control_state=LongCtrlState.stopping, actuator_accel=-2.0, standstill=False)
    self.assertTrue(cmd.stop_request)
    self.assertIsNotNone(cmd.stop_accel)
    self.assertAlmostEqual(cmd.stop_accel or 0.0, -0.5)
    self.assertEqual(cmd.accel, 0.0)

    cmd = policy.scc_command(enabled=True, override=False, stopping=True, speed=0.0, accel=-1.0,
                             control_state=LongCtrlState.stopping, actuator_accel=-2.0, standstill=True)
    self.assertIsNone(cmd.stop_accel)
    self.assertEqual(cmd.accel, 0.0)

  def test_stop_accel_is_gentle_even_when_openpilot_asks_more(self):
    policy = WindLongPolicy()
    policy.scc_command(enabled=True, override=False, stopping=True, speed=0.1, accel=-1.0,
                       control_state=LongCtrlState.stopping, actuator_accel=-3.0, standstill=False)
    cmd = policy.scc_command(enabled=True, override=False, stopping=True, speed=0.1, accel=-1.0,
                             control_state=LongCtrlState.stopping, actuator_accel=-3.0, standstill=False)
    self.assertIsNotNone(cmd.stop_accel)
    self.assertAlmostEqual(cmd.stop_accel or 0.0, -0.5)
    cmd = policy.scc_command(enabled=True, override=False, stopping=True, speed=0.1, accel=-1.0,
                             control_state=LongCtrlState.stopping, actuator_accel=0.3, standstill=False)
    self.assertIsNotNone(cmd.stop_accel)
    self.assertAlmostEqual(cmd.stop_accel or 0.0, 0.0)


class TestFullStopSequence(unittest.TestCase):
  """Approach at 3 m/s, latch, held stop, standstill, then release when the planner leaves stopping."""

  def _run(self, steps_held: int):
    policy = WindLongPolicy()
    v = 3.0
    dt = 0.02  # 50 Hz SCC frames; the accel request runs at the 100 Hz tick (frame = 2 * k)
    sent = []
    latch_step = None
    for k in range(4000):
      frame = 2 * k
      standstill = v <= 0.0
      req = policy.accel_request(frame, active=True, override=False, accel=-1.2, speed=v, measured_accel=0.0,
                                 control_state=LongCtrlState.stopping, last_sent_accel=sent[-1][0] if sent else 0.0)
      cmd = policy.scc_command(enabled=True, override=False, stopping=req.stopping, speed=v, accel=req.accel,
                               control_state=LongCtrlState.stopping, actuator_accel=-1.2, standstill=standstill)
      if cmd.stop_request and latch_step is None:
        latch_step = k
        self.assertLessEqual(v, 0.2 + 1e-6)
      applied = cmd.stop_accel if cmd.stop_accel is not None else cmd.accel
      sent.append((applied, cmd.stop_request, cmd.cruise_standstill, v))
      v = max(0.0, v + applied * dt)
      if latch_step is not None and k - latch_step >= steps_held:
        break
    return sent, latch_step

  def test_approach_hold_standstill(self):
    sent, latch_step = self._run(steps_held=400)
    self.assertIsNotNone(latch_step)
    # approach: the smoothed request brakes before any latch
    self.assertTrue(all(not stop for _, stop, _, _ in sent[:latch_step]))
    self.assertLess(min(a for a, _, _, _ in sent[:latch_step]), -0.5)
    # held: gentle -0.5 m/s^2 under StopReq until the car is still
    held = [a for a, stop, _, v in sent[latch_step:] if stop and v > 0.0]
    self.assertTrue(held)
    self.assertTrue(all(abs(a + 0.5) < 1e-6 for a in held))
    # standstill: CRUISE_STANDSTILL only after 178 frames of StopReq, and it is not set before
    standstill_steps = [i for i, (_, _, cs, _) in enumerate(sent) if cs]
    self.assertTrue(standstill_steps)
    self.assertGreaterEqual(standstill_steps[0] - latch_step, 177)
    self.assertLessEqual(standstill_steps[0] - latch_step, 179)

  def test_release_after_leaving_stopping_is_six_frames(self):
    policy = WindLongPolicy()
    policy.scc_command(enabled=True, override=False, stopping=True, speed=0.1, accel=-1.0,
                       control_state=LongCtrlState.stopping, actuator_accel=-1.0, standstill=False)
    held = []
    for _ in range(8):
      cmd = policy.scc_command(enabled=True, override=False, stopping=False, speed=0.0, accel=-1.0,
                               control_state=LongCtrlState.starting, actuator_accel=0.0, standstill=True)
      held.append(cmd.stop_request)
    self.assertEqual(held, [True] * 6 + [False, False])


class TestBlindspotWarning(unittest.TestCase):
  def test_no_warning_without_blinker(self):
    state = BlindspotWarningState()
    out = update_blindspot_warning(state, escalated=True, blinker=False)
    self.assertFalse(out.mirror_lamp_active)
    self.assertFalse(out.sound_active)

  def test_one_chime_per_escalation_while_blinking(self):
    state = BlindspotWarningState()
    sounds = [update_blindspot_warning(state, escalated=True, blinker=True).sound_active for _ in range(40)]
    self.assertTrue(sounds[0])
    self.assertEqual(sum(sounds), policy_mod.BLINDSPOT_WARNING_SOUND_SAMPLES)
    self.assertFalse(any(sounds[policy_mod.BLINDSPOT_WARNING_SOUND_SAMPLES:]))

  def test_mirror_lamp_flashes_during_escalation(self):
    state = BlindspotWarningState()
    lamps = [update_blindspot_warning(state, escalated=True, blinker=True).mirror_lamp_active for _ in range(40)]
    self.assertTrue(any(lamps))
    self.assertFalse(all(lamps))


if __name__ == "__main__":
  unittest.main()
