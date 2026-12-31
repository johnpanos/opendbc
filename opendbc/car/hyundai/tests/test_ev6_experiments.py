"""The EV6 steering experiments, alone and together. With all of them off, test_ev6_long_lateral.py is the driven tune's own test."""
import itertools
import math
import random
import unittest

from opendbc.car.hyundai.ev6_experiments import SteeringExperiments
from opendbc.car.hyundai.ev6_hda2 import angle_torque_reduction_gain
from opendbc.car.hyundai.ev6_long_lateral import (BOOST_MAX_DEG, CORRECTION_MAX_DEG, CAPPED_ANGLE_RATE, HANDS_OFF_CEILING, RAMP_FRAMES,
                                                   WIND_TARGET_ANGLE_MAX, ModelRamp)
from opendbc.car.hyundai.tests.test_ev6_long_lateral import make_cc, make_cs, wind_lateral

ALL = [SteeringExperiments(*x) for x in itertools.product((False, True), repeat=4)]


def lateral(**kwargs):
  lat = wind_lateral()
  lat.experiments = SteeringExperiments(**kwargs)
  return lat


class TestDefaults(unittest.TestCase):
  def test_everything_is_off(self):
    self.assertEqual(wind_lateral().experiments, SteeringExperiments(False, False, False, False))


class TestCommandCap(unittest.TestCase):
  def test_a_model_step_is_complete_when_the_next_one_is_due(self):
    lat = lateral(command_cap=True)
    for frame in range(1, RAMP_FRAMES + 1):
      self.assertTrue(lat.update(make_cc(angle_deg=3.0), make_cs(v_ego=5.0), frame * 10_000_000, frame=frame))
      self.assertAlmostEqual(lat.apply_angle_last, 3.0 * frame / RAMP_FRAMES, places=3)

  def test_model_steps_become_a_straight_line(self):
    lat, sent = lateral(command_cap=True), []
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
    lat = lateral(command_cap=True)
    for frame in range(1, 10):
      lat.update(make_cc(angle_deg=-40.0), make_cs(v_ego=5.0, angle=-40.0), frame * 10_000_000, frame=frame)
    lat.update(make_cc(lat=False), make_cs(v_ego=5.0, angle=30.0), 100_000_000, frame=10)
    lat.update(make_cc(angle_deg=30.0), make_cs(v_ego=5.0, angle=30.0), 110_000_000, frame=11)
    self.assertAlmostEqual(lat.apply_angle_last, 30.0, places=3)  # nothing left of the earlier turn


class TestTorqueFilter(unittest.TestCase):
  def _strengths(self, torque, v_ego, frames=300, **kwargs):
    """Strength per frame after 4 s of quiet driving; torque(i) is the sensor reading on frame i."""
    lat, out, over = lateral(**kwargs), [], 0
    for i in range(-400, frames):
      raw = torque(i) if i >= 0 else 0.0
      over = min(max(over + (1 if abs(raw) > 250 else -1), 0), 11)  # CarState.update_steering_pressed
      cs = make_cs(v_ego=v_ego, torque=raw)
      cs.out.steeringPressed = over > 5
      lat.update(make_cc(angle_deg=0.0), cs, (i + 401) * 10_000_000, frame=i + 401)
      if i >= 0:
        out.append(lat.gain_last)
    return out

  def test_sensor_shake_keeps_the_strength(self):
    def shake(i):
      return 160.0 * math.sin(2 * math.pi * 6 * i / 100)
    self.assertLess(min(self._strengths(shake, 12.0)), 0.80)
    self.assertGreater(min(self._strengths(shake, 12.0, torque_filter=True)), 0.84)

  def test_light_steady_push_still_lowers_the_strength(self):
    new, old = self._strengths(lambda i: 200.0, 12.0, torque_filter=True), self._strengths(lambda i: 200.0, 12.0)
    self.assertAlmostEqual(new[-1], old[-1], places=3)
    reach = [next(i for i, g in enumerate(x) if g < 0.61) for x in (new, old)]
    self.assertLessEqual(reach[0] - reach[1], 6)  # at most 60 ms later

  def test_hard_push_is_not_delayed(self):
    self.assertEqual(self._strengths(lambda i: 500.0, 12.0, torque_filter=True), self._strengths(lambda i: 500.0, 12.0))

  def test_no_filter_from_45_mph(self):
    def push(i):
      return 150.0 + 80.0 * math.sin(2 * math.pi * 6 * i / 100)
    self.assertEqual(self._strengths(push, 20.2, torque_filter=True), self._strengths(push, 20.2))


class TestWheelCorrection(unittest.TestCase):
  """The wheel follows 40 ms + 120 ms late and stops short by a share, like the car. The motor angle is a separate signal."""

  @staticmethod
  def _drive(ask, v_ego, frames, reach=0.9, torque=lambda i: 0.0, pressed=lambda i: False, **kwargs):
    lat, sent, wheel, wheels, values = lateral(**{'wheel_correction': True, **kwargs}), [0.0] * 5, 0.0, [], []
    for i in range(frames):
      wheel += 0.01 / 0.13 * (reach * sent[-5] - wheel)
      cs = make_cs(v_ego=v_ego, angle=wheel, torque=torque(i))
      cs.out.steeringAngleDeg = wheel
      cs.out.steeringPressed = pressed(i)
      lat.update(make_cc(angle_deg=ask(i)), cs, (i + 1) * 10_000_000, frame=i + 1)
      sent.append(lat.apply_angle_last)
      wheels.append(wheel)
      values.append(lat.correction.value)
    return wheels, values, sent[5:]

  def test_the_wheel_reaches_the_angle_asked(self):
    for v_ego, ask, reach in ((11.5, 12.0, 0.92), (12.0, 10.0, 0.92), (20.0, 6.0, 0.90), (30.0, 5.0, 0.88), (30.0, -5.0, 0.88)):
      wheels, _, _ = self._drive(lambda i, a=ask: a, v_ego, 900, reach)
      self.assertAlmostEqual(wheels[-1], ask, delta=0.05)
      self.assertLess(max(abs(w) for w in wheels), abs(ask) * 1.02)

  def test_coming_out_of_a_curve_it_does_not_overshoot(self):
    def ask(i):
      return max(15.0 - max(i - 500, 0) * 0.1, 0.0)  # 10 deg/s back to straight
    wheels, values, _ = self._drive(ask, 13.0, 900, reach=0.92)
    ideal, x = [], 0.0  # a wheel that reaches all of the angle, just as late
    for i in range(900):
      x += 0.01 / 0.13 * (ask(max(i - 4, 0)) - x)
      ideal.append(x)
    self.assertLess(max(w - a for w, a in zip(wheels[500:], ideal[500:], strict=True)), 0.15)
    self.assertLess(abs(values[-1]), 0.1)

  def test_a_wheel_that_follows_gets_no_correction(self):
    _, values, _ = self._drive(lambda i: 8.0 * math.sin(i / 100), 20.0, 1200, reach=1.0)
    self.assertLess(max(abs(x) for x in values[300:]), 0.15)

  def test_it_never_passes_its_limit(self):
    _, values, _ = self._drive(lambda i: 10.0, 20.0, 900, reach=0.5)
    self.assertAlmostEqual(max(values), 1.7, places=3)
    _, values, _ = self._drive(lambda i: 25.0, 12.0, 900, reach=0.5)
    self.assertAlmostEqual(max(values), CORRECTION_MAX_DEG, places=3)

  def test_below_22_mph_it_is_the_driven_steering(self):
    def ask(i):
      return 40.0 * math.sin(i / 90)
    for v_ego in (3.0, 6.0, 9.8):
      self.assertEqual(self._drive(ask, v_ego, 700)[2], self._drive(ask, v_ego, 700, wheel_correction=False)[2])

  def test_a_hand_holds_it_and_steering_lets_it_go(self):
    _, values, _ = self._drive(lambda i: 6.0, 25.0, 1200, torque=lambda i: 100.0 if i >= 800 else 0.0)
    self.assertLess(max(values[830:]) - min(values[830:]), 1e-9)
    _, values, _ = self._drive(lambda i: 6.0, 25.0, 1200, torque=lambda i: 300.0 if i >= 800 else 0.0, pressed=lambda i: i >= 805)
    self.assertLess(abs(values[1000]), abs(values[804]) * 0.05)

  def test_it_does_not_build_up_against_a_limit(self):
    lat = lateral(wheel_correction=True)
    for i in range(400):  # asks for far more than the side-force limit allows
      cs = make_cs(v_ego=20.0, angle=lat.apply_angle_last)
      cs.out.steeringAngleDeg = lat.apply_angle_last
      lat.update(make_cc(angle_deg=150.0), cs, (i + 1) * 10_000_000, frame=i + 1)
    self.assertLess(abs(lat.correction.value), 0.3)

  def test_a_new_request_starts_from_zero(self):
    lat = lateral(wheel_correction=True)
    lat.correction.value = 1.5
    lat.update(make_cc(lat=False), make_cs(v_ego=20.0, angle=3.0), 10_000_000, frame=1)
    self.assertEqual(lat.correction.value, 0.0)


class TestHandsOffStrength(unittest.TestCase):
  @staticmethod
  def _drive(torque, v_ego, frames, pressed=lambda i: False, **kwargs):
    lat, out = lateral(**kwargs), []
    for i in range(frames):
      cs = make_cs(v_ego=v_ego, torque=torque(i))
      cs.out.steeringPressed = pressed(i)
      lat.update(make_cc(angle_deg=0.0), cs, (i + 1) * 10_000_000, frame=i + 1)
      out.append(lat.gain_last)
    return out

  def test_rises_slowly_and_stops_at_the_ceiling(self):
    for v_ego in (11.5, 14.0, 18.0, 22.0):
      new, old = (self._drive(lambda i: 0.0, v_ego, 900, hands_off_strength=x) for x in (True, False))
      self.assertGreater(new[-1], 0.94)
      self.assertLessEqual(max(new), HANDS_OFF_CEILING + 1e-6)
      full = next(i for i, g in enumerate(old) if g == old[-1])
      self.assertEqual(new[:full + 95], old[:full + 95])  # nothing extra for the first second
      self.assertLessEqual(max(b - a for a, b in zip(new[full:], new[full + 1:], strict=False)), 0.0041)

  def test_speeding_up_never_raises_it_faster_than_the_driven_rule(self):
    lat, out = lateral(hands_off_strength=True), []
    for i in range(2500):
      lat.update(make_cc(angle_deg=0.0), make_cs(v_ego=18.0 + max(i - 900, 0) * 0.006), (i + 1) * 10_000_000, frame=i + 1)
      out.append(lat.gain_last)
    self.assertLessEqual(max(b - a for a, b in zip(out, out[1:], strict=False)), 0.0041)

  def test_below_22_mph_it_is_the_driven_strength(self):
    for v_ego in (3.0, 6.0, 9.8):
      self.assertEqual(self._drive(lambda i: 0.0, v_ego, 900, hands_off_strength=True), self._drive(lambda i: 0.0, v_ego, 900))

  def test_the_freeway_is_unchanged(self):
    self.assertEqual(self._drive(lambda i: 0.0, 30.0, 900, hands_off_strength=True), self._drive(lambda i: 0.0, 30.0, 900))

  def test_a_hand_gets_the_driven_strength_within_80_ms(self):
    for v_ego, push, filt in itertools.product((11.5, 14.0, 18.0), (130.0, 160.0, 250.0, 400.0), (False, True)):
      def torque(i, push=push):
        return push if i >= 900 else 0.0
      new, old = (self._drive(torque, v_ego, 1100, hands_off_strength=x, torque_filter=filt) for x in (True, False))
      late = next(i for i in range(900, 1100) if old[i] < old[899] - 0.004)  # when the driven rule first reacts
      self.assertEqual(new[late + 8:], old[late + 8:], (v_ego, push, filt))
      for i in range(late, late + 8):
        self.assertLessEqual(new[i + 1] - new[i], old[i + 1] - old[i] + 1e-6)  # falls at least as fast

  def test_a_light_hand_ends_it_too(self):
    new = self._drive(lambda i: 70.0 if i >= 900 else 0.0, 12.0, 1100, hands_off_strength=True)
    old = self._drive(lambda i: 70.0 if i >= 900 else 0.0, 12.0, 1100)
    self.assertGreater(new[899], 0.94)
    self.assertEqual(new[-100:], old[-100:])  # below what the driven rule reacts to

  def test_never_below_the_driven_strength_and_never_up_with_a_hand_on(self):
    rng = random.Random(1)
    for v_ego in (8.0, 12.0, 15.0, 22.0):
      steps = [rng.choice((0.0, 0.0, 40.0, 90.0, 200.0, -300.0)) for _ in range(20)]
      new, old = (self._drive(lambda i, s=steps: s[i // 150], v_ego, 3000, hands_off_strength=x) for x in (True, False))
      self.assertTrue(all(a >= b - 1e-9 for a, b in zip(new, old, strict=True)))
      for i in range(20):
        if abs(steps[i]) >= 90.0:
          self.assertEqual(new[i * 150 + 60:(i + 1) * 150], old[i * 150 + 60:(i + 1) * 150])

  def test_a_new_request_starts_over(self):
    lat = lateral(hands_off_strength=True)
    for i in range(900):
      lat.update(make_cc(angle_deg=0.0), make_cs(v_ego=12.0), (i + 1) * 10_000_000, frame=i + 1)
    lat.update(make_cc(lat=False), make_cs(v_ego=12.0), 9_010_000_000, frame=901)
    self.assertEqual((lat.gain_last, lat.hands_off.extra), (0.0, 0.0))


class TestTogether(unittest.TestCase):
  def test_the_cap_holds_in_every_combination(self):
    self.assertLess(CAPPED_ANGLE_RATE, 2.33)
    for exp in ALL:
      for v_ego, sign in itertools.product((3.0, 5.0, 6.0, 7.0, 9.0), (1, -1)):
        lat = wind_lateral()
        lat.experiments, last, steps = exp, 0.0, []
        for frame in range(1, 60):
          angle = sign * (100.0 if frame < 30 else -100.0)
          lat.update(make_cc(angle_deg=angle), make_cs(v_ego=v_ego, angle=last), frame * 10_000_000, frame=frame)
          steps.append(abs(round(lat.apply_angle_last, 1) - round(last, 1)))  # as sent, in 0.1 deg
          last = lat.apply_angle_last
        if exp.command_cap:
          self.assertLess(max(steps), 2.33, exp)
        elif v_ego == 5.0:
          self.assertGreater(max(steps), 2.33, exp)  # what the cap is for

  def test_a_real_hold_gives_way_in_every_combination(self):
    for exp in ALL:
      lat = wind_lateral()
      lat.experiments = exp
      for frame in range(1, 500):
        lat.update(make_cc(angle_deg=5.0), make_cs(v_ego=15.0, torque=0.0 if frame < 440 else 400.0), frame * 10_000_000, frame=frame)
      self.assertLess(lat.gain_last, 0.61, exp)
      self.assertGreaterEqual(lat.gain_last, angle_torque_reduction_gain(400.0, 15.0, True, 0.0) - 1e-6)

  def test_the_angle_stays_inside_the_limit_in_every_combination(self):
    for exp in ALL:
      lat = wind_lateral()
      lat.experiments = exp
      for frame in range(1, 400):
        lat.update(make_cc(angle_deg=400.0), make_cs(v_ego=4.0, angle=lat.apply_angle_last), frame * 10_000_000, frame=frame)
      self.assertLessEqual(lat.apply_angle_last, WIND_TARGET_ANGLE_MAX + max(BOOST_MAX_DEG, CORRECTION_MAX_DEG), exp)


if __name__ == "__main__":
  unittest.main()
