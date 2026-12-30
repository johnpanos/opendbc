"""The EV6 steering experiments, alone and together. With all of them off, test_ev6_long_lateral.py is the driven tune's own test."""
import itertools
import math
import unittest

from opendbc.car.hyundai.ev6_experiments import SteeringExperiments
from opendbc.car.hyundai.ev6_hda2 import angle_torque_reduction_gain
from opendbc.car.hyundai.ev6_long_lateral import (BOOST_MAX_DEG, CAPPED_ANGLE_RATE, RAMP_FRAMES, WIND_TARGET_ANGLE_MAX, ModelRamp,
                                                   boosted_angle, gain_ceiling)
from opendbc.car.hyundai.tests.test_ev6_long_lateral import make_cc, make_cs, wind_lateral

ALL = [SteeringExperiments(*x) for x in itertools.product((False, True), repeat=3)]


def lateral(**kwargs):
  lat = wind_lateral()
  lat.experiments = SteeringExperiments(**kwargs)
  return lat


class TestDefaults(unittest.TestCase):
  def test_everything_is_off(self):
    self.assertEqual(wind_lateral().experiments, SteeringExperiments(False, False, False))


class TestStrongSteering(unittest.TestCase):
  def test_boost_by_speed(self):
    self.assertAlmostEqual(boosted_angle(4.0, 3.0, True), 4.24)  # held at the first point below 4.5 m/s
    self.assertAlmostEqual(boosted_angle(4.0, 16.0, True), 4.28)
    self.assertAlmostEqual(boosted_angle(-4.0, 30.0, True), -4.44)
    self.assertAlmostEqual(boosted_angle(50.0, 30.0, True), 50.0 + BOOST_MAX_DEG)

  def test_freeway_command_settles_boosted(self):
    lat = lateral(strong_steering=True)
    for frame in range(1, 300):
      lat.update(make_cc(angle_deg=4.0), make_cs(v_ego=30.0, angle=lat.apply_angle_last), frame * 10_000_000, frame=frame)
    self.assertAlmostEqual(lat.apply_angle_last, 4.44, places=2)

  def test_full_strength_starts_at_a_lower_speed(self):
    self.assertAlmostEqual(gain_ceiling(10.0, True), 0.85)
    self.assertAlmostEqual(gain_ceiling(18.0, True), 0.95)
    self.assertAlmostEqual(gain_ceiling(18.0), 0.85)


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
      self.assertLessEqual(lat.apply_angle_last, WIND_TARGET_ANGLE_MAX + BOOST_MAX_DEG, exp)


if __name__ == "__main__":
  unittest.main()
