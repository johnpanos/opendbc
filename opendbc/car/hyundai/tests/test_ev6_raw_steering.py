import itertools
import math
import random
import unittest
from types import SimpleNamespace

from opendbc.can import CANPacker
from opendbc.car.hyundai.ev6_experiments import SteeringExperiments
from opendbc.car.hyundai.ev6_long_sender import create_angle_adas_cmd
from opendbc.car.hyundai.ev6_raw_steering import MAX_ANGLE, SIDEWAYS_M, STRENGTH_STEPS, RawInput, RawSteering, panda_step, plan_problem, waveform
from opendbc.car.hyundai.tests.test_ev6_long_lateral import make_cc, make_cs, wind_lateral

MPH = 1 / 2.23694
EVERYTHING = SteeringExperiments(command_cap=True, wheel_correction=True, hands_off_strength=True, torque_filter=True)


def frame_values(frame) -> tuple[int, int, int]:
  """State, angle and strength in CAN steps, read from the raw bytes and not with our own encoder."""
  data = frame[1]
  raw = (data[4] | data[5] << 8) & 0x3FFF
  return data[3] >> 4, raw - 0x4000 if raw >= 0x2000 else raw, data[6]


class Rig:
  """WindLateral with a raw test on it. The wheel is wherever the test puts it."""

  def __init__(self, suite: str, experiments=EVERYTHING):
    self.lat = wind_lateral()
    self.lat.experiments = experiments
    self.raw = RawSteering(self.lat.VM, self.lat.params)
    self.lat.raw = self.raw
    self.raw.arm(suite)
    self.raw.lane_ready = self.raw.lane_clear = True
    self.packer = CANPacker('hyundai_canfd_generated')
    self.frame = self.now = 0
    self.wheel = self.ask = 0.0

  def tick(self, dt_ns: int = 10_000_000, *, enabled=True, lat=True, pressed=False, mph=None, **cs):
    self.frame += 1
    self.now += dt_ns
    speed = (mph if mph is not None else (self.raw.test.mph if self.raw.test else 20)) * MPH
    state = make_cs(v_ego=speed, angle=self.wheel, **cs)
    state.out.steeringPressed = pressed
    active = self.lat.update(make_cc(enabled=enabled, lat=lat, angle_deg=self.ask), state, self.now, self.frame)
    return frame_values(create_angle_adas_cmd(self.packer, 1, self.lat.apply_angle_last, active, self.lat.gain_last))

  def start(self, limit=600):
    self.raw.press()
    for _ in range(limit):
      out = self.tick()
      if self.raw.running:
        return out
    raise AssertionError(f'did not start: {self.raw.waiting_for}')


class TestPlans(unittest.TestCase):
  def setUp(self):
    self.lat = wind_lateral()
    self.raw = RawSteering(self.lat.VM, self.lat.params)
    self.all = [(s, t) for s in self.raw.suites.values() for t in s.tests]

  def test_every_plan_fits_the_panda_and_stays_far_below_the_dropout_speed(self):
    for suite, test in self.all:
      for start, base in ((0, 0), (90, 0), (-90, 0)) if suite.lot else ((0, 0), (7, 5), (-12, -8)):
        plan = waveform(test, start, base)
        self.assertIsNone(plan_problem(plan, start, test.speed + suite.speed_tolerance, self.lat.VM, self.lat.params), test)
        full = (start, *plan)
        self.assertLessEqual(max(abs(b - a) for a, b in zip(full, full[1:], strict=False)), 20)    # 200 deg/s
        self.assertLessEqual(max(abs(b - a) for a, b in zip(full, full[10:], strict=False)), 200)  # 20 deg in 0.1 s; it let go at 28.1
        self.assertLessEqual(max(map(abs, plan)), MAX_ANGLE)
        self.assertEqual(plan[-1], base)

  def test_names_are_unique(self):
    self.assertEqual(len({t.name for _, t in self.all}), len(self.all))

  def test_left_and_right_mirror_each_other(self):
    pairs = 0
    for suite, test in self.all:
      for o in suite.tests:
        if (o.kind, o.angle, o.strength, o.rate) == (test.kind, -test.angle, test.strength, test.rate):
          self.assertEqual(waveform(test, 0, 0), tuple(-a for a in waveform(o, 0, 0)))
          pairs += 1
    self.assertGreater(pairs, 80)

  def test_road_tests_come_back_to_their_line(self):
    for suite, test in self.all:
      if suite.lot:
        continue
      heading = y = far = 0.0
      for a in waveform(test, 0, 0):
        heading += self.lat.VM.calc_curvature(math.radians(a / 10), test.speed, 0.0) * test.speed * 0.01
        y += heading * test.speed * 0.01
        far = max(far, abs(y))
      self.assertLess(far, SIDEWAYS_M + 0.05, test)
      if test.kind == 'swing':
        self.assertLess(abs(y), 0.1, test)
        self.assertLess(abs(math.degrees(heading)), 0.15, test)

  def test_a_plan_past_a_limit_is_refused(self):
    def problem(plan, start=0, v=10.0):
      return plan_problem(plan, start, v, self.lat.VM, self.lat.params) or ''
    self.assertIn('motor', problem((21,), v=3.0))
    self.assertIn('panda', problem((5,), v=25.0))
    self.assertIn('angle', problem((1701,), 1700, v=3.0))
    self.assertEqual(problem((20, 40), v=3.0), '')


class TestRawPath(unittest.TestCase):
  def test_the_frame_carries_the_plan_bit_for_bit(self):
    # every experiment on, the model asking for something else, column torque and wheel moving: none of it may show
    rnd = random.Random(1)
    lat = wind_lateral()
    for name in RawSteering(lat.VM, lat.params).suites:
      rig = Rig(name)
      for _ in range(len(rig.raw.suite.tests)):
        test = rig.raw.test
        sent = [rig.start()]
        plan = waveform(test, rig.raw.start, rig.raw.base)
        rig.ask = rnd.uniform(-50, 50)
        while rig.raw.running:
          rig.wheel = rnd.uniform(-170, 170)
          sent.append(rig.tick(torque=rnd.uniform(-60, 60)))
        self.assertEqual(sent, [(2, a, test.strength) for a in plan], test)
        self.assertEqual(rig.raw.last_result, 'good')
        rig.wheel = rig.ask = rig.lat.apply_angle_last = 0.0
        rig.raw.wanted = False

  def test_no_steering_experiment_shows_in_a_run(self):
    # all sixteen combinations send the same frames, so none has to be off for the raw test
    runs = set()
    for on in itertools.product((False, True), repeat=4):
      rig = Rig('road-36', SteeringExperiments(*on))
      sent = [rig.start()]
      rig.ask = 9.0
      while rig.raw.running:
        rig.wheel = sent[-1][1] / 11
        sent.append(rig.tick(torque=40.0))
      runs.add(tuple(sent))
    self.assertEqual(len(runs), 1)

  def test_the_frame_can_hold_every_planned_value(self):
    packer = CANPacker('hyundai_canfd_generated')
    for a in range(-MAX_ANGLE, MAX_ANGLE + 1):
      self.assertEqual(frame_values(create_angle_adas_cmd(packer, 1, a / 10, True, 1.0))[1], a)
    for g in range(STRENGTH_STEPS + 1):
      self.assertEqual(frame_values(create_angle_adas_cmd(packer, 1, 0.0, True, g / STRENGTH_STEPS))[2], g)

  def test_nothing_changes_without_a_run(self):
    # the same drive with no raw test, with one attached but not chosen, and with a road test chosen but not started
    runs = []
    for mode in ('none', 'idle', 'chosen'):
      rnd = random.Random(7)
      rig = Rig('road-36')
      if mode == 'none':
        rig.lat.raw = None
      elif mode == 'idle':
        rig.raw.arm(None)
      out = []
      for i in range(3000):
        rig.ask = 20 * math.sin(i / 90)
        rig.wheel = rig.lat.apply_angle_last * 0.95
        out.append(rig.tick(mph=15 + 45 * i / 3000, torque=rnd.uniform(-300, 300), brake=1000 < i < 1050))
      runs.append(out)
    self.assertEqual(runs[0], runs[1])
    self.assertEqual(runs[0], runs[2])


class TestStops(unittest.TestCase):
  def _stop(self, suite='lot-size', ticks=130, **kw):
    rig = Rig(suite)
    rig.start()
    for _ in range(ticks):
      self.assertEqual(rig.tick()[0], 2)
    rig.wheel = 30.0
    n = 0
    while rig.raw.running:
      out = rig.tick(**kw)
      n += 1
      self.assertLess(n, 50, kw)
    self.assertEqual((out[0], out[2]), (1, 0), kw)  # let go, no strength, in the very step that saw it
    return rig, n

  def test_every_reason_lets_go(self):
    for kw, why, within in ((dict(brake=True), 'disengaged', 1), (dict(lat=False), 'disengaged', 1), (dict(enabled=False), 'disengaged', 1),
                            (dict(fault=True), 'dropout', 1), (dict(can_valid=False), 'disengaged', 1), (dict(standstill=True), 'disengaged', 1),
                            (dict(pressed=True), 'hand', 1), (dict(torque=250.0), 'hand', 12), (dict(torque=-800.0), 'hand', 4),
                            (dict(mph=14.0), 'speed', 1), (dict(dt_ns=30_000_000), 'late control step', 1)):
      rig, n = self._stop(**kw)
      self.assertLessEqual(n, within, kw)
      self.assertEqual(rig.raw.last_result, why)
      for _ in range(500):  # and it doesn't start again by itself
        rig.tick()
        self.assertFalse(rig.raw.running or rig.raw.wanted)

  def test_lane_and_button(self):
    rig = Rig('road-56')
    rig.start()
    rig.raw.lane_clear = False
    self.assertEqual(rig.tick()[0], 1)
    self.assertEqual(rig.raw.last_result, 'close to a lane line')
    rig = Rig('lot-size')
    rig.start()
    rig.raw.press()
    self.assertEqual(rig.tick()[0], 1)

  def test_a_dropout_ends_all_testing(self):
    rig, _ = self._stop(fault=True)
    rig.raw.arm('lot-strength')
    rig.raw.press()
    for _ in range(500):
      rig.tick()
      self.assertFalse(rig.raw.running)

  def test_a_refused_frame_stops_it(self):
    rig = Rig('lot-size')
    rig.start()
    rig.lat.recovery = SimpleNamespace(take_rejection=lambda frame: True)
    self.assertEqual(rig.tick()[0], 1)
    self.assertEqual(rig.raw.last_result, 'panda refused a frame')

  def test_a_step_the_panda_would_refuse_is_never_sent_or_trimmed(self):
    rig = Rig('road-56')
    rig.start()
    i = rig.raw.index
    rig.raw.plan = rig.raw.plan[:i] + (rig.raw.plan[i - 1] + 9,) + rig.raw.plan[i:]
    self.assertGreater(9, panda_step(56 * MPH, rig.lat.VM, rig.lat.params))
    self.assertEqual(rig.tick()[0], 1)
    self.assertEqual(rig.raw.last_result, 'panda limit')

  def test_in_a_lot_the_driver_steers_between_runs_and_each_run_needs_a_press(self):
    rig = Rig('lot-size')
    rig.ask = 40.0
    for _ in range(400):
      self.assertEqual(rig.tick()[0], 1)
    rig.start()
    while rig.raw.running:
      rig.tick()
    for _ in range(600):
      self.assertEqual(rig.tick()[0], 1)

  def test_on_a_road_openpilot_steers_on_after_a_run_without_a_jump(self):
    rig = Rig('road-46')
    last = rig.start()
    while rig.raw.running:
      last = rig.tick()
      rig.wheel = last[1] / 10
    after = rig.tick()
    self.assertEqual(after[0], 2)
    self.assertLessEqual(abs(after[1] - last[1]), 3)
    self.assertLessEqual(abs(after[2] - last[2]), 4)

  def test_a_light_hand_is_marked_and_repeated(self):
    rig = Rig('lot-size')
    rig.start()
    left = len(rig.raw.queue)
    while rig.raw.running:
      rig.tick(torque=100.0)
    self.assertEqual(rig.raw.last_result, 'hand felt')
    self.assertEqual(len(rig.raw.queue), left)

  def test_not_before_everything_is_right(self):
    for kw in (dict(torque=120.0), dict(mph=20.0), dict(enabled=False)):
      rig = Rig('lot-size')
      rig.raw.press()
      for _ in range(400):
        rig.tick(**kw)
        self.assertFalse(rig.raw.running)

  def test_a_mistake_in_the_test_lets_go_and_normal_steering_returns(self):
    rig = Rig('lot-size')
    rig.start()
    rig.raw.plan = (None,) * len(rig.raw.plan)
    self.assertEqual(rig.tick()[0], 1)
    self.assertIsNone(rig.lat.raw)
    self.assertEqual(rig.tick()[0], 2)

  def test_the_input_has_no_model_angle(self):
    self.assertEqual(set(RawInput.__dataclass_fields__), {'now_ns', 'allowed', 'wheel', 'v_ego', 'torque', 'pressed', 'fault', 'rejected', 'sent_angle'})


if __name__ == "__main__":
  unittest.main()
