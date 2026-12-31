"""Raw steering test for the EV6 HDA II (Wind) long port: planned angles and strengths go into 0xCB unchanged.

Off unless openpilot attaches a RawSteering to WindLateral.raw. A run is a list of whole CAN steps (0.1 deg, 0.004 of
strength) worked out before it starts. Each control step sends the next one as it is, or the run stops and the steering is
let go. Nothing here ever clips, smooths or corrects a planned value: if one could not be sent as planned, that is a stop.
The panda's limits stay as they are, and every plan is checked against them first.

Everything in a run follows from (test, start, base), so a recording can be checked against waveform() afterwards.
"""
import math
from collections import deque
from dataclasses import dataclass
from functools import cache

from opendbc.car import DT_CTRL
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.lateral import get_max_angle_delta_vm, get_max_angle_vm

ANGLE_STEPS = 10      # CAN steps per degree
STRENGTH_STEPS = 250  # CAN steps for strength 1.0, which is the panda's maximum

# The steering motor let go three times after the command had moved 28.1 deg or more within 0.1 s (280 deg/s). 220 deg/s was
# driven for up to 1.2 s without that. No plan here may pass 200 deg/s, in one step or over 0.1 s.
MAX_STEP = 20         # 2.0 deg per message
MAX_ANGLE = 170 * ANGLE_STEPS  # openpilot itself never asks for more than 175

PANDA_SHARE = 0.7     # of the panda's own rate limit, so a small change of speed can't get a frame refused
SIDEWAYS_M = 0.45     # how far a road test moves the car sideways before it comes back
SETTLE_S, TAIL_S = 0.5, 0.3
LOT_HOLD_S = 1.5

HAND_STOP_TORQUE, HAND_STOP_RC = 150.0, 0.1   # column torque: a hand, so let go
HAND_FELT_TORQUE, HAND_FELT_RC = 75.0, 0.3    # a light hand: the run goes on but doesn't count
LATE_NS = 25_000_000  # a control step this late would leave a hole in the plan


@dataclass(frozen=True)
class RawTest:
  name: str
  mph: float
  kind: str        # turn: out, hold, back. swing: one side, the other for twice as long, back. sine
  angle: int       # CAN steps from the base; positive is left
  strength: int    # CAN steps, the same for the whole run
  rate: float      # CAN steps per message
  hold_s: float

  @property
  def speed(self) -> float:
    return self.mph * CV.MPH_TO_MS


@dataclass(frozen=True)
class Suite:
  tests: tuple[RawTest, ...]
  passes: int
  lot: bool        # an empty lot: the driver steers between runs, and each run needs a press
  speed_tolerance: float  # m/s


def _road_angle(accel: float, speed: float, VM) -> float:
  return math.degrees(VM.get_steer_from_curvature(accel / speed ** 2, speed, 0.0)) * ANGLE_STEPS


def panda_step(v_ego: float, VM, params) -> float:
  """The most the panda lets the angle move in one message, in CAN steps. It works with the speed minus 1 m/s."""
  return get_max_angle_delta_vm(max(v_ego - 1.0, 1.0), VM, params) * ANGLE_STEPS


def panda_angle(v_ego: float, VM, params) -> float:
  return get_max_angle_vm(max(v_ego - 1.0, 1.0), VM, params) * ANGLE_STEPS


LOT_TOLERANCE = ROAD_TOLERANCE = 0.7  # m/s


def build_suites(VM, params) -> dict[str, Suite]:
  def lot(mph: float, angle: float, strength: float, rate: float) -> list[RawTest]:
    return [RawTest(f"{mph:g} mph, {'left' if side > 0 else 'right'} {angle:g} deg at {rate:g} deg/s, strength {strength:g}", mph, 'turn',
                    int(side * angle * ANGLE_STEPS), round(strength * STRENGTH_STEPS), rate * ANGLE_STEPS * DT_CTRL, LOT_HOLD_S)
            for side in (1, -1)]

  def road(mph: float, accel: float, strength: float, kind: str = 'swing') -> list[RawTest]:
    v = mph * CV.MPH_TO_MS
    rate = min(PANDA_SHARE * panda_step(v + ROAD_TOLERANCE, VM, params), MAX_STEP)
    angle = _road_angle(accel, v, VM)
    # with T = hold + ramp, the car moves accel * T * (T + ramp) sideways before it comes back
    ramp = angle / rate * DT_CTRL
    hold = (math.sqrt(ramp ** 2 + 4 * SIDEWAYS_M / accel) - ramp) / 2 - ramp if kind == 'swing' else 0.0
    what = f"{accel:g} m/s2" if kind == 'swing' else f"sine {accel:g} m/s2"
    return [RawTest(f"{mph:g} mph, {'left' if side > 0 else 'right'} first, {what}, strength {strength:g}", mph, kind,
                    int(side * round(angle)), round(strength * STRENGTH_STEPS), rate, hold) for side in (1, -1)]

  def small(mph: float, angle: float, strength: float, slow: bool) -> list[RawTest]:
    # corrections as small as the driving model's own, where friction and play decide. Slow: 1 deg/s, to see where it sticks
    rate = 0.1 if slow else min(PANDA_SHARE * panda_step(mph * CV.MPH_TO_MS + ROAD_TOLERANCE, VM, params), MAX_STEP)
    return [RawTest(f"{mph:g} mph, {'left' if side > 0 else 'right'} first, small {angle:g} deg{' at 1 deg/s' if slow else ''}, strength {strength:g}",
                    mph, 'swing', int(side * round(angle * ANGLE_STEPS)), round(strength * STRENGTH_STEPS), rate, 0.3 if slow else 0.8)
            for side in (1, -1)]

  suites = {
    'lot-strength': Suite(tuple(t for s in (0.5, 0.7, 0.85, 1.0) for t in lot(10, 90, s, 120)), 5, True, LOT_TOLERANCE),
    'lot-size': Suite(tuple(t for a in (45, 135, 170) for t in lot(10, a, 1.0, 120)), 5, True, LOT_TOLERANCE),
    'lot-rate': Suite(tuple(t for r in (60, 200) for t in lot(10, 90, 1.0, r)), 5, True, LOT_TOLERANCE),
    # as fast a turn-in as the plan allows, at a speed where the panda still allows it
    'lot-fast': Suite(tuple(t for a in (45, 90) for t in lot(15, a, 1.0, 200)), 5, True, LOT_TOLERANCE),
    'lot-slow': Suite(tuple(t for a in (90, 170) for t in lot(6, a, 1.0, 120)), 5, True, LOT_TOLERANCE),
  }
  for mph in (20, 30, 36, 46, 56):
    tests = [t for s in (0.6, 0.75, 0.85, 0.95) for t in road(mph, 0.5, s)]
    tests += [t for s in (0.85, 0.95) for t in road(mph, 0.8, s)]
    tests += [t for s in (0.85, 0.95) for t in road(mph, 0.35, s, 'sine')[:1]]
    suites[f'road-{mph}'] = Suite(tuple(tests), 3, False, ROAD_TOLERANCE)
  for mph in (30, 46):
    tests = [t for s in (0.85, 0.95) for angle, slow in ((0.2, False), (0.5, False), (1.0, False), (0.5, True), (1.0, True))
             for t in small(mph, angle, s, slow)]
    suites[f'small-{mph}'] = Suite(tuple(tests), 3, False, ROAD_TOLERANCE)
    # strength above 0.95 has never been driven: only after the first lot test's results have been read
    tests = [t for a in (0.5, 0.8) for t in road(mph, a, 1.0)] + road(mph, 0.35, 1.0, 'sine')[:1]
    suites[f'full-{mph}'] = Suite(tuple(tests), 3, False, ROAD_TOLERANCE)
  return suites


def _ramp(a: int, b: int, rate: float) -> list[int]:
  n = max(math.ceil(abs(b - a) / rate), 1) if a != b else 0
  return [round(a + (b - a) * i / n) for i in range(1, n + 1)]


@cache
def waveform(test: RawTest, start: int, base: int) -> tuple[int, ...]:
  """Every angle of a run, one per message, in CAN steps. start is the angle in force before it; base is straight ahead."""
  def frames(seconds: float) -> int:
    return max(round(seconds / DT_CTRL), 0)

  out = _ramp(start, base, max(test.rate / 2.0, 0.5)) + [base] * frames(SETTLE_S)
  if test.kind == 'sine':  # three turns of 1 Hz
    out += [base + round(test.angle * math.sin(2 * math.pi * i * DT_CTRL)) for i in range(1, 301)]
  else:
    ramp_s = abs(test.angle) / test.rate * DT_CTRL
    points = [(1, test.hold_s)] if test.kind == 'turn' else [(1, test.hold_s), (-1, 2 * test.hold_s + ramp_s), (1, test.hold_s)]
    for side, hold in points:
      target = base + side * test.angle
      out += _ramp(out[-1], target, test.rate) + [target] * frames(hold)
    out += _ramp(out[-1], base, test.rate)
  return tuple(out + [base] * frames(TAIL_S))


def plan_problem(plan: tuple[int, ...], start: int, v_max: float, VM, params) -> str | None:
  """Why this plan must not be sent, or None. Covers the whole run at the highest speed it may be driven at."""
  step, angle = panda_step(v_max, VM, params), panda_angle(v_max, VM, params)
  full = (start, *plan)
  if any(abs(b - a) > MAX_STEP for a, b in zip(full, full[1:], strict=False)):
    return 'too fast for the steering motor'
  if any(abs(b - a) > MAX_STEP * 10 for a, b in zip(full, full[10:], strict=False)):
    return 'too fast for the steering motor over 0.1 s'
  if any(abs(b - a) > step for a, b in zip(full, full[1:], strict=False)):
    return "past the panda's rate limit"
  if any(abs(a) > min(angle, MAX_ANGLE) for a in plan):
    return 'past the angle limit'
  return None


@dataclass(frozen=True)
class RawInput:
  """What the car says this control step."""
  now_ns: int
  allowed: bool       # openpilot may steer: engaged, driving, no brake, no fault
  wheel: float        # the steering motor's own angle, deg
  v_ego: float
  torque: float       # column torque
  pressed: bool
  fault: bool         # the steering motor dropped the request
  rejected: bool      # the panda refused the last frame
  sent_angle: float   # what openpilot's own steering sent last, deg


@dataclass(frozen=True)
class RawCommand:
  active: bool
  angle: int
  strength: int


class RawSteering:
  """Runs one suite. step() gives the exact command, or None while openpilot's own steering should go on."""

  def __init__(self, VM, params):
    self.VM, self.params = VM, params
    self.suites = build_suites(VM, params)
    self.suite_name: str | None = None
    self.locked: str | None = None   # ends all testing until the next drive
    self.lane_ready = self.lane_clear = False  # from openpilot: room to start, room to go on
    self.blinker = False
    self.run_id = 0
    self._hand_stop = self._hand_felt = 0.0
    self.arm(None)

  # -- set by openpilot -------------------------------------------------------------------------------------------------
  def arm(self, name: str | None) -> None:
    """Choose a suite. Only between runs."""
    self.suite_name = name if name in self.suites else None
    self.suite = self.suites[self.suite_name] if self.suite_name else None
    self.queue = deque(t for _ in range(self.suite.passes) for t in self.suite.tests) if self.suite else deque()
    self.total = len(self.queue)
    self.tries = 0
    self.wanted = False
    self.plan: tuple[int, ...] = ()
    self.index = self.start = self.base = 0
    self.ready_frames = self.wanted_frames = 0
    self.hand_felt = False
    self.history: deque[float] = deque(maxlen=200)
    self.waiting_for = ''
    self.last_result = ''
    self.last_ns = 0
    self.record: dict = {}

  def press(self) -> None:
    """The driver's button: start, or stop. In a lot one press is one run."""
    if self.running:
      self._stop('button')
    elif self.suite is not None and self.locked is None:
      self.wanted = not self.wanted
      self.wanted_frames = self.ready_frames = 0

  @property
  def running(self) -> bool:
    return bool(self.plan)

  @property
  def test(self) -> RawTest | None:
    return self.queue[0] if self.queue else None

  # -- every control step -----------------------------------------------------------------------------------------------
  def step(self, x: RawInput) -> RawCommand | None:
    self._hand_stop += (x.torque - self._hand_stop) * DT_CTRL / (HAND_STOP_RC + DT_CTRL)
    self._hand_felt += (x.torque - self._hand_felt) * DT_CTRL / (HAND_FELT_RC + DT_CTRL)
    self.record = {}
    if self.suite is None:
      return None
    release = RawCommand(False, 0, 0)

    if self.running:
      problem = self._run_problem(x)
      if problem is not None:
        self._stop(problem)
        self.record = self._record('stop', None)
        return release
    elif self._start_ready(x):
      problem = self._begin(x)
      if problem is not None:
        self.locked = problem
        self.wanted = False
        return release if self.suite.lot else None

    if not self.running:
      self.history.append(x.sent_angle)
      return release if self.suite.lot else None

    test = self.test
    assert test is not None
    self.hand_felt |= abs(self._hand_felt) >= HAND_FELT_TORQUE
    command = RawCommand(True, self.plan[self.index], test.strength)
    self.record = self._record('run', command)
    self.index += 1
    self.last_ns = x.now_ns
    if self.index == len(self.plan):
      self._finish()
    return command

  def _run_problem(self, x: RawInput) -> str | None:
    test, suite = self.test, self.suite
    assert test is not None and suite is not None
    angle = self.plan[self.index]
    if x.fault:
      self.locked = 'steering motor let go'
      return 'dropout'
    if x.pressed or abs(self._hand_stop) >= HAND_STOP_TORQUE:
      return 'hand'
    if not x.allowed:
      return 'disengaged'
    if x.rejected:
      return 'panda refused a frame'
    if x.now_ns - self.last_ns > LATE_NS:
      return 'late control step'
    if abs(x.v_ego - test.speed) > suite.speed_tolerance:
      return 'speed'
    last = self.plan[self.index - 1] if self.index else self.start
    if abs(angle - last) > panda_step(x.v_ego, self.VM, self.params) or abs(angle) > panda_angle(x.v_ego, self.VM, self.params):
      return 'panda limit'  # never adjusted to fit
    if not suite.lot and not self.lane_clear:
      return 'close to a lane line'
    return None

  def _start_ready(self, x: RawInput) -> bool:
    test, suite = self.test, self.suite
    self.waiting_for = ''
    if suite is None or test is None or self.locked is not None:
      self.wanted = False
      return False
    calm = self._spread_ok(x) if not suite.lot else abs(x.wheel) < 10.0
    for ok, why in ((x.allowed, 'engage openpilot'), (abs(x.v_ego - test.speed) <= 0.8 * suite.speed_tolerance, f'drive {test.mph:g} mph'),
                    (not self.blinker, 'turn the blinker off'), (abs(self._hand_felt) < HAND_FELT_TORQUE and not x.pressed, 'hands light'),
                    (calm, 'wheel straight' if suite.lot else 'straight road'), (suite.lot or self.lane_ready, 'center of a marked lane')):
      if not ok:
        self.waiting_for = why
        break
    self.ready_frames = 0 if self.waiting_for or not self.wanted else self.ready_frames + 1
    self.wanted_frames = self.wanted_frames + 1 if self.wanted else 0
    if suite.lot and self.wanted_frames > 1000 and not self.ready_frames:
      self.wanted = False  # a press in a lot is not kept for later
    return self.ready_frames > (150 if suite.lot else 200)

  def _spread_ok(self, x: RawInput) -> bool:
    if len(self.history) < 200:
      return False
    one = _road_angle(1.0, max(x.v_ego, 1.0), self.VM) / ANGLE_STEPS  # deg for 1 m/s2 of side force
    return max(self.history) - min(self.history) <= 0.35 * one and abs(sum(self.history) / 200) <= 0.4 * one

  def _begin(self, x: RawInput) -> str | None:
    test, suite = self.test, self.suite
    assert test is not None and suite is not None
    self.start = round((x.wheel if suite.lot else x.sent_angle) * ANGLE_STEPS)
    self.base = 0 if suite.lot else round(sum(self.history) / len(self.history) * ANGLE_STEPS)
    plan = waveform(test, self.start, self.base)
    problem = plan_problem(plan, self.start, test.speed + suite.speed_tolerance, self.VM, self.params)
    if problem is None:
      self.plan, self.index, self.hand_felt = plan, 0, False
      self.run_id += 1
      self.last_ns = x.now_ns
    return problem

  def _clear_run(self) -> None:
    self.plan, self.index = (), 0
    self.ready_frames = 0
    self.history.clear()

  def _stop(self, why: str) -> None:
    self.last_result = why
    self.wanted = False
    self._clear_run()

  def _finish(self) -> None:
    assert self.suite is not None
    self.last_result = 'hand felt' if self.hand_felt else 'good'
    self.record['end'] = self.last_result
    self.tries += 1
    if not self.hand_felt or self.tries >= 3:  # a light hand gets two more tries
      self.queue.popleft()
      self.tries = 0
    self.wanted = self.wanted and not self.suite.lot and bool(self.queue)
    self._clear_run()

  def _record(self, state: str, command: RawCommand | None) -> dict:
    test = self.test
    assert test is not None
    r = {'v': 1, 'state': state, 'run': self.run_id, 'suite': self.suite_name, 'test': test.name, 'start': self.start, 'base': self.base,
         'i': self.index}
    return r | ({'angle': command.angle, 'strength': command.strength} if command else {'why': self.last_result})
