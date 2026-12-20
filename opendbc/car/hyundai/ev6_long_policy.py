"""EV6 HDA II (Wind) longitudinal policy: accel smoothing, jerk-limited integrator and the stop latch.

Pure state and functions, no CAN. Values follow the StarPilot PE policy (ioniq5pe_longitudinal.py) and the EV9 helpers
(ev9_longitudinal.py) with the EV6 stop tuning from the latest StarPilot commits (stop request at 0.2 m/s, soft stop
below 0.5 m/s with -0.5 m/s^2, 178 frame standstill delay, 6 frame release).
"""
from dataclasses import dataclass, field

import numpy as np

from opendbc.car import DT_CTRL, structs

LongCtrlState = structs.CarControl.Actuators.LongControlState

# Commanded accel limits: openpilot's CarControl clip, and the ceiling the sender puts on aReqValue.
ACCEL_MIN = -3.5
ACCEL_MAX_TAKEOFF = 3.5
SENDER_ACCEL_MAX = 2.0

RESPONSE_MULTIPLIER = 1.2
DECEL_STEP = (15.0 / 50.0) * RESPONSE_MULTIPLIER  # 0.36 m/s^2 per 100 Hz tick, smoothing down
ACCEL_STEP = (6.0 / 50.0) * RESPONSE_MULTIPLIER   # 0.144 m/s^2 per 100 Hz tick, smoothing up
DIRECT_STOP_SPEED = 1.2                           # above this the stopping output is not smoothed

# Stop sequence (EV6 values from the latest StarPilot commits)
STOP_REQUEST_SPEED = 0.2      # m/s: latch StopReq once stopping and at or below this speed
STOP_SOFT_SPEED = 0.5         # m/s: below this in stopping the request is held at no harder than STOP_ACCEL
STOP_ACCEL = -0.5             # m/s^2: gentle braking held under StopReq until standstill
STANDSTILL_DELAY_FRAMES = 178  # 50 Hz SCC frames (3.56 s) before CRUISE_STANDSTILL
STOP_RELEASE_DELAY_FRAMES = 6  # 50 Hz SCC frames (120 ms) of StopReq after leaving stopping

# Integrator tuning (ev9_longitudinal.update_ioniq_6_longitudinal_tuning with ev9=False, low speed stop brake cap)
MIN_JERK = 0.5 * RESPONSE_MULTIPLIER
JERK_LIMIT = 4.8 * RESPONSE_MULTIPLIER
LOOKAHEAD_JERK_BP = [2.0, 5.0, 20.0]
LOOKAHEAD_JERK_V = [0.3 / RESPONSE_MULTIPLIER, 0.45 / RESPONSE_MULTIPLIER, 0.6 / RESPONSE_MULTIPLIER]
DYNAMIC_LOWER_JERK_BP = [-2.0, -1.5, -1.0, -0.25, -0.1, -0.025, -0.01, -0.005]
DYNAMIC_LOWER_JERK_V = [3.3, 1.5, 1.0, 0.8, 0.7, 0.65, 0.55, 0.5]
LAUNCH_HOLD_SPEED_BP = [0.0, 0.6, 1.25, 2.5]
LAUNCH_HOLD_SPEED_V = [0.75, 0.6, 0.4, 0.0]
STOP_BRAKE_CAP_MAX_SPEED = 1.2
STOP_BRAKE_CAP_SPEED_BP = [0.0, 0.08, 0.25, 0.6, 1.2, 2.0, 3.0]
STOP_BRAKE_CAP_ACCEL_V = [-0.15, -0.16, -0.22, -0.42, -0.78, -1.15, -1.40]
STOP_HOLD_JERK_BP = [0.0, 0.15, 0.6, 1.2, 2.0, 3.0]
STOP_HOLD_JERK_V = [0.35, 0.40, 0.48, 0.65, 0.85, 1.10]
STOP_RELEASE_JERK_BP = [0.0, 0.15, 0.5]
STOP_RELEASE_JERK_V = [3.6 * RESPONSE_MULTIPLIER, 4.2 * RESPONSE_MULTIPLIER, 4.8 * RESPONSE_MULTIPLIER]


@dataclass
class TuningState:
  desired_accel: float = 0.0
  actual_accel: float = 0.0
  accel_last: float = 0.0
  jerk_upper: float = 0.0
  jerk_lower: float = 0.0
  launch_active: bool = False
  stopping: bool = False
  long_control_state_last: LongCtrlState = LongCtrlState.off


@dataclass(frozen=True)
class StopState:
  stop_request: bool = False
  cruise_standstill: bool = False
  stop_request_frames: int = 0
  release_frames: int = 0


@dataclass(frozen=True)
class AccelRequest:
  accel: float
  stopping: bool
  jerk_upper: float
  jerk_lower: float


@dataclass(frozen=True)
class SccCommand:
  """What the 50 Hz SCC_CONTROL frame needs from the policy (before the sender's own clamp)."""
  accel: float
  stop_request: bool
  cruise_standstill: bool
  jerk_lower: float
  jerk_upper: float
  stop_accel: float | None  # gentle stop braking under StopReq; None when not in the held stop


def jerk_limited_integrator(desired: float, last: float, jerk_upper: float, jerk_lower: float) -> float:
  step = (jerk_upper if desired >= last else jerk_lower) * DT_CTRL * 5.0
  return float(np.clip(desired, last - step, last + step))


def _dynamic_lower_jerk(accel_error: float) -> float:
  if accel_error < 0.0:
    scaled = np.array(DYNAMIC_LOWER_JERK_V) * (JERK_LIMIT / DYNAMIC_LOWER_JERK_V[0])
    return float(np.interp(accel_error, DYNAMIC_LOWER_JERK_BP, scaled))
  return MIN_JERK


def reset_tuning(state: TuningState) -> None:
  state.desired_accel = 0.0
  state.actual_accel = 0.0
  state.accel_last = 0.0
  state.jerk_upper = 0.0
  state.jerk_lower = 0.0
  state.launch_active = False


def update_tuning(state: TuningState, accel_cmd: float, v_ego: float, a_ego: float,
                  control_state: LongCtrlState) -> TuningState:
  """20 Hz integrator refresh. Callers pass the 100 Hz accel command and speed; this runs every 5th tick."""
  starting = control_state == LongCtrlState.starting
  stopping = control_state == LongCtrlState.stopping
  restart_from_stop = state.long_control_state_last in (LongCtrlState.stopping, LongCtrlState.starting) and \
                      control_state in (LongCtrlState.starting, LongCtrlState.pid) and accel_cmd > 0.0 and v_ego < 0.5

  state.stopping = stopping

  if accel_cmd <= 0.0 or v_ego >= LAUNCH_HOLD_SPEED_BP[-1]:
    state.launch_active = False
  elif starting or (state.launch_active and v_ego < LAUNCH_HOLD_SPEED_BP[-1]) or \
      (state.long_control_state_last == LongCtrlState.starting and control_state == LongCtrlState.pid and
       v_ego < LAUNCH_HOLD_SPEED_BP[-1]):
    state.launch_active = True

  upper_speed_limit = (float(np.interp(v_ego, [0.0, 5.0, 20.0], [2.0, 3.0, 2.0])) * RESPONSE_MULTIPLIER
                       if control_state == LongCtrlState.pid else MIN_JERK)
  lower_speed_limit = float(np.interp(v_ego, [0.0, 5.0, 20.0], [5.0, 3.5, 3.0])) * RESPONSE_MULTIPLIER

  future_t_upper = float(np.interp(v_ego, LOOKAHEAD_JERK_BP, LOOKAHEAD_JERK_V))
  accel_error = accel_cmd - state.accel_last
  j_ego_upper = float(np.clip(accel_error / future_t_upper, -JERK_LIMIT, JERK_LIMIT))
  state.jerk_upper = min(max(j_ego_upper, MIN_JERK), upper_speed_limit)
  state.jerk_lower = min(_dynamic_lower_jerk(a_ego - state.accel_last), lower_speed_limit)

  if state.stopping:
    if v_ego <= STOP_BRAKE_CAP_MAX_SPEED:
      stop_brake_cap = float(np.interp(v_ego, STOP_BRAKE_CAP_SPEED_BP, STOP_BRAKE_CAP_ACCEL_V))
      state.desired_accel = min(0.0, max(accel_cmd, stop_brake_cap))
      state.jerk_upper = min(state.jerk_upper,
                             float(np.interp(v_ego, STOP_HOLD_JERK_BP, STOP_HOLD_JERK_V)) * RESPONSE_MULTIPLIER)
    else:
      state.desired_accel = float(np.clip(accel_cmd, ACCEL_MIN, 0.0))
  else:
    state.desired_accel = float(np.clip(accel_cmd, ACCEL_MIN, ACCEL_MAX_TAKEOFF))
    if state.launch_active:
      state.desired_accel = max(state.desired_accel,
                                float(np.interp(v_ego, LAUNCH_HOLD_SPEED_BP, LAUNCH_HOLD_SPEED_V)))
      state.jerk_upper = max(state.jerk_upper, float(np.interp(v_ego, [0.0, 2.5], [4.8, 3.2])) * RESPONSE_MULTIPLIER)
      state.jerk_lower = max(state.jerk_lower, 1.0)
    if restart_from_stop:
      state.jerk_upper = min(state.jerk_upper, float(np.interp(v_ego, STOP_RELEASE_JERK_BP, STOP_RELEASE_JERK_V)))

  state.actual_accel = jerk_limited_integrator(state.desired_accel, state.accel_last, state.jerk_upper, state.jerk_lower)
  state.accel_last = state.actual_accel
  state.long_control_state_last = control_state
  return state


def update_stop_latch(state: StopState, enabled: bool, stopping: bool, v_ego: float) -> StopState:
  """50 Hz stop latch: StopReq from the stopping state at or below STOP_REQUEST_SPEED, held until release."""
  if not enabled:
    return StopState()

  if stopping:
    if not state.stop_request and v_ego > STOP_REQUEST_SPEED:
      return StopState()
    frames = state.stop_request_frames + 1 if state.stop_request else 0
    return StopState(stop_request=True, cruise_standstill=frames >= STANDSTILL_DELAY_FRAMES, stop_request_frames=frames)

  if state.stop_request:
    release_frames = state.release_frames + 1
    if release_frames <= STOP_RELEASE_DELAY_FRAMES:
      return StopState(stop_request=True, cruise_standstill=False, stop_request_frames=state.stop_request_frames,
                       release_frames=release_frames)

  return StopState()


@dataclass
class WindLongPolicy:
  tuning: TuningState = field(default_factory=TuningState)
  stop: StopState = field(default_factory=StopState)

  def accel_request(self, frame: int, *, active: bool, override: bool, accel: float, speed: float,
                    measured_accel: float, control_state: LongCtrlState, last_sent_accel: float) -> AccelRequest:
    """100 Hz PE-style smoothing: follow the integrator when accel is rising or stopping, otherwise rate-limit the command."""
    if not active or override or control_state not in (LongCtrlState.starting, LongCtrlState.pid, LongCtrlState.stopping):
      self.tuning = TuningState(long_control_state_last=control_state)
      return AccelRequest(0.0, False, 1.0, 1.0)
    if self.stop.stop_request:
      reset_tuning(self.tuning)
    state = self.tuning
    if frame % 5 == 0:
      update_tuning(state, accel, speed, measured_accel, control_state)

    smoothed = accel >= state.actual_accel or state.launch_active or state.stopping
    if state.stopping and speed > DIRECT_STOP_SPEED and accel < state.actual_accel:
      smoothed = False
    stopping = control_state == LongCtrlState.stopping
    if smoothed:
      output, stopping = state.actual_accel, state.stopping
    else:
      output = float(np.clip(accel, last_sent_accel - DECEL_STEP, last_sent_accel + ACCEL_STEP))
      state.desired_accel = accel
      state.actual_accel = state.accel_last = output
      state.jerk_upper, state.jerk_lower = 3.0, 5.0
      state.launch_active = False
      state.stopping = stopping
      state.long_control_state_last = control_state

    return AccelRequest(float(np.clip(output, ACCEL_MIN, SENDER_ACCEL_MAX)), stopping, state.jerk_upper, state.jerk_lower)

  def update_stop(self, enabled: bool, override: bool, stopping: bool, speed: float) -> float | None:
    """Latch StopReq; returns 0.0 (zero accel) while stopping or when disabled/overridden, else None."""
    self.stop = update_stop_latch(self.stop, enabled and not override, stopping, speed)
    if self.stop.stop_request or not enabled or override:
      reset_tuning(self.tuning)
      return 0.0
    return None

  def scc_command(self, *, enabled: bool, override: bool, stopping: bool, speed: float, accel: float,
                  control_state: LongCtrlState, actuator_accel: float, standstill: bool) -> SccCommand:
    """50 Hz command for SCC_CONTROL, applying the pre-stop clamp, the stop latch and the held stop braking."""
    state = self.tuning
    dynamic = control_state in (LongCtrlState.starting, LongCtrlState.pid, LongCtrlState.stopping)
    jerk_lower = state.jerk_lower if dynamic else (5.0 if enabled else 1.0)
    jerk_upper = state.jerk_upper if dynamic else (3.0 if control_state == LongCtrlState.pid else 1.0)

    if stopping and speed < STOP_SOFT_SPEED:
      accel = max(accel, STOP_ACCEL)
    zero = self.update_stop(enabled, override, stopping, speed)

    stop_accel = None
    if self.stop.stop_request and not standstill and control_state == LongCtrlState.stopping:
      # The smoothing resets its own output to 0 under StopReq, so the held stop takes openpilot's command, capped gently.
      stop_accel = min(max(float(actuator_accel), STOP_ACCEL), 0.0)
    if zero is not None:
      accel = zero
    accel = float(np.clip(accel, ACCEL_MIN, ACCEL_MAX_TAKEOFF))
    return SccCommand(accel=accel, stop_request=self.stop.stop_request, cruise_standstill=self.stop.cruise_standstill,
                      jerk_lower=jerk_lower, jerk_upper=jerk_upper, stop_accel=stop_accel)


BLINDSPOT_WARNING_FLASH_SAMPLES = 20
BLINDSPOT_WARNING_FLASH_ON_SAMPLES = 16
BLINDSPOT_WARNING_SOUND_SAMPLES = 36


@dataclass(frozen=True)
class BlindspotWarningOutput:
  mirror_lamp_active: bool = False
  sound_active: bool = False


@dataclass
class BlindspotWarningState:
  flash_phase: int = 0
  mirror_warning_active: bool = False
  escalated_prev: bool = False
  sound_remaining: int = 0
  sound_armed: bool = True


def update_blindspot_warning(state: BlindspotWarningState, escalated: bool, blinker: bool) -> BlindspotWarningOutput:
  """Mirror lamp flash and one chime per escalation while the blinker is on. Call at 20 Hz."""
  if not blinker:
    state.flash_phase = 0
    state.mirror_warning_active = False
    state.escalated_prev = False
    state.sound_remaining = 0
    state.sound_armed = True
    return BlindspotWarningOutput()

  rising = escalated and not state.escalated_prev
  if rising:
    state.flash_phase = 0
    state.mirror_warning_active = True
    if state.sound_armed:
      state.sound_remaining = BLINDSPOT_WARNING_SOUND_SAMPLES
      state.sound_armed = False
  elif escalated:
    state.flash_phase = (state.flash_phase + 1) % BLINDSPOT_WARNING_FLASH_SAMPLES
    state.mirror_warning_active = True
  elif state.mirror_warning_active and state.flash_phase < BLINDSPOT_WARNING_FLASH_ON_SAMPLES - 1:
    state.flash_phase += 1
  else:
    state.flash_phase = 0
    state.mirror_warning_active = False

  state.escalated_prev = escalated
  sound_active = state.sound_remaining > 0
  if state.sound_remaining > 0:
    state.sound_remaining -= 1
  return BlindspotWarningOutput(
    mirror_lamp_active=state.mirror_warning_active and state.flash_phase < BLINDSPOT_WARNING_FLASH_ON_SAMPLES,
    sound_active=sound_active,
  )
