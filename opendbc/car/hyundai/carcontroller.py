import numpy as np
from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, make_tester_present_msg, structs
from opendbc.car.lateral import apply_driver_steer_torque_limits, common_fault_avoidance
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai import hyundaicanfd, hyundaican
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai import ev6_long_sender
from opendbc.car.hyundai.ev6_hda2 import EV6HDA2AngleSteering
from opendbc.car.hyundai.ev6_long_gate import may_emit, record_emitted
from opendbc.car.hyundai.ev6_long_lead import ABSENT
from opendbc.car.hyundai.ev6_long_lateral import WindLateral
from opendbc.car.hyundai.ev6_long_policy import BlindspotWarningState, WindLongPolicy, update_blindspot_warning
from opendbc.car.hyundai.ev6_long_profile import is_wind_long
from opendbc.car.hyundai.values import HyundaiFlags, Buttons, CarControllerParams, CAR
from opendbc.car.interfaces import CarControllerBase

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState
GearShifter = structs.CarState.GearShifter

# EPS faults if you apply torque while the steering angle is above 90 degrees for more than 1 second
# All slightly below EPS thresholds to avoid fault
MAX_ANGLE = 85
MAX_ANGLE_FRAMES = 89
MAX_ANGLE_CONSECUTIVE_FRAMES = 2

# On some HKG CAN and CAN FD non-CANFD_ALT_BUTTONS, the cancel button (CF_Clu_CruiseSwState / CRUISE_BUTTONS = 4) is
# a pause/resume toggle, not a dedicated cancel. Firing it mid-brake inadvertently can cause a re-enable attempt
# and triggers the "SCC Conditions Not Met" alert. Delaying the button send lets factory SCC disengage
# naturally on brake press. We send ~100 ms later if it fails to do so, or if we want to cancel for another reason.
CANCEL_BUTTON_DELAY_FRAMES = 10


def process_hud_alert(enabled, fingerprint, hud_control):
  sys_warning = (hud_control.visualAlert in (VisualAlert.steerRequired, VisualAlert.ldw))

  # initialize to no line visible
  # TODO: this is not accurate for all cars
  sys_state = 1
  if hud_control.leftLaneVisible and hud_control.rightLaneVisible or sys_warning:  # HUD alert only display when LKAS status is active
    sys_state = 3 if enabled or sys_warning else 4
  elif hud_control.leftLaneVisible:
    sys_state = 5
  elif hud_control.rightLaneVisible:
    sys_state = 6

  # initialize to no warnings
  left_lane_warning = 0
  right_lane_warning = 0
  if hud_control.leftLaneDepart:
    left_lane_warning = 1 if fingerprint in (CAR.GENESIS_G90, CAR.GENESIS_G80) else 2
  if hud_control.rightLaneDepart:
    right_lane_warning = 1 if fingerprint in (CAR.GENESIS_G90, CAR.GENESIS_G80) else 2

  return sys_warning, sys_state, left_lane_warning, right_lane_warning


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.CAN = CanBus(CP)
    self.params = CarControllerParams(CP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.angle_limit_counter = 0
    self.angle_steering = EV6HDA2AngleSteering(CP) if CP.flags & HyundaiFlags.CANFD_ANGLE_STEERING else None

    self.accel_last = 0
    self.apply_torque_last = 0
    self.car_fingerprint = CP.carFingerprint
    self.last_button_frame = 0
    self.cancel_counter = 0

    # EV6 HDA II Wind long (0x7895). Every long frame is gated: long_gate is attached by the takeover owner, and
    # while it is None (or its can_emit is not True) update() returns no frames at all.
    self.wind_long = is_wind_long(CP)
    self.long_gate = None
    # radar lead for ACC_ObjDist and the cluster LEAD fields; host-attached (ev6_takeover), None = no lead
    self.wind_lead = None
    self.wind_policy = WindLongPolicy() if self.wind_long else None
    self.wind_lateral = WindLateral(CP, self.CAN) if self.wind_long else None
    self.wind_override_frames = -1
    self.wind_standstill = True
    self.wind_left_warning = BlindspotWarningState()
    self.wind_right_warning = BlindspotWarningState()

  def update(self, CC, CS, now_nanos):
    if self.wind_long:
      return self.update_wind_long(CC, CS, now_nanos)

    actuators = CC.actuators
    hud_control = CC.hudControl

    # steering torque
    new_torque = int(round(actuators.torque * self.params.STEER_MAX))
    apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last, CS.out.steeringTorque, self.params)

    # >90 degree steering fault prevention
    self.angle_limit_counter, apply_steer_req = common_fault_avoidance(abs(CS.out.steeringAngleDeg) >= MAX_ANGLE, CC.latActive,
                                                                       self.angle_limit_counter, MAX_ANGLE_FRAMES,
                                                                       MAX_ANGLE_CONSECUTIVE_FRAMES)

    if not CC.latActive:
      apply_torque = 0

    self.apply_torque_last = apply_torque

    # accel + longitudinal
    accel = float(np.clip(actuators.accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    stopping = actuators.longControlState == LongCtrlState.stopping
    set_speed_in_units = hud_control.setSpeed * (CV.MS_TO_KPH if CS.is_metric else CV.MS_TO_MPH)

    can_sends = []

    # *** common hyundai stuff ***

    # tester present - w/ no response (keeps relevant ECU disabled)
    if self.frame % 100 == 0 and not (self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC) and self.CP.openpilotLongitudinalControl:
      # for longitudinal control, either radar or ADAS driving ECU
      addr, bus = 0x7d0, self.CAN.ECAN if self.CP.flags & HyundaiFlags.CANFD else 0
      if self.CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG.value:
        addr, bus = 0x730, self.CAN.ECAN
      can_sends.append(make_tester_present_msg(addr, bus, suppress_response=True))

      # for blinkers
      if self.CP.flags & HyundaiFlags.CANFD_ENABLE_BLINKERS:
        can_sends.append(make_tester_present_msg(0x7b1, self.CAN.ECAN, suppress_response=True))

    # Delay the cancel button send so the brake can disengage factory SCC first.
    # Reset whenever openpilot is no longer requesting cancel.
    self.cancel_counter = self.cancel_counter + 1 if CC.cruiseControl.cancel else 0

    # *** CAN/CAN FD specific ***
    if self.CP.flags & HyundaiFlags.CANFD:
      can_sends.extend(self.create_canfd_msgs(apply_steer_req, apply_torque, set_speed_in_units, accel,
                                              stopping, hud_control, CS, CC, now_nanos))
    else:
      # Hold torque with induced temporary fault when cutting the actuation bit
      # FIXME: we don't use this with CAN FD?
      torque_fault = CC.latActive and not apply_steer_req

      can_sends.extend(self.create_can_msgs(apply_steer_req, apply_torque, torque_fault, set_speed_in_units, accel,
                                            stopping, hud_control, actuators, CS, CC))

    new_actuators = actuators.as_builder()
    new_actuators.torque = apply_torque / self.params.STEER_MAX
    new_actuators.torqueOutputCan = apply_torque
    new_actuators.accel = accel
    if self.angle_steering is not None:
      new_actuators.steeringAngleDeg = self.angle_steering.apply_angle_last

    self.frame += 1
    return new_actuators, can_sends

  def update_wind_long(self, CC, CS, now_nanos):
    """EV6 HDA II Wind long: model-angle lateral (0xCB/0x12A) and the replaced ADAS ECU long frames.

    Emits nothing unless the startup gate allows it. The stock 0x7891 path does not reach this method.
    """
    lateral, policy = self.wind_lateral, self.wind_policy
    assert lateral is not None and policy is not None
    out = CS.out
    actuators = CC.actuators
    hud_control = CC.hudControl
    if not may_emit(self.long_gate, now_nanos, out.canValid and not out.canTimeout):
      self.frame += 1
      return structs.CarControl.Actuators.new_message(), []

    can_sends = []
    ecan = self.CAN.ECAN
    drive = out.gearShifter == GearShifter.drive
    reverse = out.gearShifter == GearShifter.reverse
    set_speed_in_units = hud_control.setSpeed * (CV.MS_TO_KPH if CS.is_metric else CV.MS_TO_MPH)
    lead = self.wind_lead.current() if self.wind_lead is not None else ABSENT

    # The tester is in the handoff set, so it goes out every gated tick until the owner accepts that set; the takeover's
    # first emission can land at any frame phase. After handoff it returns to the 1 Hz cadence.
    gate = self.long_gate
    assert gate is not None  # may_emit() above
    if self.frame % 100 == 0 or not gate.handed_off:
      can_sends.append(make_tester_present_msg(0x730, ecan, suppress_response=True))
      if self.frame % 100 == 0 and self.CP.flags & HyundaiFlags.CANFD_ENABLE_BLINKERS:
        can_sends.append(make_tester_present_msg(0x7b1, ecan, suppress_response=True))

    # lateral: 0xCB every tick (inactive off drive), 0x12A status every tick
    lat_active = lateral.update(CC, CS, now_nanos, self.frame)
    gas_override = bool(CC.enabled and out.gasPressed and drive)
    if out.canValid and not out.canTimeout:
      can_sends.append(ev6_long_sender.create_angle_adas_cmd(self.packer, ecan, lateral.apply_angle_last,
                                                             lat_active and drive, lateral.gain_last))
      can_sends.append(ev6_long_sender.create_lfa_status(self.packer, ecan, lat_active and drive, gas_override))

    # longitudinal: PE-style accel request every tick, SCC_CONTROL every second tick
    accel_req = policy.accel_request(
      self.frame, active=CC.enabled and CC.longActive, override=CC.cruiseControl.override,
      accel=float(np.clip(actuators.accel, -3.5, 3.5)), speed=out.vEgo, measured_accel=out.aEgo,
      control_state=actuators.longControlState, last_sent_accel=self.accel_last)

    # ADRV template frames run on their own periods; cluster, blind-spot and reverse frames at 20 Hz; ACAN motion
    can_sends.extend(ev6_long_sender.adrv_periodic_frames(self.frame, ecan))
    self.wind_standstill = ev6_long_sender.ev6_standstill_flag(self.wind_standstill, out.vEgo, out.gearShifter == GearShifter.park)
    override = CC.enabled and CC.cruiseControl.override
    self.wind_override_frames = (self.wind_override_frames + 1 if self.wind_override_frames >= 0 else 0) if override else -1
    cluster = ev6_long_sender.ev6_cluster_state(CS.camera_sign, self.wind_override_frames, CC.enabled, out.vEgo,
                                                lead.distance if lead.visible else None, reverse, self.wind_standstill)
    if self.frame % 5 == 0:
      left_escalated = CS.left_blindspot_from_radar and CC.leftBlinker and not CC.rightBlinker
      right_escalated = CS.right_blindspot_from_radar and CC.rightBlinker and not CC.leftBlinker
      left_warning = update_blindspot_warning(self.wind_left_warning, left_escalated, CC.leftBlinker)
      right_warning = update_blindspot_warning(self.wind_right_warning, right_escalated, CC.rightBlinker)
      counter = self.frame // 5
      can_sends.extend(ev6_long_sender.create_cluster(
        self.packer, ecan, counter, enabled=CC.enabled, main_cruise_enabled=out.cruiseState.available,
        v_cruise_kph=out.vCruiseCluster, is_metric=CS.is_metric,
        steering_available=CC.latActive or CC.enabled,
        steering_active=bool(lat_active and lateral.gain_last != 0.0 and not out.steeringPressed),
        distance_bars=hud_control.leadDistanceBars if CC.enabled else 0, ev6=cluster))
      can_sends.extend(ev6_long_sender.create_blindspot_and_reverse(
        self.packer, ecan, counter, left_blindspot=CS.left_blindspot_from_radar,
        right_blindspot=CS.right_blindspot_from_radar, left_escalated=left_escalated, right_escalated=right_escalated,
        drive_gear=drive, left_warning_lamp=left_warning.mirror_lamp_active,
        right_warning_lamp=right_warning.mirror_lamp_active, left_sound_active=left_warning.sound_active,
        right_sound_active=right_warning.sound_active, reverse=reverse, standstill=self.wind_standstill))

    reverse_sign = -out.vEgoRaw if reverse else out.vEgoRaw
    can_sends.extend(ev6_long_sender.create_acan_motion(self.frame, self.CAN.ACAN, CS.imu_yaw_rate, CS.angle_steering_angle,
                                                        reverse_sign, CC.enabled and not CC.cruiseControl.override))

    if self.frame % 2 == 0:
      cmd = policy.scc_command(
        enabled=CC.enabled, override=CC.cruiseControl.override, stopping=accel_req.stopping, speed=out.vEgo,
        accel=accel_req.accel, control_state=actuators.longControlState, actuator_accel=float(actuators.accel),
        standstill=out.standstill)
      can_sends.append(ev6_long_sender.create_scc_control(
        self.packer, ecan, enabled=CC.enabled, accel=cmd.accel, stop_request=cmd.stop_request,
        cruise_standstill=cmd.cruise_standstill, gas_override=CC.cruiseControl.override, set_speed=set_speed_in_units,
        lead_visible=lead.visible, lead_distance=lead.distance, lead_rel_speed=lead.relative_speed, v_ego=out.vEgo,
        jerk_lower=cmd.jerk_lower,
        jerk_upper=cmd.jerk_upper, stop_accel=cmd.stop_accel))
      self.accel_last = cmd.accel

    lateral.recovery.record(can_sends, self.frame)
    record_emitted(self.long_gate, can_sends, now_nanos)

    new_actuators = actuators.as_builder()
    new_actuators.torque = 0.0
    new_actuators.torqueOutputCan = 0
    new_actuators.steeringAngleDeg = lateral.apply_angle_last
    new_actuators.accel = accel_req.accel
    self.frame += 1
    return new_actuators, can_sends

  def create_can_msgs(self, apply_steer_req, apply_torque, torque_fault, set_speed_in_units, accel, stopping, hud_control, actuators, CS, CC):
    can_sends = []

    # HUD messages
    sys_warning, sys_state, left_lane_warning, right_lane_warning = process_hud_alert(CC.enabled, self.car_fingerprint,
                                                                                      hud_control)

    can_sends.append(hyundaican.create_lkas11(self.packer, self.frame, self.CP, apply_torque, apply_steer_req,
                                              torque_fault, CS.lkas11, sys_warning, sys_state, CC.enabled,
                                              hud_control.leftLaneVisible, hud_control.rightLaneVisible,
                                              left_lane_warning, right_lane_warning))

    # Button messages
    if not self.CP.openpilotLongitudinalControl:
      if self.cancel_counter > CANCEL_BUTTON_DELAY_FRAMES:
        can_sends.append(hyundaican.create_clu11(self.packer, self.frame, CS.clu11, Buttons.CANCEL, self.CP))
      elif CC.cruiseControl.resume:
        # send resume at a max freq of 10Hz
        if (self.frame - self.last_button_frame) * DT_CTRL > 0.1:
          # send 25 messages at a time to increases the likelihood of resume being accepted
          can_sends.extend([hyundaican.create_clu11(self.packer, self.frame, CS.clu11, Buttons.RES_ACCEL, self.CP)] * 25)
          if (self.frame - self.last_button_frame) * DT_CTRL >= 0.15:
            self.last_button_frame = self.frame

    if self.frame % 2 == 0 and self.CP.openpilotLongitudinalControl:
      # TODO: unclear if this is needed
      jerk = 3.0 if actuators.longControlState == LongCtrlState.pid else 1.0
      use_fca = self.CP.flags & HyundaiFlags.USE_FCA.value
      can_sends.extend(hyundaican.create_acc_commands(self.packer, CC.enabled, accel, jerk, int(self.frame / 2),
                                                      hud_control, set_speed_in_units, stopping,
                                                      CC.cruiseControl.override, use_fca, self.CP))

    # 20 Hz LFA MFA message
    if self.frame % 5 == 0 and self.CP.flags & HyundaiFlags.SEND_LFA.value:
      can_sends.append(hyundaican.create_lfahda_mfc(self.packer, CC.enabled))

    # 5 Hz ACC options
    if self.frame % 20 == 0 and self.CP.openpilotLongitudinalControl:
      can_sends.extend(hyundaican.create_acc_opt(self.packer, self.CP))

    # 2 Hz front radar options
    if self.frame % 50 == 0 and self.CP.openpilotLongitudinalControl:
      can_sends.append(hyundaican.create_frt_radar_opt(self.packer))

    return can_sends

  def create_canfd_msgs(self, apply_steer_req, apply_torque, set_speed_in_units, accel, stopping, hud_control, CS, CC, now_nanos):
    can_sends = []

    lka_steering = self.CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG
    lka_steering_long = lka_steering and self.CP.openpilotLongitudinalControl

    # steering control
    angle_active = False
    if self.angle_steering is not None:
      angle_active = self.angle_steering.update(CC, CS, now_nanos)
      if angle_active:
        can_sends.extend(hyundaicanfd.create_angle_steering_messages(self.packer, self.CAN, CC.enabled, True,
                                                                     self.angle_steering.apply_angle_last,
                                                                     self.angle_steering.gain_last, CS.angle_lkas_status))
    else:
      can_sends.extend(hyundaicanfd.create_steering_messages(self.packer, self.CP, self.CAN, CC.enabled, apply_steer_req, apply_torque))

    # prevent LFA from activating on LKA steering cars by sending "no lane lines detected" to ADAS ECU
    if self.frame % 5 == 0 and lka_steering and (self.angle_steering is None or angle_active):
      can_sends.append(hyundaicanfd.create_suppress_lfa(self.packer, self.CAN, CS.lfa_block_msg,
                                                        self.CP.flags & HyundaiFlags.CANFD_LKA_STEER_MSG_ALT))

    # LFA and HDA icons
    if self.frame % 5 == 0 and (not lka_steering or lka_steering_long):
      can_sends.append(hyundaicanfd.create_lfahda_cluster(self.packer, self.CAN, CC.enabled))

    # blinkers
    if lka_steering and self.CP.flags & HyundaiFlags.CANFD_ENABLE_BLINKERS:
      can_sends.extend(hyundaicanfd.create_spas_messages(self.packer, self.CAN, CC.leftBlinker, CC.rightBlinker))

    if self.CP.openpilotLongitudinalControl:
      if lka_steering:
        can_sends.extend(hyundaicanfd.create_adrv_messages(self.packer, self.CAN, self.frame))
      else:
        can_sends.extend(hyundaicanfd.create_fca_warning_light(self.packer, self.CAN, self.frame))
      if self.frame % 2 == 0:
        can_sends.append(hyundaicanfd.create_acc_control(self.packer, self.CAN, CC.enabled, self.accel_last, accel, stopping, CC.cruiseControl.override,
                                                         set_speed_in_units, hud_control))
        self.accel_last = accel
    else:
      # button presses
      if (self.frame - self.last_button_frame) * DT_CTRL > 0.25:
        # cruise cancel
        if CC.cruiseControl.cancel:
          # Here we send ACC message to cancel, not buttons. Don't delay
          if self.CP.flags & HyundaiFlags.CANFD_ALT_BUTTONS:
            can_sends.append(hyundaicanfd.create_acc_cancel(self.packer, self.CP, self.CAN, CS.cruise_info))
            self.last_button_frame = self.frame
          elif self.cancel_counter > CANCEL_BUTTON_DELAY_FRAMES:
            for _ in range(20):
              can_sends.append(hyundaicanfd.create_buttons(self.packer, self.CP, self.CAN, CS.buttons_counter + 1, Buttons.CANCEL))
            self.last_button_frame = self.frame

        # cruise standstill resume
        elif CC.cruiseControl.resume:
          if self.CP.flags & HyundaiFlags.CANFD_ALT_BUTTONS:
            # TODO: resume for alt button cars
            pass
          else:
            for _ in range(20):
              can_sends.append(hyundaicanfd.create_buttons(self.packer, self.CP, self.CAN, CS.buttons_counter + 1, Buttons.RES_ACCEL))
            self.last_button_frame = self.frame

    return can_sends
