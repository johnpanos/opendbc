#!/usr/bin/env python3
import numpy as np

from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum
from opendbc.car.hyundai.values import CarControllerParams
from opendbc.car.lateral import get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.structs import CarParams
from opendbc.car.vehicle_model import VehicleModel
import opendbc.safety.tests.common as common
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.hyundai_common as hyundai_common
from opendbc.safety.tests.test_hyundai_ev6_hda2 import DRIVE_GEAR, ev6_car_params, safety_max_can

EV6_LONG_PARAM = 0x7895
EV6_STOCK_PARAM = 0x7891
LFA_ALT = 0xCB
LKAS_ALT = 0x110
CAM_0x362 = 0x362
LFA = 0x12A
SCC_CONTROL = 0x1A0
CRUISE_BUTTONS = 0x1CF
UDS = 0x730
ACAN_MOTION = 0x100
ACAN_SPEED = 0x500
RADAR_TRACKS = range(0x3A5, 0x3C5)
MAX_RT_ACCEL = 3.5


def canfd_frame(addr: int, bus: int, length: int, fields: dict[int, int] | None = None) -> libsafety_py.CANPacket:
  """A frame with the CAN FD CRC over its bytes. fields maps byte index to value, the rest are zero."""
  dat = bytearray(length)
  for index, value in (fields or {}).items():
    dat[index] = value
  crc = hkg_can_fd_checksum(addr, None, dat)
  dat[0], dat[1] = crc & 0xFF, crc >> 8
  return libsafety_py.make_CANPacket(addr, bus, bytes(dat))


def body_fields(body: list[int]) -> dict[int, int]:
  """Body bytes from data[3] onward, the part after the CRC and counter."""
  return {i + 3: value for i, value in enumerate(body)}


# the static ADAS frames: (address, length, body from data[3]), each exactly as SP sends them
STATIC_FRAMES = [
  (0x1E0, 16, [0x02] + [0x00] * 12),
  (0x345, 8, [0x15, 0x00, 0x56, 0x00, 0x00]),
  (0x38C, 32, [0xF7, 0x9F] + [0x00] * 27),
  (0x160, 16, [0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFC, 0x01, 0x00, 0xA8, 0x00, 0x10, 0x00]),
  (0x1EA, 32, [0x08] + [0x00] * 11 + [0xFF] + [0x00] * 13 + [0x0F, 0x0F, 0x00]),
  (0x200, 8, [0x0C, 0x40, 0x1A, 0x00, 0x00]),
  (0x1DA, 32, [0x22, 0x00, 0x31] + [0x00] * 26),
]

# the live cluster and blind-spot frames: checked for their CRC only
LIVE_FRAMES = [(0x161, 32), (0x162, 32), (0x1E5, 16), (0x1BA, 24)]


class TestHyundaiEv6Hda2Long(hyundai_common.HyundaiLongitudinalBase, common.CarSafetyTest, common.AngleSteeringSafetyTest):
  """2025 EV6 HDA II openpilot longitudinal with the stock ADAS ECU's steering frames (safety param 0x7895). Debug only."""

  DBC = "hyundai_canfd_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hyundaiCanfd
  SAFETY_PARAM = EV6_LONG_PARAM

  TX_MSGS = [[LKAS_ALT, 0], [CAM_0x362, 0], [CRUISE_BUTTONS, 1], [LFA_ALT, 1], [LFA, 1], [0x1E0, 1], [SCC_CONTROL, 1],
             [0x1BA, 1], [0x1E5, 1], [ACAN_MOTION, 0], [ACAN_SPEED, 0], [UDS, 1], [0x160, 1], [0x161, 1], [0x162, 1],
             [0x1EA, 1], [0x200, 1], [0x345, 1], [0x38C, 1], [0x1DA, 1]]
  RELAY_MALFUNCTION_ADDRS = {0: (LKAS_ALT, CAM_0x362, ACAN_MOTION, ACAN_SPEED),
                             1: (LFA_ALT, LFA, 0x1E0, SCC_CONTROL, 0x1BA, 0x1E5, 0x160, 0x161, 0x162, 0x1EA, 0x200, 0x345, 0x38C, 0x1DA)}
  # the camera's LKAS_ALT and CAM_0x362 are forwarded to the car unless openpilot may steer (test_forward_permission)
  # the ACAN frames are statically blocked camera to car; the radar tracks never reach the camera
  FWD_BLACKLISTED_ADDRS = {0: list(RADAR_TRACKS), 2: [ACAN_MOTION, ACAN_SPEED]}

  DISABLED_ECU_UDS_MSG = (UDS, 1)

  PT_BUS = 1
  SCC_BUS = 1
  STEER_BUS = 1
  BUTTONS_TX_BUS = 1
  STANDSTILL_THRESHOLD = 12  # 0.375 kph
  GAS_MSG = ("ACCELERATOR", "ACCELERATOR_PEDAL")

  STEER_ANGLE_MAX = 360
  DEG_TO_CAN = 10
  LATERAL_FREQUENCY = 100  # Hz

  MAX_ACCEL = MAX_RT_ACCEL
  MIN_ACCEL = -MAX_RT_ACCEL

  cnt_angle_cmd = 0

  def setUp(self):
    super().setUp()
    self.VM = VehicleModel(ev6_car_params())
    self.params = CarControllerParams(ev6_car_params())

  def _gear_msg(self, gear):
    return self.packer.make_can_msg_safety("ACCELERATOR", self.PT_BUS, {"GEAR": gear, "ACCELERATOR_PEDAL": 0})

  def _angle_cmd_msg(self, angle: float, enabled: bool, increment_timer: bool = True, **extra):
    values = {"ADAS_StrAnglReqVal": angle, "ADAS_ActvACILvl2Sta": 2 if enabled else 1, "ADAS_ACIAnglTqRedcGainVal": 0}
    values.update(extra)
    if increment_timer:
      self.safety.set_timer(self.__class__.cnt_angle_cmd * int(1e6 / self.LATERAL_FREQUENCY))
      self.__class__.cnt_angle_cmd += 1
    return self.packer.make_can_msg_safety("LFA_ALT", self.STEER_BUS, values)

  def _angle_meas_msg(self, angle: float):
    return self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_EstStrAnglVal": angle})

  def _speed_msg(self, speed_ms):
    # wheel speeds in m/s, sent as km/h counts (0.03125 km/h each)
    return self._wheel_speed_counts_msg(speed_ms * 3.6 / 0.03125)

  def _vehicle_moving_msg(self, counts):
    # the standstill threshold is in raw wheel speed counts
    return self._wheel_speed_counts_msg(counts)

  def _wheel_speed_counts_msg(self, counts):
    values = {f"WHL_Spd{pos}Val": counts * 0.03125 for pos in ("FL", "FR", "RL", "RR")}
    return self.packer.make_can_msg_safety("WHEEL_SPEEDS", self.PT_BUS, values)

  def _speed_msg_2(self, speed: float):
    # the EV6 path has one speed source: no second speed to cross-check
    return None

  def _user_brake_msg(self, brake):
    return self.packer.make_can_msg_safety("TCS", self.PT_BUS, {"DriverBraking": brake})

  def _user_gas_msg(self, gas):
    return self.packer.make_can_msg_safety("ACCELERATOR", self.PT_BUS, {"ACCELERATOR_PEDAL": gas, "GEAR": DRIVE_GEAR})

  def _pcm_status_msg(self, enable):
    # long mode never reads the stock cruise state
    return self.packer.make_can_msg_safety("SCC_CONTROL", self.SCC_BUS, {"ACCMode": 1 if enable else 0})

  def _button_msg(self, buttons, main_button=0, bus=None, normal_main_button=0):
    if bus is None:
      bus = self.PT_BUS
    return self.packer.make_can_msg_safety("CRUISE_BUTTONS", bus, {"CRUISE_BUTTONS": buttons, "ADAPTIVE_CRUISE_MAIN_BTN": main_button,
                                                                 "NORMAL_CRUISE_MAIN_BTN": normal_main_button})

  def _accel_msg(self, accel: float):
    return self.packer.make_can_msg_safety("SCC_CONTROL", 1, {"aReqRaw": accel, "aReqValue": accel})

  def _rx_checked_msgs(self):
    # every RX-checked message must be seen for its freshness check to pass
    self._rx(self._gear_msg(DRIVE_GEAR))
    self._rx(self._user_brake_msg(0))
    self._rx(self._button_msg(0))

  def _start_ownership(self, speed=10.):
    """Controls allowed, moving, measured at 0 deg, and one accepted active LFA_ALT frame."""
    self._rx_checked_msgs()
    self.safety.set_controls_allowed(False)
    self._rx(self._button_msg(0))
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(speed)
    self._reset_angle_measurement(0)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def _set_mode(self, param):
    self.safety.set_safety_hooks(self.SAFETY_MODEL, param)
    self.safety.init_tests()

  # *** overrides for the generic angle tests: this mode steers only while permitted ***

  def test_rt_limits(self):
    self._rx_checked_msgs()
    self._reset_speed_measurement(10)
    super().test_rt_limits()

  def test_angle_cmd_when_enabled(self):
    # steering is permitted only when moving in drive with controls, so a stopped car refuses an active frame
    self._start_ownership()
    self._reset_speed_measurement(0)
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self._reset_speed_measurement(10)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def test_angle_cmd_when_disabled(self):
    # an inactive frame is judged against the measured angle, with or without controls
    for controls_allowed in (True, False):
      self.safety.set_controls_allowed(controls_allowed)
      for angle_meas in range(-90, 91, 10):
        self._reset_angle_measurement(angle_meas)
        for angle_cmd in range(-90, 91, 10):
          self._set_prev_desired_angle(angle_cmd)
          self.assertEqual(angle_cmd == angle_meas, self._tx(self._angle_cmd_msg(angle_cmd, False)))

  def test_angle_violation(self):
    # a violation blocks the frame; the next in-limit frame is judged against the measured angle again
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(90, True)))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def test_lateral_accel_limit(self):
    for speed in np.linspace(0, 40, 100):
      speed = max(speed, 1)
      # match the CAN wheel speed encoding and the rounding in UPDATE_VEHICLE_SPEED
      speed = round(round((speed + 1) * 3.6 / 0.03125) * 0.03125 / 3.6, 3) - 1
      for sign in (-1, 1):
        self._start_ownership(speed + 1)  # safety fudges the speed by 1 m/s

        max_angle_float = get_max_angle_vm(max(speed, 1), self.VM, self.params)
        max_angle_can = min(safety_max_can(max_angle_float), self.STEER_ANGLE_MAX * self.DEG_TO_CAN)
        self.safety.set_desired_angle_last(sign * max_angle_can)
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_angle_can / self.DEG_TO_CAN, True)))

        over_can = safety_max_can(max_angle_float, 1)
        self.safety.set_desired_angle_last(sign * max_angle_can)
        should_tx = over_can >= self.STEER_ANGLE_MAX * self.DEG_TO_CAN
        over_can_clipped = min(over_can, self.STEER_ANGLE_MAX * self.DEG_TO_CAN)
        self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(sign * over_can_clipped / self.DEG_TO_CAN, True)))

  def test_lateral_jerk_limit(self):
    for speed in np.linspace(0, 40, 100):
      speed = round(round((speed + 1) * 3.6 / 0.03125) * 0.03125 / 3.6, 3) - 1
      for sign in (-1, 1):
        self._start_ownership(speed + 1)
        max_delta_float = get_max_angle_delta_vm(max(speed, 1), self.VM, self.params)

        max_delta_can = safety_max_can(max_delta_float)
        self.safety.set_desired_angle_last(0)
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_delta_can / self.DEG_TO_CAN, True)))
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_delta_can / self.DEG_TO_CAN, True)))
        self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

        over_delta_can = safety_max_can(max_delta_float, 1)
        self.safety.set_desired_angle_last(0)
        self.assertFalse(self._tx(self._angle_cmd_msg(sign * over_delta_can / self.DEG_TO_CAN, True)))

  def test_angle_5_deg_per_frame_at_low_speed(self):
    # at low speed the EV6 model allows a 5 deg step per frame in either direction
    for sign in (-1, 1):
      self._start_ownership(speed=2.)
      self.safety.set_desired_angle_last(0)
      self.assertTrue(self._tx(self._angle_cmd_msg(sign * 5.0, True)))

  def test_angle_jerk_rejected_at_speed(self):
    # the same 5 deg step is past the jerk limit at highway speed
    for sign in (-1, 1):
      self._start_ownership(speed=30.)
      self.safety.set_desired_angle_last(0)
      self.assertFalse(self._tx(self._angle_cmd_msg(sign * 5.0, True)))

  # *** the wind-mode frames ***

  def test_exact_selector(self):
    # only the exact 0x7895 word admits this mode; neighbouring words keep their own TX lists
    for word in (0x7894, 0x7897, 0x7995, 0x789D, 0x78B5, 0x7815, 0x5495):
      with self.subTest(word=hex(word)):
        self._set_mode(word)
        self.safety.set_controls_allowed(True)
        self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
        self.assertFalse(self._tx(canfd_frame(ACAN_SPEED, 0, 16)))
        self.assertFalse(self._tx(canfd_frame(ACAN_MOTION, 0, 24)))
        self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x3A5))  # the radar tracks still reach the camera
    self._set_mode(EV6_LONG_PARAM)

  def test_stock_word_admits_no_long(self):
    self._set_mode(EV6_STOCK_PARAM)
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self.assertFalse(self._tx(canfd_frame(ACAN_SPEED, 0, 16)))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x3A5))
    self._set_mode(EV6_LONG_PARAM)

  def test_lkas_alt_blocked(self):
    # the camera's LKAS_ALT is never a steering command here, owned or not
    self._start_ownership()
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(LKAS_ALT, 0, {"LKA_SysIndReq": 2, "LKA_StrSnd": 0})))
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(LKAS_ALT, 0, {"LKA_SysIndReq": 1})))

  def test_wrong_length_rejected(self):
    self._start_ownership()
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(LFA_ALT, self.STEER_BUS, bytes(8))))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(CAM_0x362, 0, bytes(24))))

  def test_steer_frame_shape(self):
    # inactive frames need zero gain, and the ADAS ECU's own zero bytes must stay zero
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(0, False, ADAS_ACIAnglTqRedcGainVal=0.004)))  # gain 1 on an inactive frame
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, ADAS_ActvACISta=1)))  # low nibble of byte 3 must be zero
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, FCA_ESA_ActvSta=1)))  # byte 7
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, ADAS_ACIAnglTqRedcGainVal=1.004)))  # gain 251 > 250
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, FCA_ESA_TqBstGainVal=0.004)))  # byte 8 must be zero
    for level in (0, 3):  # only the active (2) and inactive (1) levels are steering frames
      self.assertFalse(self._tx(self._angle_cmd_msg(0, True, ADAS_ActvACILvl2Sta=level)))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True, ADAS_ACIAnglTqRedcGainVal=1.0)))  # gain 250 is the top

  def test_both_safety_copies_agree_with_a_running_clock(self):
    # 2026-12-20 on the car: reading the hardware timer in each copy (not the shared safety_ts) stored a different
    # ownership timestamp in copy A and B, and the 1 Hz tick latched FAULT_SAFETY_REDUNDANCY for the whole drive.
    self._start_ownership()
    self.safety.set_timer(1_000_000)
    self.safety.set_timer_step(1)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True, increment_timer=False)))
    self.safety.safety_tick()
    self.assertFalse(self.safety.safety_redundancy_fault)

  def test_steer_cmd_needs_permission(self):
    # a stopped car refuses an active command, but the inactive frame still follows the measurement
    self._start_ownership()
    self._reset_speed_measurement(0)
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, False)))

  def test_lfa_frame_checksum(self):
    self._start_ownership()
    msg = self._angle_cmd_msg(0.1, True)
    msg.data[0] ^= 0xFF
    self.assertFalse(self._tx(msg))

  def test_each_permission_term_alone_withdraws_steering(self):
    # from an owned state, each permission term turned off on its own must stop steering
    cases = {
      "controls": lambda: self.safety.set_controls_allowed(False),
      "vehicle_moving": lambda: self._reset_speed_measurement(0),
      "drive": lambda: self._rx(self._gear_msg(0)),
      "eps_fault": lambda: self._rx(self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_ADAS_AciFltSig_Lv2": 1})),
      "brake": lambda: self._rx(self._user_brake_msg(1)),
    }
    for name, withdraw in cases.items():
      with self.subTest(term=name):
        self._start_ownership()
        withdraw()
        if name != "controls":
          self.safety.set_controls_allowed(True)  # a brake frame can drop controls, so only this term is left false
        self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))

  def test_gas_keeps_lateral_and_withdraws_longitudinal(self):
    # gas does not withdraw steering, and the camera stays blocked while openpilot steers
    self._start_ownership()
    self._rx(self._user_gas_msg(1.))
    self.assertTrue(self.safety.get_gas_pressed_prev())
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))
    for address in (LKAS_ALT, CAM_0x362):
      self.assertEqual(-1, self.safety.safety_fwd_hook(2, address), hex(address))
    # longitudinal does withdraw: no accel while the gas is pressed
    self.assertFalse(self._tx(self._accel_msg(1.0)))
    self.assertTrue(self._tx(self._accel_msg(0.0)))

  def test_gas_keeps_every_other_steering_gate(self):
    for kwargs in ({"speed": 0.}, {"gear": 0}, {"eps": 1}):
      with self.subTest(**kwargs):
        self._start_ownership()
        self._rx(self._user_gas_msg(1.))
        if "speed" in kwargs:
          self._reset_speed_measurement(0)
        if "gear" in kwargs:
          self._rx(self._gear_msg(0))
        if "eps" in kwargs:
          self._rx(self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_ADAS_AciFltSig_Lv2": 1}))
        self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
        self.assertNotEqual(-1, self.safety.safety_fwd_hook(2, LKAS_ALT))

  def test_brake_withdraws_steering_and_cancels_controls(self):
    self._start_ownership()
    self._rx(self._user_brake_msg(1))
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))
    # an inactive frame is still allowed, so steering hands back cleanly
    self.assertTrue(self._tx(self._angle_cmd_msg(0, False)))

  def test_ownership_ends_on_controls_off(self):
    self._start_ownership()
    self.assertTrue(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))
    self.safety.set_controls_allowed(False)
    self._rx(self._button_msg(0))
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))

  def test_cam_0x362_owned_only(self):
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))  # not owned yet
    self._start_ownership()
    self.assertTrue(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))

  def test_cam_0x362_bad_checksum_rejected(self):
    self._start_ownership()
    cam = self.packer.make_can_msg_safety(CAM_0x362, 0, {})
    cam.data[0] ^= 0xFF
    self.assertFalse(self._tx(cam))

  def test_ownership_times_out(self):
    self._start_ownership()
    self.assertTrue(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))
    last_frame_ts = (self.__class__.cnt_angle_cmd - 1) * int(1e6 / self.LATERAL_FREQUENCY)
    self.safety.set_timer(last_frame_ts + int(5e5))  # past the 300 ms owner timeout
    self._rx_checked_msgs()
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))

  def test_forward_permission_rules(self):
    # while permitted, the camera's LKAS_ALT and CAM_0x362 do not reach the car; radar tracks never reach the camera
    self.safety.set_controls_allowed(False)
    for address in (LKAS_ALT, CAM_0x362):
      self.assertEqual(0, self.safety.safety_fwd_hook(2, address), hex(address))
    self._start_ownership()
    for address in (LKAS_ALT, CAM_0x362):
      self.assertEqual(-1, self.safety.safety_fwd_hook(2, address), hex(address))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, SCC_CONTROL))  # other camera messages still pass
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, RADAR_TRACKS[0]))
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, RADAR_TRACKS[-1]))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, RADAR_TRACKS[-1] + 1))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, RADAR_TRACKS[0] - 1))

  def test_forward_permission_follows_brake_not_gas(self):
    self._start_ownership()
    self._rx(self._user_gas_msg(1.))
    self.assertEqual(-1, self.safety.safety_fwd_hook(2, LKAS_ALT))
    self._rx(self._user_brake_msg(1))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, LKAS_ALT))

  def test_lfa_status_frame_is_exact_stock_pattern(self):
    self._start_ownership()
    for sys_ind in (0x40, 0x80):
      with self.subTest(sys_ind=hex(sys_ind)):
        self.assertTrue(self._tx(canfd_frame(LFA, 1, 16, {4: sys_ind, 11: 0x04})))
    self.assertTrue(self._tx(canfd_frame(LFA, 1, 16, {3: 0x18, 4: 0x80, 11: 0x04})))
    for fields in ({3: 0x18, 4: 0x40, 11: 0x04}, {4: 0x80}, {4: 0x80, 11: 0x05}, {4: 0x80, 11: 0x04, 5: 1}, {3: 1, 4: 0x40, 11: 4},
                   {4: 0x00, 11: 0x04}):
      with self.subTest(fields=fields):
        self.assertFalse(self._tx(canfd_frame(LFA, 1, 16, fields)))

  def test_lfa_status_lanes_recognised_only_while_active(self):
    self._start_ownership()
    self.assertFalse(self._tx(canfd_frame(LFA, 1, 16, {3: 0x18, 4: 0x40, 11: 4})))
    self.assertTrue(self._tx(canfd_frame(LFA, 1, 16, {3: 0x18, 4: 0x80, 11: 4})))

  def test_acan_0x100_motion_is_free_and_fixed_bytes_are_exact(self):
    fixed = {12: 0xFF, 13: 0x1F, 16: 0x55, 17: 0xFF, 18: 0xFF}
    motion = {4: 0x12, 5: 0x34, 6: 0x56, 7: 0x78, 8: 0x9A, 9: 0xBC, 14: 0xDE, 15: 0xF0}
    self._start_ownership()
    self.assertTrue(self._tx(canfd_frame(ACAN_MOTION, 0, 24, {**fixed, **motion})))
    self.assertTrue(self._tx(canfd_frame(ACAN_MOTION, 0, 24, {**fixed, 20: 0xA0})))
    self.assertFalse(self._tx(canfd_frame(ACAN_MOTION, 0, 24, {**fixed, 20: 0x01})))
    for index in (3, 10, 11, 12, 13, 16, 17, 18, 19, 21, 22, 23):
      with self.subTest(index=index):
        wrong = {**fixed, index: 0x01}
        self.assertFalse(self._tx(canfd_frame(ACAN_MOTION, 0, 24, wrong)))

  def test_acan_0x500_speed_only(self):
    self._start_ownership()
    self.assertTrue(self._tx(canfd_frame(ACAN_SPEED, 0, 16, {3: 0x55})))  # byte 3 is the speed
    for index in range(4, 16):
      with self.subTest(index=index):
        self.assertFalse(self._tx(canfd_frame(ACAN_SPEED, 0, 16, {index: 1})))

  def test_static_frame_bodies_are_exact(self):
    self._start_ownership()
    for addr, length, body in STATIC_FRAMES:
      with self.subTest(addr=hex(addr)):
        self.assertTrue(self._tx(canfd_frame(addr, 1, length, body_fields(body))))
        for index in range(len(body)):
          wrong = list(body)
          wrong[index] ^= 0x01
          self.assertFalse(self._tx(canfd_frame(addr, 1, length, body_fields(wrong))), index)

  def test_live_frames_need_only_their_checksum(self):
    self._start_ownership()
    for addr, length in LIVE_FRAMES:
      with self.subTest(addr=hex(addr)):
        self.assertTrue(self._tx(canfd_frame(addr, 1, length, {3: 0x5A, 8: 3, length - 1: 0x77})))
        bad = canfd_frame(addr, 1, length, {3: 0x5A})
        bad.data[0] ^= 0xFF
        self.assertFalse(self._tx(bad))

  def test_static_frames_need_their_checksum(self):
    self._start_ownership()
    for addr, length, body in STATIC_FRAMES:
      with self.subTest(addr=hex(addr)):
        bad = canfd_frame(addr, 1, length, body_fields(body))
        bad.data[1] ^= 0xFF
        self.assertFalse(self._tx(bad))

  def test_uds_only_tester_present(self):
    self.assertTrue(self._tx(libsafety_py.make_CANPacket(UDS, 1, b"\x02\x3E\x80\x00\x00\x00\x00\x00")))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(UDS, 1, b"\x03\xAA\xAA\x00\x00\x00\x00\x00")))

  def test_accel_limits_are_3p5_both_ways(self):
    self._start_ownership()
    for accel, allowed in ((3.5, True), (3.51, False), (-3.5, True), (-3.51, False), (0.0, True)):
      with self.subTest(accel=accel):
        self.assertEqual(allowed, self._tx(self._accel_msg(accel)))

  def test_accel_frame_needs_rx_checks_valid(self):
    self._start_ownership()
    self.safety.set_timer(int(2e6))
    self.safety.safety_tick()
    self.assertFalse(self._tx(self._accel_msg(0.0)))

  def test_accel_raw_and_value_checked_separately(self):
    self._start_ownership()
    for raw, value, allowed in ((0.0, 3.51, False), (3.51, 0.0, False), (0.0, 0.5, True), (0.5, 0.0, True)):
      with self.subTest(raw=raw, value=value):
        self.assertEqual(allowed, self._tx(self.packer.make_can_msg_safety("SCC_CONTROL", 1, {"aReqRaw": raw, "aReqValue": value})))
    self.assertTrue(self._tx(self.packer.make_can_msg_safety("SCC_CONTROL", 1, {"aReqRaw": 0.0, "aReqValue": 0.0})))

  def test_inactive_accel_needs_zero_mode_and_zero_accel(self):
    # a frame with a cruise mode set, or with any accel, is not an inactive frame: it restarts the count
    self._start_ownership()
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertTrue(self._tx(self.packer.make_can_msg_safety("SCC_CONTROL", 1, {"ACCMode": 4, "aReqRaw": 0.0, "aReqValue": 0.0})))
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._accel_msg(0.5)))
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertTrue(self.safety.get_controls_allowed())

  def test_inactive_accel_ten_frames_turn_controls_off(self):
    self._start_ownership()
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_inactive_accel_count_restarts_on_enable(self):
    self._start_ownership()
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    # controls drop, then a RESUME press and release enable them again: the count starts over
    self.safety.set_controls_allowed(False)
    self._rx(self._button_msg(0))
    self._rx(self._button_msg(hyundai_common.Buttons.RESUME))
    self._rx(self._button_msg(0))
    self.assertTrue(self.safety.get_controls_allowed())
    for _ in range(9):
      self.assertTrue(self._tx(self._accel_msg(0.0)))
    self.assertTrue(self.safety.get_controls_allowed())

  def test_cancel_refused_by_cruise_engaged_prev_rule(self):
    # SP's CANCEL rule needs cruise_engaged_prev, which this mode never sets: CANCEL is refused (see the report)
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._button_msg(hyundai_common.Buttons.CANCEL, bus=1)))
    self.assertTrue(self._tx(self._button_msg(hyundai_common.Buttons.RESUME, bus=1)))
    self.assertFalse(self._tx(self._button_msg(hyundai_common.Buttons.SET, bus=1)))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self._button_msg(hyundai_common.Buttons.RESUME, bus=1)))  # resume needs controls

  def test_main_button_withdraws_until_clean_sample(self):
    self.safety.set_controls_allowed(True)
    self._rx(self._button_msg(0, main_button=1))
    self.assertFalse(self.safety.get_controls_allowed())
    # the held main button keeps controls off
    self._rx(self._button_msg(0, main_button=1))
    self.assertFalse(self.safety.get_controls_allowed())
    self._rx(self._button_msg(0))  # clean sample releases the hold
    self._rx(self._button_msg(hyundai_common.Buttons.SET))  # SET falling edge is needed to re-enter
    self._rx(self._button_msg(0))
    self.assertTrue(self.safety.get_controls_allowed())

  def test_normal_main_button_withdraws(self):
    self.safety.set_controls_allowed(True)
    self._rx(self._button_msg(0, normal_main_button=1))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_cancel_withdraws_controls(self):
    self.safety.set_controls_allowed(True)
    self._rx(self._button_msg(hyundai_common.Buttons.CANCEL))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_rx_checks_invalid_blocks_every_frame(self):
    self._start_ownership()
    self.safety.set_timer(int(2e6))
    self.safety.safety_tick()
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self.assertFalse(self._tx(self._accel_msg(0.0)))
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, 0, {})))
    self.assertFalse(self._tx(self._button_msg(hyundai_common.Buttons.RESUME)))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(UDS, 1, b"\x02\x3E\x80\x00\x00\x00\x00\x00")))
    # without permission the camera's steering is not held back, even though it is otherwise forwarded to the car
    self.assertEqual(0, self.safety.safety_fwd_hook(2, LKAS_ALT))

  def test_stock_hda2_frames_not_admitted_as_long(self):
    # the stock-SCC word's LKAS_ALT is still its own steering: the long mode's CAM and LFA lists are not in it
    self._set_mode(EV6_STOCK_PARAM)
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(canfd_frame(LFA, 1, 16, {4: 0x80, 11: 4})))
    self.assertFalse(self._tx(canfd_frame(ACAN_SPEED, 0, 16)))
    self._set_mode(EV6_LONG_PARAM)


if __name__ == "__main__":
  import unittest
  unittest.main()
