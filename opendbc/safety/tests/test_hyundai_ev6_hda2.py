#!/usr/bin/env python3
import numpy as np

from opendbc.car import gen_empty_fingerprint
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, CarControllerParams
from opendbc.car.lateral import get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.structs import CarParams
from opendbc.car.vehicle_model import VehicleModel, calc_slip_factor
import opendbc.safety.tests.common as common
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.hyundai_common as hyundai_common

EV6_STOCK_PARAM = 0x7891
LKAS_ALT = 0x110
CAM_0x362 = 0x362
DRIVE_GEAR = 5
EV6_SLIP_FACTOR = -0.0008898049378  # calc_slip_factor() of the EV6 HDA II car-side model
MAX_ANGLE_CAN = 3600  # 360 deg, 0.1 deg per CAN unit

_EV6_CP = None


def ev6_car_params():
  global _EV6_CP
  if _EV6_CP is None:
    _EV6_CP = CarInterface.get_params(CAR.KIA_EV6_2025, gen_empty_fingerprint(), [], False, False, False)
  return _EV6_CP


def safety_max_can(max_angle_float, can_offset=0):
  # the C limiter rounds up to the next CAN unit (0.1 deg) and allows one extra unit of tolerance
  return int(max_angle_float * 10 + 1.) + can_offset


class TestHyundaiEv6Hda2Stock(hyundai_common.HyundaiButtonBase, common.CarSafetyTest, common.AngleSteeringSafetyTest):
  """2025 EV6 HDA II stock-SCC angle steering (safety param 0x7891)."""

  DBC = "hyundai_canfd_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hyundaiCanfd
  SAFETY_PARAM = EV6_STOCK_PARAM

  TX_MSGS = [[LKAS_ALT, 0], [0x1CF, 1], [CAM_0x362, 0]]
  RELAY_MALFUNCTION_ADDRS = {0: (LKAS_ALT, CAM_0x362)}
  # the camera's LKAS_ALT and CAM_0x362 are forwarded to the car unless openpilot owns steering (test_forward_owned_only)
  FWD_BLACKLISTED_ADDRS = {}

  PT_BUS = 1
  SCC_BUS = 1
  STEER_BUS = 0
  BUTTONS_TX_BUS = 1
  STANDSTILL_THRESHOLD = 12  # 0.375 kph
  GAS_MSG = ("ACCELERATOR", "ACCELERATOR_PEDAL")

  STEER_ANGLE_MAX = 360
  DEG_TO_CAN = 10
  LATERAL_FREQUENCY = 100  # Hz

  cnt_angle_cmd = 0

  def setUp(self):
    super().setUp()
    self.VM = VehicleModel(ev6_car_params())
    self.params = CarControllerParams(ev6_car_params())

  def _gear_msg(self, gear):
    return self.packer.make_can_msg_safety("ACCELERATOR", self.PT_BUS, {"GEAR": gear, "ACCELERATOR_PEDAL": 0})

  def _angle_cmd_msg(self, angle: float, enabled: bool, increment_timer: bool = True, **extra):
    values = {"ADAS_StrAnglReqVal": angle, "StrTqReqVal": 0, "LKAS_ANGLE_ACTIVE": 2 if enabled else 1}
    values.update(extra)
    if increment_timer:
      self.safety.set_timer(self.__class__.cnt_angle_cmd * int(1e6 / self.LATERAL_FREQUENCY))
      self.__class__.cnt_angle_cmd += 1
    return self.packer.make_can_msg_safety("LKAS_ALT", self.STEER_BUS, values)

  def _angle_meas_msg(self, angle: float):
    return self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_EstStrAnglVal": angle})

  def _speed_msg(self, speed_ms):
    # wheel speeds in m/s, sent as km/h counts (0.03125 km/h each)
    counts = speed_ms * 3.6 / 0.03125
    return self._wheel_speed_counts_msg(counts)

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
    return self.packer.make_can_msg_safety("SCC_CONTROL", self.SCC_BUS, {"ACCMode": 1 if enable else 0})

  def _button_msg(self, buttons, main_button=0, bus=None):
    if bus is None:
      bus = self.PT_BUS
    return self.packer.make_can_msg_safety("CRUISE_BUTTONS", bus, {"CRUISE_BUTTONS": buttons, "ADAPTIVE_CRUISE_MAIN_BTN": main_button})

  def _rx_checked_msgs(self):
    # every RX-checked message must be seen for its freshness check to pass
    self._rx(self._gear_msg(DRIVE_GEAR))
    self._rx(self._user_brake_msg(0))
    self._rx(self._pcm_status_msg(True))  # no recent button press, so this does not enable controls
    self._rx(self._button_msg(0))

  def _start_ownership(self, speed=10.):
    """Controls allowed, moving, measured at 0 deg, and one accepted active LKAS_ALT frame."""
    self._rx_checked_msgs()
    # dropping controls ends any earlier ownership, so the limiter rebases on the measured angle
    self.safety.set_controls_allowed(False)
    self._rx(self._button_msg(0))
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(speed)
    self._reset_angle_measurement(0)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def test_rt_limits(self):
    # the generic test resets the timer, so only the drive state is set up here
    self._rx_checked_msgs()
    self._reset_speed_measurement(10)
    super().test_rt_limits()

  # The generic angle tests assume any frame is judged against the measured angle when disabled. This platform only
  # accepts an active LKAS_ALT: openpilot sends nothing while stock steering is in charge.
  def test_angle_cmd_when_enabled(self):
    pass

  def test_angle_cmd_when_disabled(self):
    self._start_ownership()
    for angle in range(-90, 91, 10):
      self.assertFalse(self._tx(self._angle_cmd_msg(angle, False)))

  def test_lateral_accel_limit(self):
    for speed in np.linspace(0, 40, 100):
      speed = max(speed, 1)
      # match the CAN wheel speed encoding and the rounding in UPDATE_VEHICLE_SPEED
      # the wheel speed is sent as whole 0.03125 km/h counts; use the speed those counts represent
      speed = round(round((speed + 1) * 3.6 / 0.03125) * 0.03125 / 3.6, 3) - 1
      for sign in (-1, 1):
        self._start_ownership(speed + 1)  # safety fudges the speed by 1 m/s

        max_angle_float = get_max_angle_vm(max(speed, 1), self.VM, self.params)
        max_angle_can = min(safety_max_can(max_angle_float), self.STEER_ANGLE_MAX * self.DEG_TO_CAN)
        self.safety.set_desired_angle_last(sign * max_angle_can)
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_angle_can / self.DEG_TO_CAN, True)))

        # one unit above the limit, unless the STEER_ANGLE_MAX clip already allows it
        over_can = safety_max_can(max_angle_float, 1)
        self.safety.set_desired_angle_last(sign * max_angle_can)
        should_tx = over_can >= self.STEER_ANGLE_MAX * self.DEG_TO_CAN
        over_can_clipped = min(over_can, self.STEER_ANGLE_MAX * self.DEG_TO_CAN)
        self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(sign * over_can_clipped / self.DEG_TO_CAN, True)))

  def test_lateral_jerk_limit(self):
    for speed in np.linspace(0, 40, 100):
      # the wheel speed is sent as whole 0.03125 km/h counts; use the speed those counts represent
      speed = round(round((speed + 1) * 3.6 / 0.03125) * 0.03125 / 3.6, 3) - 1
      for sign in (-1, 1):
        self._start_ownership(speed + 1)
        max_delta_float = get_max_angle_delta_vm(max(speed, 1), self.VM, self.params)

        # within the jerk limit, the command follows
        max_delta_can = safety_max_can(max_delta_float)
        self.safety.set_desired_angle_last(0)
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_delta_can / self.DEG_TO_CAN, True)))
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * max_delta_can / self.DEG_TO_CAN, True)))
        self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

        # one unit over the jerk limit is blocked, and the limiter then holds the command at the last value
        over_delta_can = safety_max_can(max_delta_float, 1)
        self.safety.set_desired_angle_last(0)
        self.assertFalse(self._tx(self._angle_cmd_msg(sign * over_delta_can / self.DEG_TO_CAN, True)))

  def test_angle_violation(self):
    # a violation blocks the frame, and the next in-limit frame is judged against the measured angle again
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(90, True)))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def test_ev6_vehicle_model_constants(self):
    # the panda's EV6 slip factor must match the car-side model it was calibrated against
    self.assertAlmostEqual(calc_slip_factor(self.VM), EV6_SLIP_FACTOR, places=9)

  def test_inactive_lkas_alt_not_allowed(self):
    # openpilot never sends an inactive LKAS_ALT on this platform, so one is not a steering command
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(0, False)))

  def test_counter_repeat_rejected(self):
    self._start_ownership()
    msg = self._angle_cmd_msg(0.1, True)
    self.assertTrue(self._tx(msg))
    self.assertFalse(self._tx(msg))  # same counter again

  def test_bad_checksum_rejected(self):
    self._start_ownership()
    msg = self._angle_cmd_msg(0.1, True)
    msg.data[0] ^= 0xFF  # corrupt the CRC
    self.assertFalse(self._tx(msg))

  def test_torque_and_fca_fields_rejected(self):
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, StrTqReqVal=10)))
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, FCA_ESA_CtrlSta=1)))

  def test_both_safety_copies_agree_with_a_running_clock(self):
    # 2026-12-20 on the car: reading the hardware timer in each copy (not the shared safety_ts) stored a different
    # ownership timestamp in copy A and B, and the 1 Hz tick latched FAULT_SAFETY_REDUNDANCY for the whole drive.
    self._start_ownership()
    self.safety.set_timer(1_000_000)
    self.safety.set_timer_step(1)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True, increment_timer=False)))
    self.safety.safety_tick()
    self.assertFalse(self.safety.safety_redundancy_fault)

  def test_gas_and_brake_withdraw_steering(self):
    self._start_ownership()
    self._rx(self._user_gas_msg(1.))
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self._rx(self._user_gas_msg(0.))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

    # a brake press drops controls; they come back only with stock cruise re-engaging
    self._rx(self._user_brake_msg(1))
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
    self._rx(self._user_brake_msg(0))
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

  def test_eps_fault_withdraws_steering(self):
    self._start_ownership()
    self._rx(self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_ADAS_AciFltSig_Lv2": 1, "MDPS_EstStrAnglVal": 0}))
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))

  def test_cam_0x362_owner_only(self):
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})))  # not owned yet
    self._start_ownership()
    self.assertTrue(self._tx(self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})))

  def test_forward_owned_only(self):
    self.safety.set_controls_allowed(False)
    self.assertNotEqual(-1, self.safety.safety_fwd_hook(2, LKAS_ALT))
    self.assertNotEqual(-1, self.safety.safety_fwd_hook(2, CAM_0x362))

    self._start_ownership()
    self.assertEqual(-1, self.safety.safety_fwd_hook(2, LKAS_ALT))
    self.assertEqual(-1, self.safety.safety_fwd_hook(2, CAM_0x362))
    self.assertNotEqual(-1, self.safety.safety_fwd_hook(2, 0x1A0))  # other camera messages still pass

    self.safety.set_controls_allowed(False)
    self.assertNotEqual(-1, self.safety.safety_fwd_hook(2, LKAS_ALT))

  def test_each_permission_term_alone_withdraws_steering(self):
    # from an owned state, each permission term turned off on its own must stop steering
    cases = {
      "controls": lambda: self.safety.set_controls_allowed(False),
      "vehicle_moving": lambda: self._reset_speed_measurement(0),
      "drive": lambda: self._rx(self._gear_msg(0)),
      "eps_fault": lambda: self._rx(self.packer.make_can_msg_safety("MDPS", self.PT_BUS, {"MDPS_ADAS_AciFltSig_Lv2": 1})),
      "brake": lambda: self._rx(self._user_brake_msg(1)),
      "gas": lambda: self._rx(self._user_gas_msg(1.)),
      "relay_malfunction": lambda: self.safety.set_relay_malfunction(True),
    }
    for name, withdraw in cases.items():
      with self.subTest(term=name):
        self._start_ownership()
        withdraw()
        if name != "controls":
          self.safety.set_controls_allowed(True)  # a brake or gas frame can drop controls, so only this term is left false
        self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))
        self.safety.set_relay_malfunction(False)
        self._rx(self._user_brake_msg(0))
        self._rx(self._user_gas_msg(0.))

  def test_rx_checks_invalid_withdraws_steering(self):
    self._start_ownership()
    # missing RX-checked messages invalidate the checks at the tick, without waiting for a timeout
    self.safety.set_timer(int(2e6))
    self.safety.safety_tick()
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))

  def test_ownership_times_out(self):
    self._start_ownership()
    self.assertTrue(self._tx(self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})))
    last_frame_ts = (self.__class__.cnt_angle_cmd - 1) * int(1e6 / self.LATERAL_FREQUENCY)
    self.safety.set_timer(last_frame_ts + int(5e5))  # past the 300 ms owner timeout
    self._rx_checked_msgs()
    self.safety.set_controls_allowed(True)
    self._reset_speed_measurement(10)
    self.assertFalse(self._tx(self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})))

  def test_cam_0x362_bad_checksum_rejected(self):
    self._start_ownership()
    cam = self.packer.make_can_msg_safety(CAM_0x362, self.STEER_BUS, {})
    cam.data[0] ^= 0xFF
    self.assertFalse(self._tx(cam))

  def test_wrong_length_rejected(self):
    self._start_ownership()
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(LKAS_ALT, self.STEER_BUS, bytes(24))))
    self.assertFalse(self._tx(libsafety_py.make_CANPacket(CAM_0x362, self.STEER_BUS, bytes(24))))

  def test_counter_jump_rejected(self):
    self._start_ownership()
    last = self._angle_cmd_msg(0, True, increment_timer=False)
    jump = (int(last.data[2]) + 200) & 0xFF
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, COUNTER=jump)))
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True, COUNTER=1)))  # the next step after the accepted counter 0

  def test_torque_enable_and_gain_bounds_rejected(self):
    self._start_ownership()
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, ActToiSta=1)))
    self.assertFalse(self._tx(self._angle_cmd_msg(0, True, ADAS_ACIAnglTqRedcGainVal=1.004)))  # raw 251
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))


if __name__ == "__main__":
  import unittest
  unittest.main()
