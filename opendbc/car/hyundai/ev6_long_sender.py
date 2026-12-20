"""EV6 HDA II (Wind) long: CAN frame encoders that replace the silenced 2025-26 ADAS ECU.

Pure encoders, no state: the callers (carcontroller, behind the startup gate) decide when to send and what to pass.
Templates and field encodings are the StarPilot ioniq5pe_long_sender.py KIA_EV6_2025 branch, with the static
payloads copied byte-for-byte and only the counter, checksum and live fields varied.
"""
from dataclasses import dataclass

import numpy as np

from opendbc.car import CanData
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum

NO_DISTANCE = 204.6  # m, "no value" in the 0.1 m distance fields (0x161 TARGET_DISTANCE, 0x162 LEAD_DISTANCE, ACC_ObjDist)

# While the driver overrides with the gas, the stock EV6 ADAS ECU blinks the set-speed group of 0x161:
# shown for 0.6 s, hidden for 0.4 s (100 Hz control frames).
OVERRIDE_BLINK_PERIOD = 100
OVERRIDE_BLINK_ON = 60

# Stock EV6 HDA II 0x1E5 bit 88 (low speed / standstill): set below 1.0 m/s, cleared above 1.6 m/s, always set in Park.
EV6_STANDSTILL_SET_SPEED = 1.0
EV6_STANDSTILL_CLEAR_SPEED = 1.6

# Static ADRV payloads by decimal CAN ID (0x160 352, 0x161 353, 0x162 354, 0x1BA 442, 0x1DA 474, 0x1E0 480, 0x1E5 485,
# 0x1EA 490, 0x200 512, 0x345 837, 0x38C 908), from the stock EV6 HDA II ADAS ECU (CV1 FBL6 1.00 1.03 250923).
EV6_ADRV_TEMPLATES = {
  352: bytes.fromhex('0000000000000000fffc0100a8001000'),
  474: bytes.fromhex('0000002200310000000000000000000000000000000000000000000000000000'),
  490: bytes.fromhex('000000080000000000000000000000ff000000000000000000000000000f0f00'),
  512: bytes.fromhex('0000000c401a0000'),
  837: bytes.fromhex('0000001500560000'),
  353: bytes.fromhex('0000000000000000c0fff0c003000040000000000000000000ff000000000000'),
  354: bytes.fromhex('0000002700000000c0ff00000000000000000000000000000000000000000000'),
  442: bytes.fromhex('0000000000000088020000000000000000010000000000ff'),
  485: bytes.fromhex('00000000000000000000220200000080'),
  480: bytes.fromhex('00000002000000000000000000000000'),
  908: bytes.fromhex('000000f79f000000000000000000000000000000000000000000000000000000'),
}
# Periods in 100 Hz ticks for the static ADRV frames that run on their own schedule.
EV6_ADRV_PERIODS = {352: 2, 474: 100, 490: 5, 512: 5, 837: 20, 480: 5, 908: 20}


@dataclass(frozen=True)
class EV6ClusterState:
  """Cluster/HUD content the stock EV6 HDA II ADAS ECU puts in 0x161/0x162/0x1E5."""
  override_frames: int = -1           # 100 Hz frames since the gas override began; -1 = no override
  desired_distance: float = NO_DISTANCE
  lead_distance: float | None = None  # same lead as ACC_ObjDist; None = no lead
  sign_speed: int | None = None       # ISLW_SpdCluMainDis; None = no fresh camera frame
  sign_flash: int = 2
  sign_extra: int = 0
  reverse: bool = False
  standstill: bool = False            # 0x1E5 bit 88, see ev6_standstill_flag


def ccnc_desired_headway(enabled: bool, v_ego: float) -> float:
  """Desired following distance sent in SCC_CONTROL NEW_SIGNAL_15 (and mirrored to 0x161 TARGET_DISTANCE)."""
  return min(max(round(1.625 * max(v_ego, 0.0), 1), 3.5), NO_DISTANCE) if enabled else NO_DISTANCE


def ev6_sign_flash(speed_warning: int, system_status: int, option_status: int) -> int:
  """0x162 SPEEDLIMIT_FLASH from FR_CMR_02_100ms: 4 overspeed, 1 sign system unavailable, 2 normal."""
  if speed_warning == 1:
    return 4
  return 1 if system_status != 0 or option_status == 7 else 2


def ev6_standstill_flag(previous: bool, v_ego: float, park: bool) -> bool:
  """0x1E5 bit 88 with the stock speed hysteresis (holds the previous value between the two thresholds)."""
  if park or v_ego < EV6_STANDSTILL_SET_SPEED:
    return True
  if v_ego > EV6_STANDSTILL_CLEAR_SPEED:
    return False
  return previous


def ev6_cluster_state(camera_sign, override_frames: int, enabled: bool, v_ego: float,
                      lead_distance: float | None, reverse: bool, standstill: bool = False) -> EV6ClusterState:
  """camera_sign: (ISLW_SpdCluMainDis, ISLW_SysSta, ISLA_SpdWrn, ISLA_AddtnlSign, ISLA_OptUsmSta) or None when stale."""
  sign = {}
  if camera_sign is not None:
    speed, system_status, speed_warning, extra, option_status = camera_sign
    sign = dict(sign_speed=int(speed), sign_flash=ev6_sign_flash(speed_warning, system_status, option_status),
                sign_extra=int(extra))
  return EV6ClusterState(override_frames=override_frames if enabled else -1,
                         desired_distance=ccnc_desired_headway(enabled, v_ego),
                         lead_distance=lead_distance, reverse=reverse, standstill=standstill, **sign)


def _set_value(msg: bytearray, sig, ival: int) -> None:
  i = sig.lsb // 8
  bits = sig.size
  if sig.size < 64:
    ival &= (1 << sig.size) - 1
  while 0 <= i < len(msg) and bits > 0:
    shift = sig.lsb % 8 if (sig.lsb // 8) == i else 0
    size = min(bits, 8 - shift)
    mask = ((1 << size) - 1) << shift
    msg[i] &= ~mask
    msg[i] |= (ival & ((1 << size) - 1)) << shift
    bits -= size
    ival >>= size
    i = i + 1 if sig.is_little_endian else i - 1


def _set_signals(packer, message_name: str, dat: bytearray, values: dict) -> None:
  dbc_msg = packer.dbc.name_to_msg[message_name]
  for name, value in values.items():
    sig = dbc_msg.sigs[name]
    ival = int(np.floor((value - sig.offset) / sig.factor + 0.5))
    if ival < 0:
      ival = (1 << sig.size) + ival
    _set_value(dat, sig, ival)


def _with_checksum(address: int, dat: bytearray) -> bytes:
  dat[0:2] = hkg_can_fd_checksum(address, None, dat).to_bytes(2, "little")
  return bytes(dat)


def template_frame(address: int, bus: int, counter: int) -> CanData:
  """Static EV6 ADRV payload with the counter in byte 2 and a fresh checksum."""
  d = bytearray(EV6_ADRV_TEMPLATES[address])
  d[2] = counter & 0xFF
  return CanData(address, _with_checksum(address, d), bus)


def adrv_periodic_frames(frame: int, bus: int) -> list[CanData]:
  return [template_frame(address, bus, frame // period) for address, period in EV6_ADRV_PERIODS.items() if frame % period == 0]


def _message_with_signals(packer, address: int, bus: int, counter: int, message_name: str, values: dict) -> CanData:
  d = bytearray(EV6_ADRV_TEMPLATES[address])
  d[2] = counter & 0xFF
  _set_signals(packer, message_name, d, values)
  return CanData(address, _with_checksum(address, d), bus)


def create_scc_control(packer, bus: int, *, enabled: bool, accel: float, stop_request: bool, cruise_standstill: bool,
                       gas_override: bool, set_speed: float, main_mode_acc: bool, lead_visible: bool,
                       lead_distance: float, lead_rel_speed: float, v_ego: float, jerk_lower: float = 1.0,
                       jerk_upper: float = 3.0, stop_accel: float | None = None) -> CanData:
  """SCC_CONTROL (0x1A0, 50 Hz) in the stock EV6 HDA II state encoding. COUNTER is auto-incremented by the packer.

  Not engaged: ACCMode 0, VSetDis 255, DISTANCE_SETTING 0. Engaged: ACCMode 1 (2 under gas override), DISTANCE_SETTING 2.
  stop_accel: gentle braking held under StopReq (None = zero accel).
  """
  accel = float(np.clip(accel, -3.5, 2.0))
  if not enabled or gas_override or stop_request:
    accel = 0.0
  if stop_accel is not None and enabled and stop_request and not gas_override:
    accel = float(np.clip(stop_accel, -3.5, 0.0))

  lead_visible = bool(enabled and lead_visible)
  values = {
    "ACCMode": 0 if not enabled else (2 if gas_override else 1),
    "MainMode_ACC": int(enabled),
    "StopReq": 1 if stop_request and enabled else 0,
    "CRUISE_STANDSTILL": 1 if cruise_standstill and stop_request and enabled else 0,
    "aReqValue": accel,
    "aReqRaw": accel,
    "VSetDis": 255 if not enabled else set_speed,
    "JerkLowerLimit": jerk_lower if enabled else 1.0,
    "JerkUpperLimit": jerk_upper if enabled else 3.0,
    "ACC_ObjDist": float(np.clip(lead_distance, 0.0, 204.7)) if lead_visible else NO_DISTANCE,
    "ACC_ObjRelSpd": float(np.clip(lead_rel_speed, -16.4, 34.7)) if lead_visible else 34.6,
    "ObjValid": 0 if lead_visible else 1,
    "OBJ_STATUS": 2 if enabled and lead_visible else 0,
    "NEW_SIGNAL_15": ccnc_desired_headway(enabled, v_ego),
    "SET_ME_2": 4,
    "SET_ME_3": 3,
    "SET_ME_TMP_64": 0x64,
    "DISTANCE_SETTING": 2 if enabled else 0,
    # Byte 7 (DBC ZEROS_7): the stock EV6 HDA II ECU sends 1 here; 0 makes the ESC report TCS.ACCEnable=3.
    "ZEROS_7": 1,
  }
  address, payload, _ = packer.make_can_msg("SCC_CONTROL", bus, values)
  dat = bytearray(payload)
  dat[13] = (dat[13] & ~0x30) | ((2 if lead_visible else 0) << 4)
  return CanData(address, _with_checksum(address, dat), bus)


def create_lfa_status(packer, bus: int, lat_active: bool, gas_override: bool = False) -> CanData:
  """0x12A LFA status at 100 Hz. LKA_RcgSta 3 (lanes recognised) exactly while steering."""
  return _can_msg(packer, "LFA", bus, {"LKA_SysIndReq": 2 if lat_active or gas_override else 1, "ELK_SymbDisp": 1,
                                       "LKA_RcgSta": 3 if lat_active else 0})


def _can_msg(packer, name: str, bus: int, values: dict) -> CanData:
  address, payload, _ = packer.make_can_msg(name, bus, values)
  return CanData(address, bytes(payload), bus)


def create_angle_adas_cmd(packer, bus: int, apply_angle: float, lat_active: bool, torque_reduction_gain: float) -> CanData:
  """0xCB LFA_ALT at 100 Hz: the steering angle request and its reduction gain (no torque request)."""
  return _can_msg(packer, "LFA_ALT", bus, {
    "ADAS_ActvACISta": 0,
    "ADAS_ActvACILvl2Sta": 2 if lat_active else 1,
    "ADAS_StrAnglReqVal": apply_angle,
    "ADAS_ACIAnglTqRedcGainVal": torque_reduction_gain if lat_active else 0.0,
    "FCA_ESA_ActvSta": 0,
    "FCA_ESA_TqBstGainVal": 0.0,
  })


def create_blindspot_and_reverse(packer, bus: int, counter: int, left_blindspot: bool, right_blindspot: bool,
                                 left_escalated: bool, right_escalated: bool, drive_gear: bool,
                                 left_warning_lamp: bool, right_warning_lamp: bool,
                                 left_sound_active: bool, right_sound_active: bool,
                                 reverse: bool, standstill: bool) -> list[CanData]:
  """0x1BA ADAS_CMD_50_50ms (5 Hz) from the radar blind-spot state, plus the 0x1E5 status frame."""
  left_state = 2 if left_blindspot and left_escalated else (1 if left_blindspot else 0)
  right_state = 2 if right_blindspot and right_escalated else (1 if right_blindspot else 0)
  left_osm_state = 2 if left_warning_lamp else 1 if left_state == 1 else 0
  right_osm_state = 2 if right_warning_lamp else 1 if right_state == 1 else 0
  values = {
    "BCW_IndSta": 1,
    "BCA_OnOffEquip2Sta": 2,
    "BCA_Sta": int(drive_gear),
    "BCW_LtIndSta": left_state,
    "BCW_RtIndSta": right_state,
    "BCW_LtSndWrngSta": int(left_sound_active),
    "BCW_RtSndWrngSta": int(right_sound_active),
    "OSMrrLamp_LtIndSta": left_osm_state,
    "OSMrrLamp_RtIndSta": right_osm_state,
  }
  return [_message_with_signals(packer, 442, bus, counter, "ADAS_CMD_50_50ms", values),
          reverse_status(bus, counter, reverse, standstill)]


def reverse_status(bus: int, counter: int, reverse: bool, standstill: bool) -> CanData:
  """0x1E5 with the stock reverse bits (3 bits) and the standstill bit 88 (DBC EV6_STANDSTILL)."""
  d = bytearray(EV6_ADRV_TEMPLATES[485])
  d[2] = counter & 0xFF
  if reverse:
    # Stock EV6 HDA II in reverse gear: bits 30:2 = 2, 32:3 = 2 and bit 80 set (gear-R crosstab of stock 0x1E5).
    d[3] |= 0x80
    d[4] |= 0x02
    d[10] |= 0x01
  if standstill:
    d[11] |= 0x01  # bit 88
  return CanData(485, _with_checksum(485, d), bus)


def _apply_cluster(values_161: dict, values_162: dict, ev6: EV6ClusterState, enabled: bool, main_standby: bool) -> None:
  """Stock EV6 HDA II 0x161 gap graphic / set-speed group and 0x162 sign + lead relay.

  Stock 0x161 states (SETSPEED, SETSPEED_HUD, TARGET, DISTANCE_SPACING):
    engaged 3/2/1/1, gas override 3/3/1/1 blinking to 0/0/0/0, standby 1/1/0/0, off 0/0/0/0.
  """
  override = enabled and ev6.override_frames >= 0
  shown = enabled and (not override or ev6.override_frames % OVERRIDE_BLINK_PERIOD < OVERRIDE_BLINK_ON)
  values_161.update({
    "SETSPEED": 3 if shown else 1 if main_standby else 0,
    "SETSPEED_HUD": (3 if override else 2) if shown else 1 if main_standby else 0,
    "TARGET": 1 if shown else 0,
    "DISTANCE_SPACING": 1 if shown else 0,
    "TARGET_DISTANCE": ev6.desired_distance if enabled else NO_DISTANCE,
  })
  # Stock FCA_ICON is 0 in normal driving and 1 only with FAULT_FCA; 1 would draw a fault icon.
  values_161["FCA_ICON"] = 0
  lead = 1 if ev6.lead_distance is not None else 0
  values_161["DISTANCE_LEAD"] = lead
  values_162["LEAD"] = lead
  values_162["LEAD_DISTANCE"] = float(np.clip(ev6.lead_distance, 0.0, 204.5)) if ev6.lead_distance is not None else NO_DISTANCE
  if ev6.sign_speed is not None:
    values_162.update({"SPEEDLIMIT": ev6.sign_speed, "SPEEDLIMIT_FLASH": ev6.sign_flash, "SIGNS": ev6.sign_extra})


def create_cluster(packer, bus: int, counter: int, *, enabled: bool, main_cruise_enabled: bool, v_cruise_kph: float,
                   is_metric: bool, steering_available: bool, steering_active: bool, distance_bars: int,
                   ev6: EV6ClusterState) -> list[CanData]:
  """0x161 CCNC_0x161 and 0x162 CCNC_0x162 at 20 Hz (both 32 bytes)."""
  cruise_speed = round(v_cruise_kph * (1 if is_metric else CV.KPH_TO_MPH))
  display_speed = (40 if is_metric else 25) if cruise_speed > (145 if is_metric else 90) else max(cruise_speed, 0)
  main_standby = bool(main_cruise_enabled and not enabled)
  values_161 = {
    "FCA_ICON": 1,
    "FCA_ALT_ICON": 0,
    "FCA_IMAGE": 0,
    "ALERTS_1": 0, "ALERTS_2": 0, "ALERTS_3": 0, "ALERTS_4": 0, "ALERTS_5": 0,
    "SOUNDS_1": 0, "SOUNDS_2": 0, "SOUNDS_3": 0, "SOUNDS_4": 0,
    "LFA_ICON": (2 if steering_active else 1) if steering_available else 0,
    "HBA_ICON": 0,
    "HDA_ICON": 2 if enabled else 1 if main_standby else 0,
    "TARGET": 3 if enabled else 0,
    "SETSPEED": 3 if enabled else 1 if main_standby else 0,
    "SETSPEED_HUD": 2 if enabled else 1 if main_standby else 0,
    "SETSPEED_SPEED": display_speed if enabled or main_standby else 255,
    "DISTANCE": distance_bars if enabled else 0,
    "DISTANCE_SPACING": 3 if enabled or main_standby else 0,
    "DISTANCE_CAR": 2 if enabled else 1 if main_standby else 0,
  }
  values_162 = {fault: 0 for fault in (
    "FAULT_FSS", "FAULT_FCA", "FAULT_LSS", "FAULT_SLA", "FAULT_HDA", "FAULT_DAS", "FAULT_LFA", "FAULT_DAW",
    "FAULT_HBA", "FAULT_ESS",
  )}
  values_162["VIBRATE"] = 0
  _apply_cluster(values_161, values_162, ev6, enabled, main_standby)
  return [_message_with_signals(packer, 353, bus, counter, "CCNC_0x161", values_161),
          _message_with_signals(packer, 354, bus, counter, "CCNC_0x162", values_162)]


def create_acan_motion(frame: int, bus: int, yaw_rate_dps: float, steering_angle_deg: float, speed_ms: float,
                       cruise_engaged: bool) -> list[CanData]:
  """ACAN motion frames the silenced ADAS ECU sent to the front radar: 0x100 (100 Hz) and 0x500 (5 Hz)."""
  def s16(value: float) -> bytes:
    return int(np.clip(round(value), -32768, 32767)).to_bytes(2, "little", signed=True)

  d = bytearray(24)
  d[2] = frame & 0xFF
  d[4:6] = s16(yaw_rate_dps * 100)
  d[6:8] = s16(steering_angle_deg * 10)
  d[8:10] = s16(speed_ms * 100)
  d[12:14] = (0x1FFF).to_bytes(2, "little")
  d[14:16] = s16(yaw_rate_dps * 2.94)
  d[16:19] = b"\x55\xff\xff"
  d[20] = 0xA0 if cruise_engaged else 0x00
  ret = [CanData(0x100, _with_checksum(0x100, d), bus)]
  if frame % 20 == 0:
    e = bytearray(16)
    e[2] = (frame // 20) & 0xFF
    e[3] = int(np.clip(speed_ms, 0, 255))
    ret.append(CanData(0x500, _with_checksum(0x500, e), bus))
  return ret
