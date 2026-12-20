import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.hyundai import ev6_long_sender as snd
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum
from opendbc.car.hyundai.values import CAR, DBC

PACKER = CANPacker(DBC[CAR.KIA_EV6_2025][Bus.pt])
ECAN, ACAN = 1, 0


def decode(name: str, data: bytes, signal: str) -> float:
  """Inverse of the packer's set_value for one DBC signal (same bit layout for little and big endian)."""
  sig = PACKER.dbc.name_to_msg[name].sigs[signal]
  i, bits, pos, raw = sig.lsb // 8, sig.size, 0, 0
  while 0 <= i < len(data) and bits > 0:
    shift = sig.lsb % 8 if (sig.lsb // 8) == i else 0
    size = min(bits, 8 - shift)
    raw |= ((data[i] >> shift) & ((1 << size) - 1)) << pos
    pos += size
    bits -= size
    i = i + 1 if sig.is_little_endian else i - 1
  if sig.is_signed and raw >= 1 << (sig.size - 1):
    raw -= 1 << sig.size
  return raw * sig.factor + sig.offset


def crc_ok(address: int, data: bytes) -> bool:
  return int.from_bytes(data[0:2], "little") == hkg_can_fd_checksum(address, None, bytearray(data))


def scc(*, enabled=True, accel=0.0, stop_request=False, cruise_standstill=False, gas_override=False, set_speed=60.0,
        lead_visible=False, lead_distance=0.0, lead_rel_speed=0.0, v_ego=10.0, stop_accel=None):
  return snd.create_scc_control(PACKER, ECAN, enabled=enabled, accel=accel, stop_request=stop_request,
                                cruise_standstill=cruise_standstill, gas_override=gas_override, set_speed=set_speed,
                                main_mode_acc=True, lead_visible=lead_visible, lead_distance=lead_distance,
                                lead_rel_speed=lead_rel_speed, v_ego=v_ego, stop_accel=stop_accel)


class TestTemplates(unittest.TestCase):
  def test_template_lengths_match_stock(self):
    lengths = {352: 16, 474: 32, 490: 32, 512: 8, 837: 8, 353: 32, 354: 32, 442: 24, 485: 16, 480: 16, 908: 32}
    for address, length in lengths.items():
      self.assertEqual(len(snd.EV6_ADRV_TEMPLATES[address]), length, hex(address))

  def test_template_frames_have_valid_crc_and_counter(self):
    for address in snd.EV6_ADRV_TEMPLATES:
      msg = snd.template_frame(address, ECAN, 0x1234)
      self.assertEqual(msg.dat[2], 0x34, hex(address))
      self.assertTrue(crc_ok(address, msg.dat), hex(address))
      self.assertEqual(msg.src, ECAN)

  def test_periodic_schedule(self):
    frame0 = {m.address for m in snd.adrv_periodic_frames(0, ECAN)}
    self.assertEqual(frame0, {352, 474, 490, 512, 837, 480, 908})
    self.assertEqual({m.address for m in snd.adrv_periodic_frames(1, ECAN)}, set())
    self.assertEqual({m.address for m in snd.adrv_periodic_frames(2, ECAN)}, {352})
    self.assertEqual({m.address for m in snd.adrv_periodic_frames(5, ECAN)}, {490, 512, 480})


class TestScc(unittest.TestCase):
  def test_engaged_fields_and_checksum(self):
    msg = scc(accel=-0.7, set_speed=72.0)
    self.assertEqual(msg.address, 0x1A0)
    self.assertEqual(len(msg.dat), 32)
    self.assertTrue(crc_ok(0x1A0, msg.dat))
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ACCMode"), 1)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "MainMode_ACC"), 1)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "DISTANCE_SETTING"), 2)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ZEROS_7"), 1)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "aReqValue"), -0.7, places=2)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "aReqRaw"), -0.7, places=2)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "OBJ_STATUS"), 0)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ObjValid"), 1)

  def test_counter_auto_increments(self):
    counters = [scc().dat[2] for _ in range(3)]
    self.assertEqual((counters[1] - counters[0]) & 0xFF, 1)
    self.assertEqual((counters[2] - counters[1]) & 0xFF, 1)

  def test_not_engaged_sends_neutral_state(self):
    msg = scc(enabled=False, accel=1.5)
    self.assertTrue(crc_ok(0x1A0, msg.dat))
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ACCMode"), 0)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "VSetDis"), 255)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "DISTANCE_SETTING"), 0)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "StopReq"), 0)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "aReqValue"), 0.0, places=2)

  def test_gas_override_is_acc_mode_two_with_zero_accel(self):
    msg = scc(accel=-1.0, gas_override=True)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ACCMode"), 2)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "aReqValue"), 0.0, places=2)

  def test_stop_request_holds_gentle_stop_accel(self):
    msg = scc(accel=0.0, stop_request=True, stop_accel=-0.5)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "StopReq"), 1)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "aReqValue"), -0.5, places=2)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "CRUISE_STANDSTILL"), 0)

  def test_cruise_standstill_only_with_stop_request(self):
    self.assertEqual(decode("SCC_CONTROL", scc(cruise_standstill=True).dat, "CRUISE_STANDSTILL"), 0)
    msg = scc(stop_request=True, cruise_standstill=True, stop_accel=-0.5)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "CRUISE_STANDSTILL"), 1)

  def test_headway_and_lead_fields(self):
    msg = scc(lead_visible=True, lead_distance=23.4, lead_rel_speed=-1.2, v_ego=10.0)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "ObjValid"), 0)
    self.assertEqual(decode("SCC_CONTROL", msg.dat, "OBJ_STATUS"), 2)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "ACC_ObjDist"), 23.4, places=1)
    self.assertAlmostEqual(decode("SCC_CONTROL", msg.dat, "NEW_SIGNAL_15"), 16.2, places=1)
    self.assertEqual(msg.dat[13] >> 4 & 3, 2)


class TestLateral(unittest.TestCase):
  def test_lfa_status_levels(self):
    idle = snd.create_lfa_status(PACKER, ECAN, lat_active=False)
    self.assertEqual(idle.address, 0x12A)
    self.assertEqual(decode("LFA", idle.dat, "LKA_SysIndReq"), 1)
    self.assertEqual(decode("LFA", idle.dat, "LKA_RcgSta"), 0)
    steering = snd.create_lfa_status(PACKER, ECAN, lat_active=True)
    self.assertEqual(decode("LFA", steering.dat, "LKA_SysIndReq"), 2)
    self.assertEqual(decode("LFA", steering.dat, "LKA_RcgSta"), 3)
    gas = snd.create_lfa_status(PACKER, ECAN, lat_active=False, gas_override=True)
    self.assertEqual(decode("LFA", gas.dat, "LKA_SysIndReq"), 2)
    self.assertEqual(decode("LFA", gas.dat, "LKA_RcgSta"), 0)

  def test_angle_cmd_active_and_inactive(self):
    active = snd.create_angle_adas_cmd(PACKER, ECAN, apply_angle=12.5, lat_active=True, torque_reduction_gain=0.6)
    self.assertEqual(active.address, 0xCB)
    self.assertEqual(len(active.dat), 24)
    self.assertEqual(decode("LFA_ALT", active.dat, "ADAS_ActvACILvl2Sta"), 2)
    self.assertAlmostEqual(decode("LFA_ALT", active.dat, "ADAS_StrAnglReqVal"), 12.5, places=1)
    self.assertAlmostEqual(decode("LFA_ALT", active.dat, "ADAS_ACIAnglTqRedcGainVal"), 0.6, places=2)
    inactive = snd.create_angle_adas_cmd(PACKER, ECAN, apply_angle=-3.0, lat_active=False, torque_reduction_gain=0.6)
    self.assertEqual(decode("LFA_ALT", inactive.dat, "ADAS_ActvACILvl2Sta"), 1)
    self.assertAlmostEqual(decode("LFA_ALT", inactive.dat, "ADAS_ACIAnglTqRedcGainVal"), 0.0, places=2)
    self.assertAlmostEqual(decode("LFA_ALT", inactive.dat, "ADAS_StrAnglReqVal"), -3.0, places=1)
    self.assertEqual(decode("LFA_ALT", inactive.dat, "ADAS_ActvACISta"), 0)


class TestCluster(unittest.TestCase):
  def test_engaged_cluster_frames(self):
    ev6 = snd.ev6_cluster_state(None, -1, True, 10.0, None, False)
    msgs = snd.create_cluster(PACKER, ECAN, 4, enabled=True, main_cruise_enabled=True, v_cruise_kph=60.0, is_metric=True,
                              steering_available=True, steering_active=True, distance_bars=2, ev6=ev6)
    self.assertEqual([m.address for m in msgs], [0x161, 0x162])
    for m in msgs:
      self.assertEqual(len(m.dat), 32)
      self.assertTrue(crc_ok(m.address, m.dat))
    f161 = msgs[0].dat
    self.assertEqual(decode("CCNC_0x161", f161, "SETSPEED"), 3)
    self.assertEqual(decode("CCNC_0x161", f161, "TARGET"), 1)
    self.assertEqual(decode("CCNC_0x161", f161, "FCA_ICON"), 0)
    self.assertEqual(decode("CCNC_0x161", f161, "LFA_ICON"), 2)
    self.assertEqual(decode("CCNC_0x161", f161, "SETSPEED_SPEED"), 60)
    self.assertAlmostEqual(decode("CCNC_0x161", f161, "TARGET_DISTANCE"), 16.2, places=1)
    self.assertEqual(decode("CCNC_0x162", msgs[1].dat, "LEAD"), 0)

  def test_gas_override_blinks_set_speed_group(self):
    shown = snd.create_cluster(PACKER, ECAN, 0, enabled=True, main_cruise_enabled=True, v_cruise_kph=60.0,
                               is_metric=True, steering_available=True, steering_active=True, distance_bars=0,
                               ev6=snd.ev6_cluster_state(None, 10, True, 10.0, None, False))[0].dat
    hidden = snd.create_cluster(PACKER, ECAN, 0, enabled=True, main_cruise_enabled=True, v_cruise_kph=60.0,
                                is_metric=True, steering_available=True, steering_active=True, distance_bars=0,
                                ev6=snd.ev6_cluster_state(None, 70, True, 10.0, None, False))[0].dat
    self.assertEqual(decode("CCNC_0x161", shown, "SETSPEED"), 3)
    self.assertEqual(decode("CCNC_0x161", shown, "SETSPEED_HUD"), 3)
    self.assertEqual(decode("CCNC_0x161", hidden, "SETSPEED"), 0)
    self.assertEqual(decode("CCNC_0x161", hidden, "TARGET"), 0)

  def test_disabled_cluster_is_off(self):
    msgs = snd.create_cluster(PACKER, ECAN, 0, enabled=False, main_cruise_enabled=False, v_cruise_kph=0.0, is_metric=True,
                              steering_available=False, steering_active=False, distance_bars=0,
                              ev6=snd.EV6ClusterState())
    self.assertEqual(decode("CCNC_0x161", msgs[0].dat, "SETSPEED"), 0)
    self.assertEqual(decode("CCNC_0x161", msgs[0].dat, "SETSPEED_SPEED"), 255)
    self.assertAlmostEqual(decode("CCNC_0x161", msgs[0].dat, "TARGET_DISTANCE"), snd.NO_DISTANCE, places=1)

  def test_lead_relay_and_sign(self):
    ev6 = snd.ev6_cluster_state((50, 0, 1, 0, 0), -1, True, 10.0, 30.0, False)
    msgs = snd.create_cluster(PACKER, ECAN, 0, enabled=True, main_cruise_enabled=True, v_cruise_kph=60.0, is_metric=True,
                              steering_available=True, steering_active=False, distance_bars=0, ev6=ev6)
    self.assertEqual(decode("CCNC_0x161", msgs[0].dat, "DISTANCE_LEAD"), 1)
    self.assertEqual(decode("CCNC_0x162", msgs[1].dat, "LEAD"), 1)
    self.assertAlmostEqual(decode("CCNC_0x162", msgs[1].dat, "LEAD_DISTANCE"), 30.0, places=1)
    self.assertEqual(decode("CCNC_0x162", msgs[1].dat, "SPEEDLIMIT"), 50)
    self.assertEqual(decode("CCNC_0x162", msgs[1].dat, "SPEEDLIMIT_FLASH"), 4)  # speed warning 1 = overspeed


class TestStatusFrames(unittest.TestCase):
  def test_blindspot_and_standstill_frames(self):
    msgs = snd.create_blindspot_and_reverse(PACKER, ECAN, 3, left_blindspot=True, right_blindspot=False,
                                            left_escalated=True, right_escalated=False, drive_gear=True,
                                            left_warning_lamp=True, right_warning_lamp=False,
                                            left_sound_active=True, right_sound_active=False,
                                            reverse=False, standstill=True)
    bsm, status = msgs
    self.assertEqual(bsm.address, 0x1BA)
    self.assertTrue(crc_ok(0x1BA, bsm.dat))
    self.assertEqual(decode("ADAS_CMD_50_50ms", bsm.dat, "BCW_LtIndSta"), 2)
    self.assertEqual(decode("ADAS_CMD_50_50ms", bsm.dat, "BCA_Sta"), 1)
    self.assertEqual(decode("ADAS_CMD_50_50ms", bsm.dat, "OSMrrLamp_LtIndSta"), 2)
    self.assertEqual(decode("ADAS_CMD_50_50ms", bsm.dat, "BCW_LtSndWrngSta"), 1)
    self.assertEqual(status.address, 0x1E5)
    self.assertTrue(crc_ok(0x1E5, status.dat))
    self.assertEqual(status.dat[11] & 0x01, 1)  # bit 88 standstill

  def test_reverse_bits_set_only_in_reverse(self):
    stock = snd.reverse_status(ECAN, 0, reverse=False, standstill=False)
    rev = snd.reverse_status(ECAN, 0, reverse=True, standstill=False)
    self.assertTrue(crc_ok(0x1E5, rev.dat))
    self.assertEqual(rev.dat[3] & 0x80, 0x80)
    self.assertEqual(rev.dat[4] & 0x02, 0x02)
    self.assertEqual(rev.dat[10] & 0x01, 0x01)
    self.assertEqual(stock.dat[3] & 0x80, 0x00)
    self.assertEqual(stock.dat[11] & 0x01, 0x00)

  def test_acan_motion_and_slow_frame(self):
    msgs = snd.create_acan_motion(20, ACAN, yaw_rate_dps=1.5, steering_angle_deg=-12.3, speed_ms=10.25, cruise_engaged=True)
    self.assertEqual([m.address for m in msgs], [0x100, 0x500])
    self.assertEqual(msgs[0].src, ACAN)
    self.assertEqual(len(msgs[0].dat), 24)
    self.assertTrue(crc_ok(0x100, msgs[0].dat))
    self.assertEqual(msgs[0].dat[20], 0xA0)
    self.assertEqual(msgs[1].dat[2], 1)
    self.assertEqual(msgs[1].dat[3], 10)
    self.assertEqual(len(snd.create_acan_motion(21, ACAN, 0.0, 0.0, 0.0, False)), 1)


class TestClusterStateHelpers(unittest.TestCase):
  def test_standstill_hysteresis(self):
    flag = False
    flag = snd.ev6_standstill_flag(flag, 0.5, park=False)
    self.assertTrue(flag)
    self.assertTrue(snd.ev6_standstill_flag(True, 1.3, park=False))
    self.assertFalse(snd.ev6_standstill_flag(True, 1.7, park=False))
    self.assertFalse(snd.ev6_standstill_flag(False, 1.3, park=False))
    self.assertTrue(snd.ev6_standstill_flag(False, 10.0, park=True))

  def test_sign_flash_and_headway(self):
    self.assertEqual(snd.ev6_sign_flash(1, 0, 0), 4)
    self.assertEqual(snd.ev6_sign_flash(0, 1, 0), 1)
    self.assertEqual(snd.ev6_sign_flash(0, 0, 7), 1)
    self.assertEqual(snd.ev6_sign_flash(0, 0, 0), 2)
    self.assertEqual(snd.ccnc_desired_headway(False, 10.0), snd.NO_DISTANCE)
    self.assertEqual(snd.ccnc_desired_headway(True, 0.0), 3.5)
    self.assertAlmostEqual(snd.ccnc_desired_headway(True, 100.0), 162.5)
    self.assertEqual(snd.ccnc_desired_headway(True, 200.0), snd.NO_DISTANCE)


if __name__ == "__main__":
  unittest.main()
