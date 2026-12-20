import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.hyundai.carcontroller import CarController
from opendbc.car.hyundai.carstate import CarState
from opendbc.car.hyundai.hyundaicanfd import CanBus, hkg_can_fd_checksum
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.radar_interface import RadarInterface, MRR35_RADAR_START_ADDR, MRR35_RADAR_MSG_COUNT
from opendbc.car.hyundai.values import CAR, DBC, EV6_2026_HDA2_CAMERA_FW, EV6_2026_HDA2_RADAR_FW, HYUNDAI_MRR35_RADAR_DBC
from opendbc.car.structs import CarParams, CarState as CarStateStruct

Ecu = CarParams.Ecu
EV6_STOCK_PARAM = 0x7891
NS = 1_000_000_000


def ev6_fingerprint():
  fp = gen_empty_fingerprint()
  fp[0].update({0x3A5: 24, 0x3C4: 24})
  fp[1].update({0x35: 32, 0xa0: 24, 0xea: 24, 0x175: 24, 0x1a0: 32, 0x1cf: 8, 0x1ba: 24})
  fp[2].update({0x110: 32, 0x362: 32})
  return fp


def ev6_car_fw(camera=EV6_2026_HDA2_CAMERA_FW, radar=EV6_2026_HDA2_RADAR_FW):
  return [CarParams.CarFw(ecu=Ecu.fwdCamera, address=0x7c4, subAddress=0, fwVersion=camera),
          CarParams.CarFw(ecu=Ecu.fwdRadar, address=0x7d0, subAddress=0, fwVersion=radar)]


def ev6_cp(car_fw=None):
  return CarInterface.get_params(CAR.KIA_EV6_2025, ev6_fingerprint(), ev6_car_fw() if car_fw is None else car_fw, False, False, False)


class TestEv6Identity(unittest.TestCase):
  def test_hda2_profile_detected(self):
    cp = ev6_cp()
    self.assertFalse(cp.dashcamOnly)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, EV6_STOCK_PARAM)
    self.assertEqual(cp.steerControlType, CarParams.SteerControlType.angle)
    self.assertFalse(cp.radarUnavailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertTrue(cp.pcmCruise)

  def test_missing_fw_is_dashcam_only(self):
    cp = ev6_cp(car_fw=[])
    self.assertTrue(cp.dashcamOnly)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, 0)  # noOutput

  def test_other_radar_fw_is_dashcam_only(self):
    cp = ev6_cp(car_fw=ev6_car_fw(radar=b'\xf1\x00CV__ RDR -----      1.00 1.00 99110-XG500         '))
    self.assertTrue(cp.dashcamOnly)

  def test_missing_mrr35_bank_marks_radar_unavailable(self):
    fp = ev6_fingerprint()
    del fp[0][0x3A5]
    cp = CarInterface.get_params(CAR.KIA_EV6_2025, fp, ev6_car_fw(), False, False, False)
    self.assertTrue(cp.radarUnavailable)


class TestEv6Radar(unittest.TestCase):
  def setUp(self):
    self.cp = ev6_cp()
    self.packer = CANPacker(HYUNDAI_MRR35_RADAR_DBC)
    self.bus = CanBus(self.cp).ACAN

  def _frames(self, tracks):
    frames = []
    for addr in range(MRR35_RADAR_START_ADDR, MRR35_RADAR_START_ADDR + MRR35_RADAR_MSG_COUNT):
      values = tracks.get(addr, {"STATE": 0})
      frames.append(self.packer.make_can_msg(f"RADAR_TRACK_{addr:x}", self.bus, values))
    return frames

  def test_track_parsed_once_per_cycle(self):
    rr = RadarInterface(self.cp)
    track = {"STATE": 3, "LONG_DIST": 20.0, "LAT_DIST": 1.0, "REL_SPEED": -2.0}

    # first cycle: the all-empty frame publishes no tracks, then the valid track on the next cycle
    t1 = NS
    rr.update([(t1, self._frames({}))])
    out = rr.update([(t1 + 50_000_000, self._frames({MRR35_RADAR_START_ADDR: track}))])
    assert out is not None
    self.assertEqual(len(out.points), 1)
    pt = out.points[0]
    self.assertAlmostEqual(pt.dRel, 20.0, places=2)
    self.assertAlmostEqual(pt.yRel, 1.0, places=2)
    self.assertAlmostEqual(pt.vRel, -2.0, places=2)

  def test_stale_track_dropped(self):
    rr = RadarInterface(self.cp)
    track = {"STATE": 3, "LONG_DIST": 20.0, "LAT_DIST": 0.0, "REL_SPEED": 0.0}
    rr.update([(NS, self._frames({MRR35_RADAR_START_ADDR: track}))])
    out = rr.update([(NS + 50_000_000, self._frames({}))])
    assert out is not None
    self.assertEqual(len(out.points), 0)


class TestEv6CarState(unittest.TestCase):
  def setUp(self):
    self.cp = ev6_cp()
    self.dbc = DBC[self.cp.carFingerprint][Bus.pt]
    self.packer = CANPacker(self.dbc)

  def _update(self, pt_frames, cam_frames, t):
    cs = CarState(self.cp)
    parsers = CarState.get_can_parsers(cs, self.cp)
    parsers[Bus.pt].update([(t, pt_frames)])
    parsers[Bus.cam].update([(t, cam_frames)])
    return cs, cs.update(parsers)

  def _mdps(self, eps_angle, fault=0):
    return self.packer.make_can_msg("MDPS", CanBus(self.cp).ECAN, {"MDPS_EstStrAnglVal": eps_angle, "MDPS_ADAS_AciFltSig_Lv2": fault})

  def _steering(self, wheel_angle):
    return self.packer.make_can_msg("STEERING_SENSORS", CanBus(self.cp).ECAN, {"STEERING_ANGLE": wheel_angle})

  def test_eps_angle_and_reference(self):
    cs, _ = self._update([self._mdps(12.3), self._steering(12.0)], [], NS)
    self.assertAlmostEqual(cs.angle_steering_angle, 12.3, places=3)
    self.assertFalse(cs.angle_steering_fault)
    self.assertIsNotNone(cs.angle_reference)
    self.assertAlmostEqual(cs.angle_reference[2], 12.0 - 12.3, places=3)

  def test_reference_dropped_when_eps_flags_fault(self):
    cs, out = self._update([self._mdps(12.3, fault=1), self._steering(12.0)], [], NS)
    self.assertTrue(cs.angle_steering_fault)
    self.assertIsNone(cs.angle_reference)
    self.assertTrue(out.steerFaultTemporary)

  def test_camera_lkas_alt_template(self):
    cam_frame = self.packer.make_can_msg("LKAS_ALT", CanBus(self.cp).CAM, {"LKA_SysIndReq": 2})
    cs, _ = self._update([self._mdps(0.0), self._steering(0.0)], [cam_frame], NS)
    self.assertIsNotNone(cs.angle_lkas_status)
    self.assertEqual(cs.angle_lkas_status["LKA_SysIndReq"], 2)


class TestEv6ControllerFrames(unittest.TestCase):
  def setUp(self):
    self.cp = ev6_cp()
    self.cc = CarController(DBC[self.cp.carFingerprint], self.cp)
    self.cs = CarState(self.cp)
    out = self.cs.out
    out.canValid = True
    out.canTimeout = False
    out.gearShifter = CarStateStruct.GearShifter.drive
    out.cruiseState.enabled = True
    out.vEgo = out.vEgoRaw = 20.0
    self.cs.lfa_block_msg = {f"BYTE{i}": 0 for i in range(3, 32)} | {"COUNTER": 0}
    self.cs.angle_steering_angle = 0.0
    self.cs.angle_reference = None
    self.cs.angle_lkas_status = {"LKA_OptUsmSta": 0, "LKA_SysIndReq": 2, "COUNTER": 0, "CHECKSUM": 0}

  def _cc(self, angle, enabled=True):
    from opendbc.car import structs
    msg = structs.CarControl.new_message(enabled=enabled, latActive=enabled)
    msg.actuators.steeringAngleDeg = angle
    return msg.as_reader()

  def _lkas(self, sends):
    return [s for s in sends if s[0] == 0x110]

  def test_active_lkas_alt_carries_angle_and_valid_crc(self):
    _, sends = self.cc.update(self._cc(0.0), self.cs, 1_000_000_000)
    lkas = self._lkas(sends)
    self.assertEqual(len(lkas), 1)
    addr, dat, bus = lkas[0]
    self.assertEqual(bus, 0)
    self.assertEqual(len(dat), 32)
    self.assertEqual(int.from_bytes(bytes(dat[:2]), "little"), hkg_can_fd_checksum(addr, None, bytearray(dat)))
    self.assertEqual((dat[9] >> 4) & 0x3, 2)  # active
    self.assertLessEqual(dat[12], 1)  # gain ramps up from zero, one 0.004 step on the first active frame

  def test_angle_is_rate_limited_from_zero(self):
    _, sends = self.cc.update(self._cc(20.0), self.cs, 1_000_000_000)
    addr, dat, _ = self._lkas(sends)[0]
    raw = ((dat[11] << 6) | (dat[10] >> 2)) & 0x3FFF
    if raw & 0x2000:
      raw -= 0x4000
    angle = raw * 0.1
    self.assertGreater(angle, 0.0)
    self.assertLess(angle, 20.0)  # one frame cannot jump to the command

  def test_no_angle_frame_when_not_replacing(self):
    self.cs.out.cruiseState.enabled = False
    _, sends = self.cc.update(self._cc(5.0), self.cs, 1_000_000_000)
    self.assertEqual(self._lkas(sends), [])
    self.assertFalse(any(s[0] == 0x362 for s in sends))  # LFA suppression goes with the command

  def test_lfa_suppress_sent_with_command(self):
    _, sends = self.cc.update(self._cc(0.0), self.cs, 1_000_000_000)
    self.assertTrue(any(s[0] == 0x362 for s in sends))
    self.assertFalse(any(s[0] == 0x50 for s in sends))  # no torque LKAS frame on this platform
    self.assertFalse(any(s[0] == 0x110 and (s[1][9] >> 4) & 0x3 != 2 for s in sends))


if __name__ == "__main__":
  unittest.main()
