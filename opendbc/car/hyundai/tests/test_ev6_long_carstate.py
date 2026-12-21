import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.hyundai.carstate import CarState, WIND_STAR_BUTTON
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.tests.test_ev6_hda2 import ev6_cp
from opendbc.car.hyundai.tests.test_ev6_long_profile import wind_cp
from opendbc.car.hyundai.values import DBC, Buttons

ButtonType = structs.CarState.ButtonEvent.Type

PACKER = CANPacker(DBC[wind_cp().carFingerprint][Bus.pt])
MS = 1_000_000
TICK_NS = 10 * MS

# every frame the EV6 carstate needs to stay valid, except SCC_CONTROL (0x1A0) which the takeover silences
REQUIRED = [
  ("ACCELERATOR", {"GEAR": 5}),
  ("TCS", {}),
  ("WHEEL_SPEEDS", {}),
  ("MDPS", {}),
  ("STEERING_SENSORS", {}),
  ("DOORS_SEATBELTS", {}),
  ("BLINKERS", {}),
  ("CRUISE_BUTTONS", {}),
  ("CRUISE_BUTTONS_ALT", {}),
  ("MANUAL_SPEED_LIMIT_ASSIST", {}),
]


def pt_frames(cp, names, t_ns, extra=()):
  """One tick of the named pt-bus frames, plus any extra (name, values) pairs, as the parser's (ts, frames) entry."""
  bus = CanBus(cp).ECAN
  frames = []
  for name, values in [*[(n, v) for n, v in REQUIRED if n in names], *extra]:
    address, data, _ = PACKER.make_can_msg(name, bus, values)
    frames.append((address, data, bus))
  return (t_ns, frames)


def run(cp, ticks, *, names, extra=(), skip_scc=False):
  """Feeds `ticks` 10 ms ticks through the parsers and returns the last carstate output plus the parsers."""
  cs = CarState(cp)
  parsers = CarState.get_can_parsers(cs, cp)
  out = None
  for i in range(ticks):
    t = (i + 1) * TICK_NS
    scc = [] if skip_scc else [("SCC_CONTROL", {"ACCMode": 1})]
    parsers[Bus.pt].update([pt_frames(cp, names, t, [*extra, *scc] if i % 5 == 0 else [*extra])])
    cam_bus = CanBus(cp).CAM
    address, data, _ = PACKER.make_can_msg("CAM_0x362", cam_bus, {})
    parsers[Bus.cam].update([(t, [(address, data, cam_bus)])])
    out = cs.update(parsers)
  return out, parsers


class TestWindLongCanValid(unittest.TestCase):
  def test_wind_long_valid_with_scc_control_present(self):
    cp = wind_cp()
    _, parsers = run(cp, 50, names={n for n, _ in REQUIRED}, extra=[("ADAS_CMD_50_50ms", {})])
    self.assertTrue(all(p.can_valid for p in parsers.values()))

  def test_wind_long_stays_valid_without_scc_control(self):
    # after takeover 0x1A0 is never received again; canValid must not depend on it (0.5 s is well past the 200 ms window)
    cp = wind_cp()
    _, parsers = run(cp, 50, names={n for n, _ in REQUIRED}, extra=[("ADAS_CMD_50_50ms", {})], skip_scc=True)
    self.assertTrue(all(p.can_valid for p in parsers.values()))
    self.assertFalse(parsers[Bus.pt].bus_timeout)

  def test_stock_still_requires_scc_control(self):
    # the stock 0x7891 path keeps 0x1A0 tracked: losing it must still fail canValid
    cp = ev6_cp()
    _, parsers = run(cp, 50, names={n for n, _ in REQUIRED}, extra=[("ADAS_CMD_50_50ms", {})], skip_scc=True)
    self.assertFalse(parsers[Bus.pt].can_valid)


class TestWindLongCruiseSource(unittest.TestCase):
  def test_cruise_enabled_comes_from_tcs_not_scc(self):
    # Wind long never reports TCS.ACC_REQ as cruise engagement (it echoes our SCC); a stale SCC_CONTROL must not count
    cp = wind_cp()
    names = {n for n, _ in REQUIRED} - {"TCS"}
    cs = CarState(cp)
    parsers = CarState.get_can_parsers(cs, cp)
    out = None
    for i in range(3):
      t = (i + 1) * TICK_NS
      parsers[Bus.pt].update([pt_frames(cp, names, t, [("TCS", {"ACC_REQ": 0}), ("SCC_CONTROL", {"ACCMode": 1})])])
      out = cs.update(parsers)
    self.assertFalse(out.cruiseState.enabled)


class TestWindLongBlindSpot(unittest.TestCase):
  def test_stale_adas_cmd_does_not_drive_blind_spot(self):
    # 0x1BA is openpilot's own frame after takeover. Its stock BCW bit must not reach the Wind long car state.
    cp = wind_cp()
    names = {n for n, _ in REQUIRED}
    out, _ = run(cp, 20, names=names, extra=[("ADAS_CMD_50_50ms", {"BCW_LtIndSta": 1})])
    self.assertFalse(out.leftBlindspot)

  def test_stock_adas_cmd_still_drives_blind_spot(self):
    cp = ev6_cp()
    names = {n for n, _ in REQUIRED}
    out, _ = run(cp, 20, names=names, extra=[("ADAS_CMD_50_50ms", {"BCW_LtIndSta": 1})], skip_scc=False)
    self.assertTrue(out.leftBlindspot)


def run_sequence(cp, ticks, *, names, extra_fn):
  """Like run(), but extra_fn(i) gives the frames for tick i. Returns every carstate output in order."""
  cs = CarState(cp)
  parsers = CarState.get_can_parsers(cs, cp)
  outs = []
  for i in range(ticks):
    t = (i + 1) * TICK_NS
    parsers[Bus.pt].update([pt_frames(cp, names, t, extra_fn(i))])
    cam_bus = CanBus(cp).CAM
    address, data, _ = PACKER.make_can_msg("CAM_0x362", cam_bus, {})
    parsers[Bus.cam].update([(t, [(address, data, cam_bus)])])
    outs.append(cs.update(parsers))
  return outs


class TestWindLongCruiseEcho(unittest.TestCase):
  def test_acc_req_echo_does_not_report_cruise_enabled(self):
    # cruiseMismatch regression (route 0000008b--96028acc4d): TCS.ACC_REQ = 1 while openpilot is engaged must not count
    cp = wind_cp()
    names = {n for n, _ in REQUIRED} - {"TCS"}
    out, _ = run(cp, 20, names=names, extra=[("TCS", {"ACC_REQ": 1, "ACCEnable": 0})])
    self.assertFalse(out.cruiseState.enabled)
    self.assertTrue(out.cruiseState.available)  # availability still follows ACCEnable


class TestWindLongSpeedLimit(unittest.TestCase):
  def sign(self, value):
    return [("FR_CMR_02_100ms", {"ISLW_SpdCluMainDis": value})]

  def test_fresh_camera_limit_is_exposed_in_m_s(self):
    cp = wind_cp()
    out, _ = run(cp, 20, names={n for n, _ in REQUIRED}, extra=[*self.sign(65), ("ADAS_CMD_50_50ms", {})])
    self.assertAlmostEqual(out.cruiseState.speedLimit, 65 * CV.MPH_TO_MS, places=3)

  def test_no_sign_is_zero(self):
    cp = wind_cp()
    out, _ = run(cp, 20, names={n for n, _ in REQUIRED}, extra=self.sign(0))
    self.assertEqual(out.cruiseState.speedLimit, 0.)

  def test_reserved_value_is_ignored(self):
    cp = wind_cp()
    out, _ = run(cp, 20, names={n for n, _ in REQUIRED}, extra=self.sign(0xFD))
    self.assertEqual(out.cruiseState.speedLimit, 0.)

  def test_stale_sign_drops_to_zero(self):
    # one sign frame, then silence for more than WIND_SIGN_MAX_AGE_NS (1 s = 100 ticks)
    cp = wind_cp()
    outs = run_sequence(cp, 160, names={n for n, _ in REQUIRED}, extra_fn=lambda i: self.sign(45) if i == 0 else [])
    self.assertAlmostEqual(outs[10].cruiseState.speedLimit, 45 * CV.MPH_TO_MS, places=3)
    self.assertEqual(outs[-1].cruiseState.speedLimit, 0.)


class TestWindLongStarButton(unittest.TestCase):
  """Star (custom) button. PARKED TEST, to confirm WIND_STAR_SLOT (MEDIA_SLOT_30):

    1. Park the car, engage nothing, and note the wall-clock time.
    2. Press the star button three times, about 1 s apart. Wait 5 s.
    3. Press the phone button once.
    4. On the SSD, the rlog must show STEERING_WHEEL_MEDIA_BUTTONS (0x448) bits 30:2 changing 0 -> 1 -> 0 exactly
       three times (3 short pulses). If the bookmark fires, carState.buttonEvents has altButton2 pressed=True x3.
       If nothing changes on 30:2, the star lives in another slot: move WIND_STAR_SLOT to the slot that does change
       (32 or 36, or a byte 5-7 signal, which needs a DBC entry) and re-run this test.
    The unit test below only checks the carstate mapping; it cannot prove the car's slot.
  """

  def media(self, slot, value):
    return [("STEERING_WHEEL_MEDIA_BUTTONS", {f"MEDIA_SLOT_{slot}": value})]

  def test_star_press_and_release_emit_one_alt_button_pair(self):
    cp = wind_cp()
    schedule = {i: self.media(30, 1) for i in range(10, 16)}
    outs = run_sequence(cp, 30, names={n for n, _ in REQUIRED}, extra_fn=lambda i: schedule.get(i, self.media(30, 0)))
    events = [(e.pressed, e.type) for o in outs for e in o.buttonEvents if e.type == WIND_STAR_BUTTON]
    self.assertEqual(events, [(True, WIND_STAR_BUTTON), (False, WIND_STAR_BUTTON)])

  def test_seek_slots_never_bookmark(self):
    cp = wind_cp()
    outs = run_sequence(cp, 30, names={n for n, _ in REQUIRED},
                        extra_fn=lambda i: self.media(26, 1 if 5 <= i < 10 else 0) + self.media(28, 1 if 15 <= i < 20 else 0))
    events = [e for o in outs for e in o.buttonEvents if e.type == WIND_STAR_BUTTON]
    self.assertEqual(events, [])


class TestWindLongGapButton(unittest.TestCase):
  def test_gap_button_reports_gap_adjust_cruise(self):
    # route 0000008b: 3 gap presses in CRUISE_BUTTONS (0x1CF) gave 3 gapAdjustCruise events and 3 personalityChanged
    cp = wind_cp()
    outs = run_sequence(cp, 20, names={n for n, _ in REQUIRED},
                        extra_fn=lambda i: [("CRUISE_BUTTONS", {"CRUISE_BUTTONS": Buttons.GAP_DIST if 5 <= i < 8 else 0})])
    events = [(e.pressed, e.type) for o in outs for e in o.buttonEvents]
    self.assertEqual(events, [(True, ButtonType.gapAdjustCruise), (False, ButtonType.gapAdjustCruise)])


class TestWindLongCornerRadar(unittest.TestCase):
  def test_corner_radar_sets_each_side(self):
    # SIDE_DETECT_STATE bit 0x10 is left, 0x08 is right (same masks the logs use: 18 = left, 10 = right)
    cp = wind_cp()
    names = {n for n, _ in REQUIRED}
    out, _ = run(cp, 20, names=names, extra=[("BLINDSPOTS_FRONT_CORNER_2", {"SIDE_DETECT_STATE": 0x10})])
    self.assertTrue(out.leftBlindspot)
    self.assertFalse(out.rightBlindspot)
    out, _ = run(cp, 20, names=names, extra=[("BLINDSPOTS_FRONT_CORNER_2", {"SIDE_DETECT_STATE": 0x08})])
    self.assertFalse(out.leftBlindspot)
    self.assertTrue(out.rightBlindspot)


if __name__ == "__main__":
  unittest.main()
