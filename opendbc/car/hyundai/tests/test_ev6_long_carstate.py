import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.hyundai.carstate import CarState
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.tests.test_ev6_hda2 import ev6_cp
from opendbc.car.hyundai.tests.test_ev6_long_profile import wind_cp
from opendbc.car.hyundai.values import DBC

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


class TestWindLongCruiseEcho(unittest.TestCase):
  def test_acc_req_echo_does_not_report_cruise_enabled(self):
    # cruiseMismatch regression (route 0000008b--96028acc4d): TCS.ACC_REQ = 1 while openpilot is engaged must not count
    cp = wind_cp()
    names = {n for n, _ in REQUIRED} - {"TCS"}
    out, _ = run(cp, 20, names=names, extra=[("TCS", {"ACC_REQ": 1, "ACCEnable": 0})])
    self.assertFalse(out.cruiseState.enabled)
    self.assertTrue(out.cruiseState.available)  # availability still follows ACCEnable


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


if __name__ == "__main__":
  unittest.main()
