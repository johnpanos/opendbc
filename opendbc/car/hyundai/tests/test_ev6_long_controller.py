import unittest

from opendbc.car import DT_CTRL, structs
from opendbc.car.hyundai.carcontroller import CarController
from opendbc.car.hyundai.carstate import CarState
from opendbc.car.hyundai.ev6_long_gate import OwnerGateAdapter
from opendbc.car.hyundai.ev6_long_lead import WindRadarLead
from opendbc.car.hyundai.ev6_startup import QUIET_NS
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum
from opendbc.car.hyundai.tests.test_ev6_long_profile import wind_cp
from opendbc.car.hyundai.tests.test_ev6_startup import NOW, owned
from opendbc.car.hyundai.tests.test_ev6_long_sender import decode
from opendbc.car.hyundai.values import DBC

CarStateStruct = structs.CarState
LongCtrlState = structs.CarControl.Actuators.LongControlState

CRC_ADDRESSES = {0x100, 0x500, 0x160, 0x161, 0x162, 0x1A0, 0x1BA, 0x1DA, 0x1E0, 0x1E5, 0x1EA, 0x200, 0x345, 0x38C}
LENGTHS = {0x12A: 16, 0xCB: 24, 0x1A0: 32, 0x161: 32, 0x162: 32, 0x1BA: 24, 0x1E5: 16, 0x100: 24, 0x500: 16,
           0x730: 8, 0x7B1: 8, 0x160: 16, 0x1DA: 32, 0x1EA: 32, 0x200: 8, 0x345: 8, 0x1E0: 16, 0x38C: 32}


class FakeGate:
  def __init__(self, answer=True):
    self.answer = answer
    self.can_emit_calls = []
    self.noted = []
    self.handed_off = False

  def can_emit(self, now_ns, sources_current):
    self.can_emit_calls.append((now_ns, sources_current))
    return self.answer

  def note_emitted(self, frames, now_ns):
    self.noted.append((list(frames), now_ns))


def crc_ok(address: int, data: bytes) -> bool:
  return int.from_bytes(data[0:2], "little") == hkg_can_fd_checksum(address, None, bytearray(data))


class WindControllerTest(unittest.TestCase):
  def setUp(self):
    self.cp = wind_cp()
    self.cc = CarController(DBC[self.cp.carFingerprint], self.cp)
    self.cs = CarState(self.cp)
    out = self.cs.out
    out.canValid = True
    out.canTimeout = False
    out.gearShifter = CarStateStruct.GearShifter.drive
    out.cruiseState.enabled = True
    out.cruiseState.available = True
    out.cruiseState.speed = 20.0
    out.vCruiseCluster = 72.0  # the cluster set speed comes from here (kph), not cruiseState.speed under openpilot long
    out.vEgo = out.vEgoRaw = 20.0
    out.aEgo = 0.0
    self.cs.angle_steering_angle = 0.0
    self.cs.angle_reference = None
    self.cs.is_metric = True
    self.now = 1_000_000_000

  def _cc(self, *, enabled=True, lat=True, long=True, accel=0.0, state=LongCtrlState.pid, override=False, angle=0.0):
    msg = structs.CarControl.new_message(enabled=enabled, latActive=lat, longActive=long)
    msg.actuators.accel = accel
    msg.actuators.longControlState = state
    msg.actuators.steeringAngleDeg = angle
    msg.cruiseControl.override = override
    msg.hudControl.setSpeed = 20.0
    return msg.as_reader()

  def _tick(self, gate=None, frames=1, **kwargs):
    self.cc.long_gate = gate
    results = []
    for _ in range(frames):
      self.now += int(DT_CTRL * 1e9)
      results.append(self.cc.update(self._cc(**kwargs), self.cs, self.now))
    return results


class TestGate(WindControllerTest):
  def test_no_gate_emits_nothing(self):
    (actuators, sends), = self._tick(gate=None)
    self.assertEqual(sends, [])
    self.assertEqual(actuators.accel, 0.0)
    self.assertEqual(self.cc.frame, 1)

  def test_closed_gate_emits_nothing_and_is_not_noted(self):
    gate = FakeGate(answer=False)
    results = self._tick(gate=gate, frames=5)
    self.assertTrue(all(sends == [] for _, sends in results))
    self.assertEqual(gate.noted, [])
    self.assertEqual(len(gate.can_emit_calls), 5)

  def test_bad_can_validity_is_fail_closed(self):
    self.cs.out.canValid = False
    gate = FakeGate(answer=True)
    results = self._tick(gate=gate, frames=2)
    self.assertTrue(all(sends == [] for _, sends in results))
    self.assertEqual(gate.noted, [])
    self.assertEqual(gate.can_emit_calls, [])  # stale sources never reach the gate

  def test_open_gate_emits_and_is_noted(self):
    gate = FakeGate(answer=True)
    (_, sends), = self._tick(gate=gate)
    self.assertTrue(sends)
    self.assertEqual(len(gate.noted), 1)
    frames, now_ns = gate.noted[0]
    self.assertEqual([m.address for m in frames], [m.address for m in sends])
    self.assertEqual(now_ns, self.now)
    self.assertEqual(gate.can_emit_calls[0], (self.now, True))

  def test_non_wind_profile_has_no_wind_state(self):
    from opendbc.car.hyundai.tests.test_ev6_hda2 import ev6_cp
    stock = CarController(DBC[self.cp.carFingerprint], ev6_cp())
    self.assertFalse(stock.wind_long)
    self.assertIsNone(stock.long_gate)


class TestWindFrames(WindControllerTest):
  def test_frame_set_on_first_tick(self):
    gate = FakeGate()
    (_, sends), = self._tick(gate=gate)
    addresses = {m.address for m in sends}
    expected = {0x12A, 0xCB, 0x1A0, 0x161, 0x162, 0x1BA, 0x1E5, 0x100, 0x500, 0x730, 0x160, 0x1DA, 0x1EA, 0x200,
                0x345, 0x1E0, 0x38C}
    self.assertEqual(addresses, expected)
    self.assertNotIn(0x110, addresses)  # no stock LKAS_ALT
    self.assertTrue(all(m.src in (self.cc.CAN.ECAN, self.cc.CAN.ACAN) for m in sends))

  def test_lengths_and_checksums_over_many_ticks(self):
    gate = FakeGate()
    results = self._tick(gate=gate, frames=120)
    seen = set()
    for _, sends in results:
      for m in sends:
        seen.add(m.address)
        self.assertEqual(len(m.dat), LENGTHS[m.address], hex(m.address))
        if m.address in CRC_ADDRESSES:
          self.assertTrue(crc_ok(m.address, m.dat), hex(m.address))
    self.assertTrue({0x1A0, 0x161, 0x162, 0x1BA, 0x1E5, 0x100, 0x500, 0x730, 0x12A, 0xCB} <= seen)

  def test_scc_only_every_second_tick_and_counter_advances(self):
    gate = FakeGate()
    results = self._tick(gate=gate, frames=4)
    counts = [sum(1 for m in sends if m.address == 0x1A0) for _, sends in results]
    self.assertEqual(counts, [1, 0, 1, 0])

  def test_engaged_lateral_and_scc_state(self):
    gate = FakeGate()
    (_, sends), = self._tick(gate=gate, angle=0.0)
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("LFA_ALT", by_addr[0xCB].dat, "ADAS_ActvACILvl2Sta"), 2)
    self.assertEqual(decode("LFA", by_addr[0x12A].dat, "LKA_RcgSta"), 3)
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "ACCMode"), 1)
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "MainMode_ACC"), 1)

  def test_cluster_set_speed_comes_from_v_cruise_cluster(self):
    # route 00000083: cruiseState.speed is 0 under openpilot long, so the cluster showed no set speed
    self.cs.out.cruiseState.speed = 0.0
    (_, sends), = self._tick(gate=FakeGate())
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("CCNC_0x161", by_addr[0x161].dat, "SETSPEED_SPEED"), 72)

  def test_radar_lead_reaches_scc_and_cluster(self):
    lead = WindRadarLead()
    lead.set_radar(True, 42.0, -1.0)
    self.cc.wind_lead = lead
    (_, sends), = self._tick(gate=FakeGate())
    by_addr = {m.address: m for m in sends}
    self.assertAlmostEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "ACC_ObjDist"), 42.0, delta=0.2)
    self.assertEqual(decode("CCNC_0x162", by_addr[0x162].dat, "LEAD"), 1)
    self.assertAlmostEqual(decode("CCNC_0x162", by_addr[0x162].dat, "LEAD_DISTANCE"), 42.0, delta=0.2)

  def test_no_lead_without_a_radar_lead(self):
    (_, sends), = self._tick(gate=FakeGate())
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("CCNC_0x162", by_addr[0x162].dat, "LEAD"), 0)
    lead = WindRadarLead()
    lead.set_radar(False, 42.0, 0.0)  # stale or not radar-matched
    self.cc.wind_lead = lead
    (_, sends), = self._tick(gate=FakeGate(), frames=5)[-1:]
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("CCNC_0x162", by_addr[0x162].dat, "LEAD"), 0)

  def test_gas_override_keeps_lateral_and_sets_acc_mode_two(self):
    gate = FakeGate()
    self.cs.out.gasPressed = True
    (_, sends), = self._tick(gate=gate, override=True)
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "ACCMode"), 2)
    self.assertEqual(decode("LFA", by_addr[0x12A].dat, "LKA_SysIndReq"), 2)
    self.assertEqual(decode("LFA_ALT", by_addr[0xCB].dat, "ADAS_ActvACILvl2Sta"), 2)

  def test_brake_withdraws_lateral(self):
    gate = FakeGate()
    self.cs.out.brakePressed = True
    (_, sends), = self._tick(gate=gate)
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("LFA_ALT", by_addr[0xCB].dat, "ADAS_ActvACILvl2Sta"), 1)
    self.assertEqual(decode("LFA", by_addr[0x12A].dat, "LKA_RcgSta"), 0)

  def test_not_in_drive_withdraws_lateral(self):
    gate = FakeGate()
    self.cs.out.gearShifter = CarStateStruct.GearShifter.park
    (_, sends), = self._tick(gate=gate)
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("LFA_ALT", by_addr[0xCB].dat, "ADAS_ActvACILvl2Sta"), 1)

  def test_disabled_restores_neutral_state(self):
    gate = FakeGate()
    self.cs.out.cruiseState.available = False  # main cruise off: the cluster shows nothing, not standby
    (_, sends), = self._tick(gate=gate, enabled=False, lat=False, long=False)
    by_addr = {m.address: m for m in sends}
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "ACCMode"), 0)
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "VSetDis"), 255)
    self.assertEqual(decode("SCC_CONTROL", by_addr[0x1A0].dat, "DISTANCE_SETTING"), 0)
    self.assertEqual(decode("LFA_ALT", by_addr[0xCB].dat, "ADAS_ActvACILvl2Sta"), 1)
    self.assertEqual(decode("CCNC_0x161", by_addr[0x161].dat, "SETSPEED"), 0)

  def test_stop_request_frame_holds_gentle_brake(self):
    gate = FakeGate()
    self.cs.out.vEgo = self.cs.out.vEgoRaw = 0.1
    self.cs.out.standstill = False
    # stopping at 0.1 m/s latches StopReq on the 50 Hz SCC tick, then the held stop is -0.5 m/s^2
    results = self._tick(gate=gate, frames=2, state=LongCtrlState.stopping, accel=-2.0)
    scc = [m for _, sends in results for m in sends if m.address == 0x1A0]
    self.assertEqual(decode("SCC_CONTROL", scc[-1].dat, "StopReq"), 1)
    self.assertAlmostEqual(decode("SCC_CONTROL", scc[-1].dat, "aReqValue"), -0.5, places=2)

  def test_recovery_records_active_command(self):
    gate = FakeGate()
    self._tick(gate=gate)
    assert self.cc.wind_lateral is not None
    self.assertEqual(len(self.cc.wind_lateral.recovery.sent), 1)


if __name__ == "__main__":
  unittest.main()


class TestHandoffFromAnyPhase(WindControllerTest):
  def test_handoff_completes_from_any_frame_phase(self):
    # OWNED lands ~0.2 s after 10 03. The handoff must complete inside the 1.0 s window whatever the controller's frame
    # phase is. Before the fix the tester went out only at frame % 100 == 0, which is too late from frame 1.
    startup = owned()
    self.cc.long_gate = OwnerGateAdapter(startup, native_ok=lambda: True)
    self.cc.frame = 1
    self.now = NOW + QUIET_NS
    for _ in range(100):
      self.now += int(DT_CTRL * 1e9)
      self.cc.update(self._cc(enabled=False, lat=False, long=False), self.cs, self.now)
    self.assertTrue(startup.handed_off, startup.fault)
