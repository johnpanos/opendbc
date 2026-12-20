import unittest

from opendbc.can import CANPacker
from opendbc.car.hyundai.ev6_startup import (CRUISE_MAX_AGE_NS, QUIET_NS, RESTORE_WAIT_NS, SECOND_NS, TESTER, Ev6Startup, Phase, Ready,
                                             cruise_observer, ready_from_0x035, ready_observer)
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum

PACK = CANPacker('hyundai_canfd_generated')
SECOND = SECOND_NS
NOW = 10 * SECOND
OK = {b'\x10\x03': b'\x50\x03', b'\x28\x03\x01': b'\x68\x03', b'\x28\x00\x01': b'\x68\x00', b'\x10\x01': b'\x50\x01'}
def attempt(s, now=NOW, *, park=True, standstill=True, brake_pressed=False, acc_faulted=False, ready=Ready.PENDING, sources_current=True):
  return s.attempt_takeover(now, park=park, standstill=standstill, brake_pressed=brake_pressed, acc_faulted=acc_faulted,
                            ready=ready, sources_current=sources_current)
RESTORE_SEQ = [b'\x10\x03', b'\x28\x00\x01', b'\x10\x01']


class FakeUds:
  def __init__(self, overrides=None, hook=None):
    self.responses = {**OK, **(overrides or {})}
    self.calls: list[bytes] = []
    self.hook = hook

  def __call__(self, addr, payload):
    assert addr == 0x730
    self.calls.append(payload)
    if self.hook is not None:
      self.hook(payload)
    value = self.responses.get(payload)
    if isinstance(value, Exception):
      raise value
    return value


def frame(address, data: bytes) -> bytes:
  buf = bytearray(data)
  buf[0:2] = hkg_can_fd_checksum(address, None, bytearray(data)).to_bytes(2, 'little')
  return bytes(buf)


def scc(value=0.0, raw=0.0, mode=0):
  return frame(0x1A0, PACK.make_can_msg('SCC_CONTROL', 1, {'aReqValue': value, 'aReqRaw': raw, 'ACCMode': mode})[1])


def lfa(lvl2=1):
  return frame(0xCB, PACK.make_can_msg('LFA_ALT', 0, {'ADAS_ActvACILvl2Sta': lvl2})[1])


def handoff_set(*, scc_data=None, lfa_data=None, tester=True, extra=()):
  frames = [(0x1A0, scc_data or scc(), 1), (0x100, frame(0x100, bytes(24)), 0), (0xCB, lfa_data or lfa(), 1)]
  if tester:
    frames.insert(0, TESTER)
  return frames + list(extra)


def ready35(counter, ready):
  data = bytearray(32)
  data[2] = counter
  data[3] = 0x40 if ready else 0
  return frame(0x35, bytes(data))


def cruise175(counter, blocked):
  data = bytearray(24)
  data[2] = counter
  data[8] = 0x0C if blocked else 0
  return frame(0x175, bytes(data))


def machine(uds=None, admitted=True, prepared=Ready.PENDING):
  return Ev6Startup(uds or FakeUds(), lambda: admitted, prepared)


def owned(uds=None):
  s = machine(uds)
  assert attempt(s) == 'quiet'
  assert s.confirm_quiet(NOW + QUIET_NS, [], sources_current=True) == 'owned'
  return s


def handed_off(uds=None, at=NOW + SECOND // 10):
  s = owned(uds)
  s.note_emitted(handoff_set(), at)
  assert s.handed_off
  return s


class ReadyDecisionTest(unittest.TestCase):
  def observe(self, ready_packets, cruise_packets, now=NOW):
    ready, cruise = ready_observer(), cruise_observer()
    ready.update(ready_packets, now)
    cruise.update(cruise_packets, now)
    return ready_from_0x035(ready, cruise, now, 0)

  def pair(self, ready_bit, blocked, t=NOW - 20_000_000):
    return ([(t, [(0x35, ready35(1, ready_bit), 1)]), (t + 1_000_000, [(0x35, ready35(2, ready_bit), 1)])],
            [(t, [(0x175, cruise175(1, blocked), 1)]), (t + 1_000_000, [(0x175, cruise175(2, blocked), 1)])])

  def test_ready_bit_set_is_stock(self):
    ready_p, cruise_p = self.pair(True, False)
    self.assertEqual(self.observe(ready_p, cruise_p), (Ready.STOCK, 'vehicle_already_ready'))

  def test_clear_and_cruise_available_is_pending(self):
    ready_p, cruise_p = self.pair(False, False)
    self.assertEqual(self.observe(ready_p, cruise_p), (Ready.PENDING, 'pre_ready_cruise_available'))

  def test_single_frame_is_unverified(self):
    ready_p, cruise_p = self.pair(False, False)
    self.assertEqual(self.observe(ready_p[:1], cruise_p[:1])[0], Ready.UNKNOWN)

  def test_counter_must_advance(self):
    t = NOW - 20_000_000
    ready_p = [(t, [(0x35, ready35(1, False), 1)]), (t + 1_000_000, [(0x35, ready35(5, False), 1)])]
    self.assertEqual(self.observe(ready_p, self.pair(False, False)[1])[0], Ready.UNKNOWN)

  def test_stale_ready_is_unverified(self):
    ready_p, cruise_p = self.pair(False, False, t=NOW - 500_000_000)
    self.assertEqual(self.observe(ready_p, cruise_p)[0], Ready.UNKNOWN)

  def test_bad_crc_is_unverified(self):
    t = NOW - 20_000_000
    bad = bytearray(ready35(2, False))
    bad[0] ^= 0xFF
    ready_p = [(t, [(0x35, ready35(1, False), 1)]), (t + 1_000_000, [(0x35, bytes(bad), 1)])]
    self.assertEqual(self.observe(ready_p, self.pair(False, False)[1])[0], Ready.UNKNOWN)

  def test_wrong_bus_is_ignored(self):
    t = NOW - 20_000_000
    ready_p = [(t, [(0x35, ready35(1, False), 0)]), (t + 1_000_000, [(0x35, ready35(2, False), 0)])]
    self.assertEqual(self.observe(ready_p, self.pair(False, False)[1])[0], Ready.UNKNOWN)

  def test_cruise_blocked_is_unknown(self):
    ready_p, cruise_p = self.pair(False, True)
    self.assertEqual(self.observe(ready_p, cruise_p), (Ready.UNKNOWN, 'factory_cruise_unavailable'))

  def test_cruise_unverified_is_unknown(self):
    ready_p, _ = self.pair(False, False)
    self.assertEqual(self.observe(ready_p, [])[1], 'cruise_state_unverified')

  def test_cruise_window_is_60ms(self):
    _, cruise_p = self.pair(False, False, t=NOW - CRUISE_MAX_AGE_NS - 5_000_000)
    ready_p, _ = self.pair(False, False)
    self.assertEqual(self.observe(ready_p, cruise_p)[0], Ready.UNKNOWN)

  def test_repeated_stamp_is_not_current(self):
    t = NOW - 20_000_000
    ready_p = [(t, [(0x35, ready35(1, False), 1)]), (t, [(0x35, ready35(2, False), 1)])]
    self.assertEqual(self.observe(ready_p, self.pair(False, False)[1])[0], Ready.UNKNOWN)


class PrepareTest(unittest.TestCase):
  def test_stock_and_unknown_never_take_over(self):
    for prepared in (Ready.STOCK, Ready.UNKNOWN):
      uds = FakeUds()
      s = machine(uds, prepared=prepared)
      self.assertIs(s.phase, Phase.STOCK)
      self.assertEqual(attempt(s), 'stock')
      self.assertEqual(uds.calls, [])
      s.close()


class TakeoverTest(unittest.TestCase):
  def test_success_sequence(self):
    uds = FakeUds()
    s = machine(uds)
    self.assertEqual(attempt(s), 'quiet')
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x28\x03\x01'])
    self.assertEqual(s.confirm_quiet(NOW + QUIET_NS - 1, [], sources_current=True), 'quiet')
    self.assertEqual(s.confirm_quiet(NOW + QUIET_NS, [], sources_current=True), 'owned')
    self.assertIs(s.phase, Phase.OWNED)
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x28\x03\x01'])

  def test_preconditions_wait_without_ecu_traffic(self):
    for override in ({'park': False}, {'standstill': False}, {'brake_pressed': True}, {'acc_faulted': True},
                     {'sources_current': False}):
      uds = FakeUds()
      s = machine(uds)
      self.assertEqual(attempt(s, **override), 'wait', override)
      self.assertIs(s.phase, Phase.PENDING)
      self.assertEqual(uds.calls, [], override)
    uds = FakeUds()
    s = machine(uds, admitted=False)
    self.assertEqual(attempt(s), 'wait')
    self.assertEqual(uds.calls, [])

  def test_ready_or_unknown_aborts_without_ecu_traffic(self):
    for ready in (Ready.STOCK, Ready.UNKNOWN):
      uds = FakeUds()
      s = machine(uds)
      self.assertEqual(attempt(s, ready=ready), 'abort')
      self.assertIs(s.phase, Phase.ABORT)
      self.assertEqual(uds.calls, [])
      self.assertEqual(s.restore(NOW, lambda since: False), 'restored')
      s.close()

  def test_ready_observed_via_observers_aborts_before_takeover(self):
    ready, cruise = ready_observer(), cruise_observer()
    t = NOW - 20_000_000
    ready.update([(t, [(0x35, ready35(1, True), 1)]), (t + 1_000_000, [(0x35, ready35(2, True), 1)])], NOW)
    decision, _ = ready_from_0x035(ready, cruise, NOW, 0)
    uds = FakeUds()
    s = machine(uds)
    self.assertEqual(attempt(s, ready=decision), 'abort')
    self.assertEqual(uds.calls, [])
    self.assertIn('stock', s.fault)

  def test_10_03_rejected_restores_with_10_01(self):
    for reply in (b'\x7f\x10\x22', b'\x50\x01', None, b'\x50\x03\x00'):
      uds = FakeUds({b'\x10\x03': reply})
      s = machine(uds)
      self.assertEqual(attempt(s), 'abort', reply)
      self.assertEqual(uds.calls, [b'\x10\x03', b'\x10\x01'], reply)
      self.assertIs(s.phase, Phase.ABORT)
      self.assertEqual(s.restore(NOW, lambda since: True), 'restored')
      s.close()

  def test_admission_exception_waits(self):
    def boom():
      raise OSError('panda')

    uds = FakeUds()
    s = Ev6Startup(uds, boom, Ready.PENDING)
    self.assertEqual(attempt(s), 'wait')
    self.assertEqual(uds.calls, [])

  def test_10_03_with_p2_timing_bytes_accepted(self):
    uds = FakeUds({b'\x10\x03': b'\x50\x03\x00\x32\x01\xf4'})
    s = machine(uds)
    self.assertEqual(attempt(s), 'quiet')

  def test_28_03_01_silent_restores_full_sequence(self):
    uds = FakeUds({b'\x28\x03\x01': None})
    s = machine(uds)
    self.assertEqual(attempt(s), 'abort')
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x28\x03\x01'] + RESTORE_SEQ)
    self.assertIn('28 03 01', s.fault)

  def test_28_03_01_wrong_ack_restores_full_sequence(self):
    for reply in (b'\x68\x03\x01', b'\x68\x00', b'\x7f\x28\x22', b'\x68\x03\x00'):
      uds = FakeUds({b'\x28\x03\x01': reply})
      s = machine(uds)
      self.assertEqual(attempt(s), 'abort', reply)
      self.assertEqual(uds.calls[-3:], RESTORE_SEQ, reply)

  def test_uds_exception_is_a_failure(self):
    uds = FakeUds({b'\x10\x03': OSError('bus down')})
    s = machine(uds)
    self.assertEqual(attempt(s), 'abort')
    self.assertIs(s.phase, Phase.ABORT)

  def test_confirm_quiet_outside_quiet_reports_phase(self):
    self.assertEqual(machine().confirm_quiet(NOW, [], sources_current=True), 'pending')
    self.assertEqual(owned().confirm_quiet(NOW, [], sources_current=True), 'owned')

  def test_attempt_is_idempotent_after_owned_and_abort(self):
    uds = FakeUds()
    s = owned(uds)
    calls = list(uds.calls)
    self.assertEqual(attempt(s, NOW + SECOND), 'owned')
    self.assertEqual(uds.calls, calls)
    bad = machine(FakeUds({b'\x10\x03': None}))
    attempt(bad)
    self.assertEqual(attempt(bad), 'abort')


class QuietTest(unittest.TestCase):
  def quiet_machine(self):
    s = machine()
    self.assertEqual(attempt(s), 'quiet')
    return s

  def test_claimed_bus1_after_ack_aborts_and_restores(self):
    s = self.quiet_machine()
    packets = [(NOW + 1, [(0x1A0, b'\x00' * 32, 1)])]
    self.assertEqual(s.confirm_quiet(NOW + 1_000_000, packets, sources_current=True), 'abort')
    self.assertIn('0x1A0', s.fault)
    self.assertEqual(s.uds.calls[-3:], RESTORE_SEQ)

  def test_claimed_bus0_100_and_500_abort(self):
    for address in (0x100, 0x500):
      s = self.quiet_machine()
      self.assertEqual(s.confirm_quiet(NOW + 1_000_000, [(NOW + 1, [(address, b'\x00' * 24, 0)])], sources_current=True), 'abort')

  def test_same_address_on_other_bus_is_not_claimed(self):
    s = self.quiet_machine()
    packets = [(NOW + 1, [(0x100, b'\x00' * 24, 1), (0x500, b'\x00' * 16, 1)])]
    self.assertEqual(s.confirm_quiet(NOW + 1_000_000, packets, sources_current=True), 'quiet')

  def test_packet_stamped_at_or_before_ack_aborts(self):
    s = self.quiet_machine()
    self.assertEqual(s.confirm_quiet(NOW + 1, [(NOW, [(0x35, b'\x00' * 32, 1)])], sources_current=True), 'abort')

  def test_future_stamp_aborts(self):
    s = self.quiet_machine()
    self.assertEqual(s.confirm_quiet(NOW + 1, [(NOW + 5, [(0x35, b'\x00' * 32, 1)])], sources_current=True), 'abort')

  def test_sources_not_current_at_deadline_aborts(self):
    s = self.quiet_machine()
    self.assertEqual(s.confirm_quiet(NOW + QUIET_NS, [], sources_current=False), 'abort')
    self.assertIn('not current', s.fault)

  def test_clock_reversal_aborts(self):
    s = self.quiet_machine()
    self.assertEqual(s.confirm_quiet(NOW - 1, [], sources_current=True), 'abort')
    self.assertIn('clock', s.fault)

  def test_budget_is_200_ms(self):
    s = self.quiet_machine()
    self.assertEqual(s.confirm_quiet(NOW + QUIET_NS - 1, [], sources_current=True), 'quiet')
    self.assertIs(s.phase, Phase.QUIET)

  def test_quiet_window_starts_at_the_ack_not_the_tick(self):
    # The blocking 10 03 / 28 03 01 exchange took ~100 ms on the car; the ECU's last frames before the ack are
    # stamped inside that exchange and must not count as transmitting after the ack.
    acked = NOW + 100_000_000
    s = Ev6Startup(FakeUds(), lambda: True, Ready.PENDING, clock=lambda: acked)
    self.assertEqual(attempt(s), 'quiet')
    self.assertEqual(s.ack_floor_ns, acked)
    self.assertEqual(s.quiet_deadline_ns, acked + QUIET_NS)
    self.assertEqual(s.started_ns, NOW)  # the handoff deadline still runs from the tick (stricter)
    self.assertEqual(s.confirm_quiet(acked + QUIET_NS - 1, [], sources_current=True), 'quiet')
    self.assertEqual(s.confirm_quiet(acked + QUIET_NS, [], sources_current=True), 'owned')

  def test_claimed_frame_after_the_ack_still_aborts_with_clock(self):
    acked = NOW + 100_000_000
    s = Ev6Startup(FakeUds(), lambda: True, Ready.PENDING, clock=lambda: acked)
    self.assertEqual(attempt(s), 'quiet')
    self.assertEqual(s.confirm_quiet(acked + 2, [(acked + 1, [(0xCB, b'\x00' * 24, 1)])], sources_current=True), 'abort')
    self.assertIn('0x0CB', s.fault)

  def test_ack_clock_before_tick_fails_closed(self):
    s = Ev6Startup(FakeUds(), lambda: True, Ready.PENDING, clock=lambda: NOW - 1)
    self.assertEqual(attempt(s), 'abort')
    self.assertIn('clock reversed', s.fault)
    self.assertEqual(s.uds.calls[-3:], RESTORE_SEQ)


class MaintainTest(unittest.TestCase):
  def test_tester_sent_once_per_second_after_handoff(self):
    s = handed_off(at=NOW + 100_000_000)
    sent = []
    s.maintain(NOW + 200_000_000, sent.append)
    self.assertEqual(sent, [])
    s.maintain(NOW + 100_000_000 + SECOND - 1, sent.append)
    self.assertEqual(sent, [])
    s.maintain(NOW + 100_000_000 + SECOND, sent.append)
    self.assertEqual(sent, [[TESTER]])

  def test_tester_sent_before_handoff_then_deadline_faults(self):
    uds = FakeUds()
    s = owned(uds)
    sent = []
    s.maintain(NOW + QUIET_NS, sent.append)
    self.assertEqual(sent, [[TESTER]])
    s.maintain(NOW + SECOND - 1, sent.append)
    self.assertEqual(len(sent), 1)
    s.maintain(NOW + SECOND, sent.append)
    self.assertIs(s.phase, Phase.ABORT)
    self.assertIn('1.0 s', s.fault)
    self.assertEqual(len(sent), 1)
    self.assertEqual(uds.calls[-3:], RESTORE_SEQ)

  def test_handoff_before_deadline_no_fault(self):
    s = owned()
    s.note_emitted(handoff_set(), NOW + SECOND - 1)
    s.maintain(NOW + SECOND, lambda frames: None)
    self.assertIs(s.phase, Phase.OWNED)
    self.assertIsNone(s.fault)

  def test_clock_reversal_faults(self):
    s = handed_off()
    s.maintain(NOW - 1, lambda frames: None)
    self.assertIs(s.phase, Phase.ABORT)

  def test_send_exception_faults_and_restores(self):
    uds = FakeUds()
    s = owned(uds)

    def boom(frames):
      raise OSError('no bus')

    s.maintain(NOW + QUIET_NS, boom)
    self.assertIs(s.phase, Phase.ABORT)
    self.assertEqual(uds.calls[-3:], RESTORE_SEQ)

  def test_maintain_is_noop_when_not_owned(self):
    uds = FakeUds()
    s = machine(uds)
    sent = []
    s.maintain(NOW, sent.append)
    self.assertEqual((sent, uds.calls), ([], []))


class NoteEmittedTest(unittest.TestCase):
  def assert_fault(self, s, frames, at=NOW + SECOND // 10, text=None):
    uds = s.uds
    s.note_emitted(frames, at)
    self.assertIs(s.phase, Phase.ABORT)
    self.assertFalse(s.handed_off)
    if text:
      self.assertIn(text, s.fault)
    self.assertEqual(uds.calls[-3:], RESTORE_SEQ)

  def test_neutral_handoff_set_hands_off(self):
    s = owned()
    s.note_emitted(handoff_set(), NOW + 100_000_000)
    self.assertTrue(s.handed_off)
    self.assertIsNone(s.fault)

  def test_set_without_tester_is_not_the_handoff_set(self):
    s = owned()
    s.note_emitted(handoff_set(tester=False), NOW + 100_000_000)
    self.assertFalse(s.handed_off)
    self.assertIs(s.phase, Phase.OWNED)

  def test_set_without_cb_is_not_the_handoff_set(self):
    s = owned()
    frames = [f for f in handoff_set() if f[0] != 0xCB]
    s.note_emitted(frames, NOW + 100_000_000)
    self.assertFalse(s.handed_off)
    self.assertIs(s.phase, Phase.OWNED)

  def test_non_neutral_first_set_faults(self):
    cases = {
      'aReqValue': dict(scc_data=scc(value=0.5)),
      'aReqRaw': dict(scc_data=scc(raw=0.5)),
      'ACCMode': dict(scc_data=scc(mode=1)),
      'LFA_ALT lvl2': dict(lfa_data=lfa(lvl2=2)),
    }
    for name, kwargs in cases.items():
      s = owned()
      self.assert_fault(s, handoff_set(**kwargs), text='not neutral')
      self.assertEqual(s.phase, Phase.ABORT, name)

  def test_bad_crc_or_length_faults(self):
    s = owned()
    frames = handoff_set()
    bad = bytearray(frames[1][1])
    bad[0] ^= 0x01
    frames[1] = (0x1A0, bytes(bad), 1)
    self.assert_fault(s, frames, text='length or CRC')
    s = owned()
    frames = handoff_set()
    frames[2] = (0x100, frames[2][1][:23], 0)
    self.assert_fault(s, frames, text='length or CRC')

  def test_duplicate_critical_frame_faults(self):
    s = owned()
    self.assert_fault(s, handoff_set(extra=[(0x100, frame(0x100, bytes(24)), 0)]), text='duplicate')

  def test_late_set_faults(self):
    s = owned()
    self.assert_fault(s, handoff_set(), at=NOW + SECOND, text='late')

  def test_after_handoff_set_without_tester_leaves_timer(self):
    s = handed_off()
    s.note_emitted(handoff_set(tester=False), NOW + 3 * SECOND)
    self.assertIs(s.phase, Phase.OWNED)
    self.assertEqual(s.last_tester_ns, NOW + SECOND // 10)

  def test_after_handoff_sets_are_not_validated(self):
    s = handed_off()
    s.note_emitted(handoff_set(scc_data=scc(mode=2)), NOW + 3 * SECOND)
    self.assertIs(s.phase, Phase.OWNED)
    self.assertIsNone(s.fault)

  def test_frames_outside_owned_are_ignored(self):
    s = machine()
    s.note_emitted(handoff_set(), NOW)
    self.assertFalse(s.handed_off)
    self.assertIs(s.phase, Phase.PENDING)


class CanEmitTest(unittest.TestCase):
  def test_false_before_takeover(self):
    self.assertFalse(machine().can_emit(NOW, sources_current=True, native_ok=True))

  def test_false_in_quiet_window(self):
    s = machine()
    attempt(s)
    self.assertFalse(s.can_emit(NOW + 1, sources_current=True, native_ok=True))

  def test_true_before_and_after_handoff_when_gates_pass(self):
    s = owned()
    self.assertTrue(s.can_emit(NOW + SECOND - 1, sources_current=True, native_ok=True))
    self.assertFalse(s.can_emit(NOW + SECOND, sources_current=True, native_ok=True))
    s.note_emitted(handoff_set(), NOW + 100_000_000)
    self.assertTrue(s.can_emit(NOW + 10 * SECOND, sources_current=True, native_ok=True))

  def test_each_gate_false(self):
    s = handed_off()
    self.assertFalse(s.can_emit(NOW, sources_current=False, native_ok=True))
    self.assertFalse(s.can_emit(NOW, sources_current=True, native_ok=False))
    self.assertFalse(s.can_emit(NOW, sources_current=True, native_ok=None))
    s.restore(NOW, lambda since: False)
    self.assertFalse(s.can_emit(NOW, sources_current=True, native_ok=True))

  def test_false_after_fault(self):
    s = owned()
    s.note_emitted(handoff_set(scc_data=scc(mode=1)), NOW + 1)
    self.assertFalse(s.can_emit(NOW + 2, sources_current=True, native_ok=True))

  def test_false_when_not_handed_off_past_one_second(self):
    s = owned()
    self.assertFalse(s.can_emit(NOW + SECOND, sources_current=True, native_ok=True))


class RestoreTest(unittest.TestCase):
  def test_untouched_restore_is_trivial(self):
    uds = FakeUds()
    s = machine(uds)
    self.assertEqual(s.restore(NOW, lambda since: False), 'restored')
    s.close()
    self.assertEqual(uds.calls, [])

  def test_owned_exit_sends_sequence_then_waits_for_0x1a0(self):
    uds = FakeUds()
    s = handed_off(uds)
    seen = []

    def pred(since):
      seen.append(since)
      return True

    self.assertEqual(s.restore(NOW + SECOND, pred), 'waiting')
    self.assertEqual(uds.calls[-3:], RESTORE_SEQ)
    self.assertEqual(s.restore(NOW + SECOND + 1, pred), 'restored')
    self.assertEqual(seen, [NOW + SECOND + 1])
    s.close()
    self.assertIs(s.phase, Phase.RESTORED)

  def test_no_0x1a0_within_300_ms_fails_and_close_raises(self):
    s = handed_off()
    t = NOW + SECOND
    self.assertEqual(s.restore(t, lambda since: False), 'waiting')
    self.assertEqual(s.restore(t + 1, lambda since: False), 'waiting')
    self.assertEqual(s.restore(t + 1 + RESTORE_WAIT_NS, lambda since: False), 'waiting')
    self.assertEqual(s.restore(t + 2 + RESTORE_WAIT_NS, lambda since: False), 'failed')
    self.assertIs(s.phase, Phase.ABORT)
    with self.assertRaises(RuntimeError):
      s.close()

  def test_late_0x1a0_after_deadline_still_fails(self):
    s = handed_off()
    t = NOW + SECOND
    s.restore(t, lambda since: False)
    s.restore(t + 1, lambda since: False)
    self.assertEqual(s.restore(t + 1 + RESTORE_WAIT_NS + 1, lambda since: True), 'failed')

  def test_retry_after_timeout_replays_sequence(self):
    uds = FakeUds()
    s = handed_off(uds)
    t = NOW + SECOND
    s.restore(t, lambda since: False)
    s.restore(t + 1, lambda since: False)
    self.assertEqual(s.restore(t + 2 + RESTORE_WAIT_NS, lambda since: False), 'failed')
    self.assertEqual(s.restore(t + 3 + RESTORE_WAIT_NS, lambda since: True), 'waiting')
    self.assertEqual(uds.calls[-6:], RESTORE_SEQ + RESTORE_SEQ)

  def test_admission_false_waits_without_traffic(self):
    gate = {'open': True}
    uds = FakeUds()
    s = Ev6Startup(uds, lambda: gate['open'], Ready.PENDING)
    attempt(s)
    s.confirm_quiet(NOW + QUIET_NS, [], sources_current=True)
    gate['open'] = False
    calls = list(uds.calls)
    self.assertEqual(s.restore(NOW + 2 * SECOND, lambda since: True), 'waiting')
    self.assertEqual(uds.calls, calls)
    gate['open'] = True
    self.assertEqual(s.restore(NOW + 2 * SECOND, lambda since: True), 'waiting')
    self.assertEqual(s.restore(NOW + 2 * SECOND + 1, lambda since: True), 'restored')

  def test_fault_without_admission_skips_auto_restore_then_restore_completes(self):
    gate = {'open': True}

    def close_gate_on_ack(payload):
      if payload == b'\x28\x03\x01':
        gate['open'] = False

    uds = FakeUds({b'\x28\x03\x01': None}, hook=close_gate_on_ack)
    s = Ev6Startup(uds, lambda: gate['open'], Ready.PENDING)
    self.assertEqual(attempt(s), 'abort')
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x28\x03\x01'])
    self.assertEqual(s.restore(NOW, lambda since: True), 'waiting')
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x28\x03\x01'])
    gate['open'] = True
    self.assertEqual(s.restore(NOW, lambda since: True), 'waiting')
    self.assertEqual(uds.calls[-3:], RESTORE_SEQ)
    self.assertEqual(s.restore(NOW + 1, lambda since: True), 'restored')

  def test_restore_uds_failure_then_retry(self):
    uds = FakeUds({b'\x10\x03': b'\x50\x03', b'\x28\x00\x01': b'\x7f\x28\x12'})
    s = handed_off(uds)
    self.assertEqual(s.restore(NOW + SECOND, lambda since: True), 'failed')
    uds.responses[b'\x28\x00\x01'] = b'\x68\x00'
    self.assertEqual(s.restore(NOW + SECOND, lambda since: True), 'waiting')
    self.assertEqual(s.restore(NOW + SECOND + 1, lambda since: True), 'restored')

  def test_session_only_restore_uses_10_01(self):
    uds = FakeUds({b'\x10\x03': None})
    s = machine(uds)
    attempt(s)
    self.assertEqual(uds.calls, [b'\x10\x03', b'\x10\x01'])
    self.assertEqual(s.restore(NOW, lambda since: True), 'restored')
    s.close()

  def test_restore_after_success_stays_restored(self):
    s = handed_off()
    t = NOW + SECOND
    s.restore(t, lambda since: True)
    self.assertEqual(s.restore(t + 1, lambda since: True), 'restored')
    self.assertEqual(s.restore(t + 2, lambda since: False), 'restored')
    s.close()

  def test_close_raises_when_owned_and_unrestored(self):
    s = owned()
    with self.assertRaises(RuntimeError):
      s.close()


if __name__ == '__main__':
  unittest.main()


class TestRestoreAfterOwnedIsBlocked(unittest.TestCase):
  def test_restore_fails_fast_and_close_raises_without_hanging(self):
    # After OWNED the 0x7895 safety passes only the 0x730 tester payload, so the restore's 10 03 never reaches the ECU
    # (the transport returns no answer). restore must report 'failed' at once on every call, and close() raises.
    s = owned()
    s.uds = lambda addr, payload: None  # the 0x7895 safety blocks every request except the tester payload
    for _ in range(3):
      self.assertEqual(s.restore(NOW + 3 * SECOND, lambda since: False), 'failed')
    with self.assertRaises(RuntimeError):
      s.close()
