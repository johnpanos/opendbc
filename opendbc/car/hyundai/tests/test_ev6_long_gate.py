import unittest

from opendbc.car import CanData
from opendbc.car.hyundai.ev6_long_gate import OwnerGateAdapter, may_emit, record_emitted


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


FRAMES = [CanData(0x1A0, bytes(32), 1), CanData(0xCB, bytes(24), 1)]


class TestStartupGate(unittest.TestCase):
  def test_no_gate_never_emits(self):
    self.assertFalse(may_emit(None, 1_000, True))

  def test_closed_gate_never_emits(self):
    gate = FakeGate(answer=False)
    self.assertFalse(may_emit(gate, 1_000, True))
    self.assertEqual(gate.can_emit_calls, [(1_000, True)])

  def test_gate_must_answer_exactly_true(self):
    self.assertFalse(may_emit(FakeGate(answer=1), 1_000, True))  # truthy but not True: fail closed
    self.assertFalse(may_emit(FakeGate(answer=None), 1_000, True))

  def test_stale_sources_never_emit_even_with_open_gate(self):
    gate = FakeGate(answer=True)
    self.assertFalse(may_emit(gate, 5_000, False))
    self.assertEqual(gate.can_emit_calls, [])

  def test_open_gate_passes_source_state(self):
    gate = FakeGate(answer=True)
    self.assertTrue(may_emit(gate, 5_000, True))
    self.assertEqual(gate.can_emit_calls, [(5_000, True)])

  def test_record_emitted_only_with_gate(self):
    record_emitted(None, FRAMES, 1_000)  # no gate: nothing to note, no error
    gate = FakeGate(answer=True)
    record_emitted(gate, FRAMES, 2_000)
    self.assertEqual(len(gate.noted), 1)
    frames, now_ns = gate.noted[0]
    self.assertEqual(now_ns, 2_000)
    self.assertEqual([m.address for m in frames], [0x1A0, 0xCB])

  def test_closed_gate_does_not_note_emission(self):
    gate = FakeGate(answer=False)
    self.assertFalse(may_emit(gate, 1_000, True))
    self.assertEqual(gate.noted, [])


class FakeOwner:
  """Same keyword-only can_emit as the committed startup owner."""
  def __init__(self, answer=True):
    self.answer = answer
    self.calls = []
    self.noted = []

  def can_emit(self, now_ns, *, sources_current, native_ok):
    self.calls.append((now_ns, sources_current, native_ok))
    return self.answer and native_ok is True and sources_current is True

  def note_emitted(self, frames, now_ns):
    self.noted.append((list(frames), now_ns))


class TestOwnerAdapter(unittest.TestCase):
  def test_native_check_is_required(self):
    owner = FakeOwner()
    gate = OwnerGateAdapter(owner, native_ok=lambda: False)
    self.assertFalse(may_emit(gate, 1_000, True))
    self.assertEqual(owner.calls, [(1_000, True, False)])

  def test_passes_through_when_native_and_sources_are_current(self):
    owner = FakeOwner()
    gate = OwnerGateAdapter(owner, native_ok=lambda: True)
    self.assertTrue(may_emit(gate, 1_000, True))
    record_emitted(gate, FRAMES, 1_000)
    self.assertEqual(owner.calls, [(1_000, True, True)])
    self.assertEqual(owner.noted[0][1], 1_000)

  def test_owner_refusal_is_fail_closed(self):
    gate = OwnerGateAdapter(FakeOwner(answer=False), native_ok=lambda: True)
    self.assertFalse(may_emit(gate, 1_000, True))


if __name__ == "__main__":
  unittest.main()
