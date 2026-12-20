"""Fail-closed gate for every Wind long frame.

The takeover (startup) owner is separate code. It provides an object with can_emit() and note_emitted(). CarController
emits no Wind long frame unless the gate is present and can_emit() returns True for this tick. The gate object is
attached by the startup owner; CarController never creates it.
"""
from typing import Protocol

from opendbc.car import CanData


class LongStartupGate(Protocol):
  @property
  def handed_off(self) -> bool:
    """True once the first replacement set was accepted; until then the tester goes out every tick."""
    ...

  def can_emit(self, now_ns: int, sources_current: bool) -> bool:
    """True only once the takeover has finished and the native panda, sources and control are current."""
    ...

  def note_emitted(self, frames: list[CanData], now_ns: int) -> None:
    """Called with the frames actually returned to the card for this tick."""
    ...


def may_emit(gate: LongStartupGate | None, now_ns: int, sources_current: bool) -> bool:
  """No gate, stale sources, a closed gate, or a gate that does not answer exactly True means no frames."""
  return sources_current and gate is not None and gate.can_emit(now_ns, sources_current) is True


def record_emitted(gate: LongStartupGate | None, frames: list[CanData], now_ns: int) -> None:
  if gate is not None:
    gate.note_emitted(frames, now_ns)


class OwnerGateAdapter:
  """Binds a takeover owner to LongStartupGate.

  The committed ev6_startup.Ev6Startup takes can_emit(now_ns, *, sources_current, native_ok); native_ok is the panda
  check the host owns (fresh panda state with the 0x7895 safety), so it is supplied as a callable here.
  """
  def __init__(self, owner, native_ok):
    self.owner = owner
    self.native_ok = native_ok

  @property
  def handed_off(self) -> bool:
    return self.owner.handed_off is True

  def can_emit(self, now_ns: int, sources_current: bool) -> bool:
    return self.owner.can_emit(now_ns, sources_current=sources_current, native_ok=self.native_ok() is True)

  def note_emitted(self, frames: list[CanData], now_ns: int) -> None:
    self.owner.note_emitted(frames, now_ns)
