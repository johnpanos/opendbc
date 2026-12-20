"""EV6 HDA II (Wind) takeover state machine.

Pure logic: the UDS transport, diagnostic admission, frame feeds and tester send are
injected, and every time-dependent call takes now_ns. Nothing here touches a bus.

Fail-closed rules:
- Preconditions that may still become true (Park, standstill, brake, accFaulted,
  admission, sources) return 'wait' without any ECU request.
- READY observed or unverified at takeover is a terminal ABORT without any ECU request.
- Once the first ECU request (10 03) is sent, any failure ABORTs and sends the stock
  restore sequence (10 03, 28 00 01, 10 01; or only 10 01 if 28 03 01 was never sent).
- A restore is confirmed only by a valid-CRC 0x1A0 from the ECU within 300 ms.
"""
from collections.abc import Callable, Iterable, Sequence
from enum import Enum

from opendbc.car import make_tester_present_msg
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum

Frame = tuple[int, bytes, int]  # (address, data, bus)
UdsTransport = Callable[[int, bytes], bytes | None]  # request on 0x730; full 0x738 response payload, None on timeout

SECOND_NS = 1_000_000_000
QUIET_NS = 200_000_000  # claimed sources must go silent within this budget after the 28 03 01 ack
HANDOFF_NS = SECOND_NS  # first neutral SCC set must be emitted within this budget after 10 03
RESTORE_WAIT_NS = 300_000_000
READY_MAX_AGE_NS = 100_000_000
CRUISE_MAX_AGE_NS = 60_000_000
NEUTRAL_RAW = 1023  # aReqValue / aReqRaw raw value for 0 m/s^2

TESTER_ADDR, TESTER_BUS = 0x730, 1
TESTER: Frame = (TESTER_ADDR, make_tester_present_msg(TESTER_ADDR, TESTER_BUS, suppress_response=True).dat, TESTER_BUS)
SESSION_DEFAULT = b'\x10\x01'
SESSION_EXTENDED = b'\x10\x03'
COMM_DISABLE = b'\x28\x03\x01'  # disable RX+TX, verified before READY
COMM_ENABLE = b'\x28\x00\x01'

# First emitted set must carry all of these (address, bus); lengths and CRCs are checked too.
REPLACEMENT_LENGTH = {(0x1A0, 1): 32, (0x100, 0): 24, (0xCB, 1): 24}
CRITICAL = frozenset((*REPLACEMENT_LENGTH, (TESTER_ADDR, TESTER_BUS)))
CLAIMED_BUS1 = frozenset((0xCB, 0x12A, 0x1A0, 0x1E0, 0x1BA, 0x1E5, 0x160, 0x161, 0x162, 0x1EA, 0x200, 0x345, 0x38C, 0x1DA))
CLAIMED_BUS0 = frozenset((0x100, 0x500))


class Phase(Enum):
  STOCK = 'stock'  # READY or unverified at prepare: stock CarParams, never a takeover
  PENDING = 'pending'
  QUIET = 'quiet'  # 10 03 and 28 03 01 acknowledged; waiting for claimed sources to go silent
  OWNED = 'owned'
  ABORT = 'abort'
  RESTORED = 'restored'


class Ready(Enum):
  STOCK = 'stock'  # READY observed: nothing to take over
  PENDING = 'pending'  # not READY and factory cruise available
  UNKNOWN = 'unknown'  # unverified: never touch the ECU


class StreamObserver:
  """One bus-1 CAN-FD stream: fixed length, valid HKG CRC, counter advancing by one per frame."""

  def __init__(self, address: int, length: int, blocked: Callable[[bytes], bool]):
    self.address, self.length, self.blocked = address, length, blocked
    self.last_stamp = 0
    self.last_counter: int | None = None
    self.sample: tuple[int, bool] | None = None

  def update(self, packets: Iterable[tuple[int, Sequence[Frame]]], now_ns: int) -> None:
    for stamp, frames in packets:
      # One CAN event can carry several frames with the same stamp, so qualify the stamp once per event.
      current = type(stamp) is int and self.last_stamp < stamp <= now_ns
      for address, data, bus in frames:
        if address != self.address or bus != 1:
          continue
        if not current or len(data) != self.length:
          self.sample = None
          continue
        self.last_stamp = stamp
        if int.from_bytes(data[:2], 'little') != hkg_can_fd_checksum(address, None, bytearray(data)):
          self.sample = None
          continue
        counter = data[2]
        advancing = self.last_counter is not None and counter == (self.last_counter + 1) % 256
        self.last_counter = counter
        self.sample = (stamp, self.blocked(data)) if advancing else None

  def current(self, now_ns: int, floor_ns: int, max_age_ns: int) -> bool | None:
    if self.sample is None:
      return None
    stamp, value = self.sample
    if not floor_ns < stamp <= now_ns or now_ns - stamp > max_age_ns:
      return None
    return value


def ready_observer() -> StreamObserver:
  return StreamObserver(0x35, 32, lambda data: bool(data[3] & 0x40))  # bit 30 set = READY


def cruise_observer() -> StreamObserver:
  return StreamObserver(0x175, 24, lambda data: bool(data[8] & 0x0C))  # TCS.ACCEnable nonzero = factory cruise unavailable


def ready_from_0x035(ready: StreamObserver, cruise: StreamObserver, now_ns: int, floor_ns: int) -> tuple[Ready, str]:
  """Spec 1.1: READY set -> STOCK; READY clear and cruise available -> PENDING; anything unverified -> UNKNOWN."""
  value = ready.current(now_ns, floor_ns, READY_MAX_AGE_NS)
  if value is None:
    return Ready.UNKNOWN, 'ready_state_unverified'
  if value:
    return Ready.STOCK, 'vehicle_already_ready'
  blocked = cruise.current(now_ns, floor_ns, CRUISE_MAX_AGE_NS)
  if blocked is None:
    return Ready.UNKNOWN, 'cruise_state_unverified'
  if blocked:
    return Ready.UNKNOWN, 'factory_cruise_unavailable'
  return Ready.PENDING, 'pre_ready_cruise_available'


def _accepted(request: bytes, response: bytes) -> bool:
  sub = request[1]
  if request[0] == 0x10:  # 10 xx -> 50 xx, with 0 or 4 P2 timing bytes
    return response[:2] == bytes((0x50, sub)) and len(response) in (2, 6)
  return response == bytes((0x68, sub))  # 28 xx 01 -> 68 xx, no payload


def _neutral(scc: bytes, angle: bytes) -> bool:
  """0x1A0 aReqValue (bits 128-138) and aReqRaw (140-150) at 1023, ACCMode (68-70) 0;
  0xCB ADAS_ActvACILvl2Sta (28-31) 1 = INACTIVE (DBC VAL table)."""
  acc_req_value = int.from_bytes(scc[16:18], 'little') & 0x7FF
  acc_req_raw = (int.from_bytes(scc[17:19], 'little') >> 4) & 0x7FF
  return (acc_req_value == NEUTRAL_RAW and acc_req_raw == NEUTRAL_RAW and
          ((scc[8] >> 4) & 7) == 0 and (angle[3] >> 4) == 1)


class Ev6Startup:
  def __init__(self, uds: UdsTransport, admission: Callable[[], bool], prepared: Ready,
               clock: Callable[[], int] | None = None):
    self.uds = uds
    self.admission = admission
    # UDS queries block, so the quiet window must start when the 28 03 01 ack arrives, not at the tick's now_ns:
    # frames the ECU sent while the query was in flight are stamped after now_ns but before the ack.
    self.clock = clock
    self.phase = Phase.PENDING if prepared is Ready.PENDING else Phase.STOCK
    self.fault: str | None = None
    self.session_attempted = self.takeover_attempted = False
    self.started_ns: int | None = None  # the 10 03 clock: handoff deadline and tester schedule start here
    self.ack_floor_ns = 0
    self.quiet_deadline_ns = 0
    self.handed_off = False
    self.last_tester_ns: int | None = None
    self.closed = self.restored = self.uds_restored = False
    self.restore_floor_ns: int | None = None
    self.restore_deadline_ns = 0

  def attempt_takeover(self, now_ns: int, *, park: bool, standstill: bool, brake_pressed: bool, acc_faulted: bool,
                       ready: Ready, sources_current: bool) -> str:
    """Returns 'wait' (no ECU traffic), 'quiet' (ack received; call confirm_quiet), or 'abort'.
    Once past PENDING, returns the current phase value without touching the ECU."""
    if self.phase is not Phase.PENDING:
      return self.phase.value
    if ready is not Ready.PENDING:
      return self._abort(f'ready {ready.value} before takeover; no ECU mutation')
    if not (park and standstill and not brake_pressed and not acc_faulted and sources_current and self._admitted()):
      return 'wait'
    self.session_attempted = True
    if not self._query(SESSION_EXTENDED):
      return self._fail('10 03 not confirmed')
    self.started_ns = now_ns
    self.takeover_attempted = True
    if not self._query(COMM_DISABLE):
      return self._fail('28 03 01 not acknowledged')
    acked_ns = self.clock() if self.clock is not None else now_ns
    if acked_ns < now_ns:
      return self._fail('clock reversed during takeover')
    self.ack_floor_ns = acked_ns
    self.quiet_deadline_ns = acked_ns + QUIET_NS
    self.phase = Phase.QUIET
    return 'quiet'

  def confirm_quiet(self, now_ns: int, packets: Iterable[tuple[int, Sequence[Frame]]], *, sources_current: bool) -> str:
    """Call each tick during QUIET. Returns 'quiet', 'owned' or 'abort'.
    sources_current must be evaluated by the caller with stamps after ack_floor_ns."""
    if self.phase is not Phase.QUIET:
      return self.phase.value
    if now_ns < self.ack_floor_ns:
      return self._fail('clock reversed during quiet window')
    for stamp, frames in packets:
      for address, _data, bus in frames:
        if (bus == 1 and address in CLAIMED_BUS1) or (bus == 0 and address in CLAIMED_BUS0):
          return self._fail(f'claimed source 0x{address:03X} bus {bus} still transmitting after ack')
      if not self.ack_floor_ns < stamp <= now_ns:
        return self._fail('unstamped pre-ack or future frame during quiet window')
    if now_ns < self.quiet_deadline_ns:
      return 'quiet'
    if sources_current is not True:
      return self._fail('independent sources not current after ack')
    self.phase = Phase.OWNED
    return 'owned'

  def maintain(self, now_ns: int, send: Callable[[list[Frame]], None]) -> None:
    """Call every tick. Sends tester-present to 0x730 bus 1 (suppressed response) at most once per 1.0 s while OWNED."""
    if self.phase is not Phase.OWNED or self.closed or self.started_ns is None:
      return
    if now_ns < self.started_ns or (self.last_tester_ns is not None and now_ns < self.last_tester_ns):
      self._fail('diagnostic clock reversed')
      return
    if not self.handed_off and now_ns - self.started_ns >= HANDOFF_NS:
      self._fail('no neutral 0x1A0 handoff within 1.0 s')
      return
    if self.last_tester_ns is None or now_ns - self.last_tester_ns >= SECOND_NS:
      try:
        send([TESTER])
      except Exception:
        self._fail('tester-present send failed')
        return
      self.last_tester_ns = now_ns

  def note_emitted(self, frames: Sequence[Frame], now_ns: int) -> None:
    """Feed every frame set actually sent while OWNED. Validates the handoff set (tester, 0x1A0, 0x100, 0xCB)."""
    if self.phase is not Phase.OWNED or self.closed or self.started_ns is None:
      return
    if self.handed_off:
      if TESTER in frames:
        self.last_tester_ns = now_ns
      return
    if now_ns - self.started_ns >= HANDOFF_NS:
      self._fail('first emitted replacement set arrived late')
      return
    critical = [(address, bus) for address, _data, bus in frames if (address, bus) in CRITICAL]
    if len(critical) != len(set(critical)):
      self._fail('duplicate critical frame in first emitted set')
      return
    by_id = {(address, bus): data for address, data, bus in frames}
    if TESTER not in frames or any(key not in by_id for key in REPLACEMENT_LENGTH):
      return  # not the handoff set yet; the 1.0 s deadline in maintain() bounds the wait
    for (address, bus), length in REPLACEMENT_LENGTH.items():
      data = by_id[(address, bus)]
      if len(data) != length or int.from_bytes(data[:2], 'little') != hkg_can_fd_checksum(address, None, bytearray(data)):
        self._fail(f'first emitted replacement 0x{address:03X} bus {bus} length or CRC invalid')
        return
    if not _neutral(by_id[(0x1A0, 1)], by_id[(0xCB, 1)]):
      self._fail('first emitted replacement was not neutral')
      return
    self.handed_off = True
    self.last_tester_ns = now_ns

  def can_emit(self, now_ns: int, *, sources_current: bool, native_ok: bool) -> bool:
    """Fail-closed emission gate. native_ok must be True only when the panda reports the long CP's
    safetyModel/safetyParam (0x7895) with fresh state; the caller owns that check."""
    if self.phase is not Phase.OWNED or self.closed or self.fault is not None or self.started_ns is None:
      return False
    if native_ok is not True or sources_current is not True:
      return False
    return self.handed_off or 0 <= now_ns - self.started_ns < HANDOFF_NS

  def restore(self, now_ns: int, can_recv_ecu_ok: Callable[[int], bool]) -> str:
    """Stops emission and restores the stock ECU. Call repeatedly until it returns 'restored' or 'failed'.
    can_recv_ecu_ok(since_ns) must return True only for a valid-CRC 0x1A0 bus 1 stamped after since_ns."""
    self.closed = True
    if self.restored:
      return 'restored'
    if not self.session_attempted:
      self.restored = True
      return 'restored'
    if not self._admitted():
      return 'waiting'
    if not self.uds_restored:
      if not self._restore_uds():
        self.phase = Phase.ABORT
        self.fault = self.fault or 'stock restore sequence not acknowledged'
        return 'failed'
      self.restore_floor_ns = None  # the 300 ms wait starts on the next call, after the UDS exchange
      return 'waiting'
    if self.restore_floor_ns is None:
      self.restore_floor_ns = now_ns
      self.restore_deadline_ns = now_ns + RESTORE_WAIT_NS
    if now_ns <= self.restore_deadline_ns and can_recv_ecu_ok(self.restore_floor_ns):
      self.restored = True
      self.phase = Phase.RESTORED
      return 'restored'
    if now_ns > self.restore_deadline_ns:
      self.phase = Phase.ABORT
      self.uds_restored = False  # a retry replays the stock sequence before waiting again
      self.fault = self.fault or 'no valid 0x1A0 from ECU within 300 ms of restore'
      return 'failed'
    return 'waiting'

  def close(self) -> None:
    """Raises if the ECU was ever touched and restoration is not confirmed. Call restore() first."""
    self.closed = True
    if self.session_attempted and not self.restored:
      raise RuntimeError(f'EV6 stock restoration unverified: {self.fault}')

  def _admitted(self) -> bool:
    try:
      return self.admission() is True
    except Exception:
      return False

  def _query(self, request: bytes) -> bool:
    try:
      response = self.uds(TESTER_ADDR, request)
    except Exception:
      return False
    return response is not None and _accepted(request, response)

  def _restore_uds(self) -> bool:
    steps = (SESSION_EXTENDED, COMM_ENABLE, SESSION_DEFAULT) if self.takeover_attempted else (SESSION_DEFAULT,)
    self.uds_restored = all(self._query(step) for step in steps)
    return self.uds_restored

  def _abort(self, reason: str) -> str:
    self.fault = self.fault or reason
    self.phase = Phase.ABORT
    return 'abort'

  def _fail(self, reason: str) -> str:
    self._abort(reason)
    if self.session_attempted and self._admitted():
      self._restore_uds()
    return 'abort'
