"""Correlate recent local steering-angle command echoes with a rejection. It never authorizes output.

Ported from StarPilot angle_tx_recovery.py. The local send of an active LFA_ALT (0xCB, level 2) is remembered for a few
frames; an echo of the exact same payload from the bus mirror (bus + 0xC0) inside the 3-frame / 30 ms window marks
the frame as rejected, and the controller then falls back to the measured angle for that frame.
"""
from collections import deque
import time

SAME_FRAME_WINDOW = 3
ECHO_WINDOW_NS = 30_000_000


class AngleTxRecovery:
  def __init__(self, address: int, bus: int, clock=None):
    self.clock = time.monotonic_ns if clock is None else clock
    self.address = address
    self.bus = bus
    self.length = 24 if address == 0xCB else 32
    self.active_index = 3 if address == 0xCB else 9
    self.active_mask = 0xF if address == 0xCB else 3
    self.sent: deque = deque(maxlen=4)
    self.last_packet_ns = 0
    self.pending_frame = -1
    self.pending_sent_ns = -1

  def record(self, frames, frame: int) -> None:
    """Remember our own active commands (level 2 at the active nibble) from this tick's send list."""
    now_ns = self.clock()
    for address, data, bus in frames:
      if address == self.address and bus == self.bus and len(data) == self.length and \
         (data[self.active_index] >> 4 & self.active_mask) == 2:
        self.sent.append((frame, now_ns, bytes(data)))

  def observe(self, packets, frame: int) -> None:
    """Match echoes from the bus mirror. packets: iterable of (stamp_ns, [(address, data, bus), ...])."""
    now_ns = self.clock()
    for stamp, frames in packets:
      if stamp <= self.last_packet_ns:
        continue
      self.last_packet_ns = stamp
      for address, data, bus in frames:
        if address != self.address or bus != self.bus + 0xC0 or len(data) != self.length:
          continue
        # Consume an exact recent command once. The send clock also bounds delayed echoes when updates pause.
        match = next(((sent_frame, sent_ns, sent_data) for sent_frame, sent_ns, sent_data in self.sent
                      if 0 < frame - sent_frame <= SAME_FRAME_WINDOW and 0 <= now_ns - sent_ns <= ECHO_WINDOW_NS and
                      sent_data == bytes(data)), None)
        if match is not None:
          self.sent.remove(match)
          self.pending_frame = frame
          self.pending_sent_ns = match[1]

  def take_rejection(self, frame: int) -> bool:
    """True once for the frame an echo was matched on, if it is still inside the echo window."""
    pending = self.pending_frame == frame and 0 <= self.clock() - self.pending_sent_ns <= ECHO_WINDOW_NS
    self.pending_frame = -1
    return pending
