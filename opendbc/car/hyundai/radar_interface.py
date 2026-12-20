import math

from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.interfaces import RadarInterfaceBase
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.values import DBC, HYUNDAI_MRR35_RADAR_DBC

RADAR_START_ADDR = 0x500
RADAR_MSG_COUNT = 32

# EV6 HDA II: MRR35 tracks on bus 0, 0x3C4 is the 20 Hz frame trigger
MRR35_RADAR_START_ADDR = 0x3A5
MRR35_RADAR_MSG_COUNT = 32
MRR35_RADAR_CYCLE_NS = 50_000_000

# POC for parsing corner radars: https://github.com/commaai/openpilot/pull/24221/


def is_mrr35(CP) -> bool:
  return DBC[CP.carFingerprint].get(Bus.radar) == HYUNDAI_MRR35_RADAR_DBC


def get_radar_can_parser(CP):
  if Bus.radar not in DBC[CP.carFingerprint]:
    return None

  if is_mrr35(CP):
    trigger = MRR35_RADAR_START_ADDR + MRR35_RADAR_MSG_COUNT - 1
    messages = [(f"RADAR_TRACK_{addr:x}", 20 if addr == trigger else float("nan"))
                for addr in range(MRR35_RADAR_START_ADDR, trigger + 1)]
    return CANParser(DBC[CP.carFingerprint][Bus.radar], messages, CanBus(CP).ACAN)

  messages = [(f"RADAR_TRACK_{addr:x}", 50) for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT)]
  return CANParser(DBC[CP.carFingerprint][Bus.radar], messages, 1)


class RadarInterface(RadarInterfaceBase):
  def __init__(self, CP):
    super().__init__(CP)
    self.rcp = None if CP.radarUnavailable else get_radar_can_parser(CP)
    self.mrr35 = is_mrr35(CP)
    self.last_mrr35_trigger_ns = 0
    if self.mrr35:
      self.trigger_msg = MRR35_RADAR_START_ADDR + MRR35_RADAR_MSG_COUNT - 1
    else:
      self.trigger_msg = RADAR_START_ADDR + RADAR_MSG_COUNT - 1

  def _update(self, rcp, updated_messages):
    ret = structs.RadarData()
    if not rcp.can_valid:
      ret.errors.canError = True

    if self.mrr35:
      return self._update_mrr35(rcp, updated_messages, ret)

    for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT):
      msg = rcp.vl[f"RADAR_TRACK_{addr:x}"]

      if addr not in self.pts:
        self.pts[addr] = structs.RadarData.RadarPoint()
        self.pts[addr].trackId = self.track_id
        self.track_id += 1

      valid = msg['STATE'] in (3, 4)
      if valid:
        azimuth = math.radians(msg['AZIMUTH'])
        self.pts[addr].dRel = math.cos(azimuth) * msg['LONG_DIST']
        self.pts[addr].yRel = 0.5 * -math.sin(azimuth) * msg['LONG_DIST']
        self.pts[addr].vRel = msg['REL_SPEED']

      else:
        del self.pts[addr]

    ret.points = list(self.pts.values())
    return ret

  def _update_mrr35(self, rcp, updated_messages, ret):
    # publish once per 20 Hz cycle, only when the trigger carries a newer timestamp
    trigger_ns = rcp.ts_nanos[self.trigger_msg]["LONG_DIST"]
    if trigger_ns <= self.last_mrr35_trigger_ns:
      return None
    self.last_mrr35_trigger_ns = trigger_ns

    for addr in range(MRR35_RADAR_START_ADDR, MRR35_RADAR_START_ADDR + MRR35_RADAR_MSG_COUNT):
      msg = rcp.vl[f"RADAR_TRACK_{addr:x}"]
      source_ns = rcp.ts_nanos[addr]["LONG_DIST"]
      fresh = addr in updated_messages and 0 <= trigger_ns - source_ns <= MRR35_RADAR_CYCLE_NS

      if fresh and msg["STATE"] in (3, 4):
        if addr not in self.pts:
          self.pts[addr] = structs.RadarData.RadarPoint()
          self.pts[addr].trackId = self.track_id
          self.track_id += 1
        self.pts[addr].dRel = msg["LONG_DIST"]
        self.pts[addr].yRel = msg["LAT_DIST"]
        self.pts[addr].vRel = msg["REL_SPEED"]
      elif addr in self.pts:
        del self.pts[addr]

    ret.points = list(self.pts.values())
    return ret
