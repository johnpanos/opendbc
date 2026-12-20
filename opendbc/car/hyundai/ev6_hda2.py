"""2025 Kia EV6 with HDA II (ccNC camera) stock-SCC angle steering.

Only the stock-SCC profile is ported: openpilot steers with LKAS_ALT (0x110) while the
stock radar keeps longitudinal control. Safety param 0x7891 identifies this profile.
"""
from opendbc.car.structs import CarParams
from opendbc.car.hyundai.values import CAR, EV6_2026_HDA2_CAMERA_FW, EV6_2026_HDA2_RADAR_FW

Ecu = CarParams.Ecu

# EV | LKA steer msg | LKA steer msg ALT | CANFD angle steering | EV6 model bank (bits 11-13)
EV6_HDA2_STOCK_PARAM = 0x7891


def is_ev6_hda2(CP) -> bool:
  return (CP.carFingerprint == CAR.KIA_EV6_2025 and len(CP.safetyConfigs) == 1 and
          CP.safetyConfigs[0].safetyParam == EV6_HDA2_STOCK_PARAM)


def ev6_hda2_detected(ret, candidate, fingerprint, car_fw, CAN) -> bool:
  """Exact identity check, run after the safety param is fully composed (EV gas bit included)."""
  ev6_camera = {bytes(fw.fwVersion) for fw in car_fw if fw.ecu == Ecu.fwdCamera and fw.address == 0x7c4 and
                fw.subAddress == 0 and bytes(fw.fwVersion).startswith(b"\xf1\x00")}
  ev6_radar = {bytes(fw.fwVersion) for fw in car_fw if fw.ecu == Ecu.fwdRadar and fw.address == 0x7d0 and
               fw.subAddress == 0 and bytes(fw.fwVersion).startswith(b"\xf1\x00")}

  return (candidate == CAR.KIA_EV6_2025 and ev6_camera == {EV6_2026_HDA2_CAMERA_FW} and
          ev6_radar == {EV6_2026_HDA2_RADAR_FW} and len(ret.safetyConfigs) == 1 and
          ret.safetyConfigs[0].safetyParam == EV6_HDA2_STOCK_PARAM and
          (CAN.ACAN, CAN.ECAN, CAN.CAM) == (0, 1, 2) and
          all(fingerprint[CAN.CAM].get(address) == 32 for address in (0x110, 0x362)) and
          all(fingerprint[CAN.ECAN].get(address) == length for address, length in
              ((0x35, 32), (0xa0, 24), (0xea, 24), (0x175, 24), (0x1a0, 32), (0x1cf, 8))))
