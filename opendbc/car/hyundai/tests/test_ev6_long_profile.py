import unittest

from opendbc.car.hyundai.ev6_hda2 import EV6_HDA2_ADAS_FW, EV6_HDA2_LONG_PARAM, EV6_HDA2_STOCK_PARAM
from opendbc.car.hyundai.ev6_long_profile import EV6_CLOSER_STOPPED_GAP_M, ev6_closer_stopped_gap_m, is_wind_long
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR
from opendbc.car.hyundai.tests.test_ev6_hda2 import ev6_car_fw, ev6_fingerprint
from opendbc.car.structs import CarParams

SafetyModel = CarParams.SafetyModel
Ecu = CarParams.Ecu


def wind_car_fw():
  return ev6_car_fw() + [CarParams.CarFw(ecu=Ecu.adas, address=0x730, subAddress=0, fwVersion=EV6_HDA2_ADAS_FW)]


def wind_cp(alpha_long=True, is_release=False, car_fw=None, fingerprint=None):
  return CarInterface.get_params(CAR.KIA_EV6_2025, ev6_fingerprint() if fingerprint is None else fingerprint,
                                 wind_car_fw() if car_fw is None else car_fw, alpha_long, is_release, False)


class TestWindLongProfile(unittest.TestCase):
  def test_wind_long_selected_when_requested(self):
    cp = wind_cp(alpha_long=True, is_release=False)
    self.assertFalse(cp.dashcamOnly)
    self.assertTrue(cp.alphaLongitudinalAvailable)
    self.assertTrue(cp.openpilotLongitudinalControl)
    self.assertFalse(cp.pcmCruise)
    self.assertEqual(len(cp.safetyConfigs), 1)
    self.assertEqual(cp.safetyConfigs[0].safetyModel, SafetyModel.hyundaiCanfd)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, EV6_HDA2_LONG_PARAM)
    self.assertEqual(EV6_HDA2_LONG_PARAM, EV6_HDA2_STOCK_PARAM | 0x04)
    self.assertTrue(is_wind_long(cp))

  def test_wind_long_tuning_values(self):
    cp = wind_cp(alpha_long=True, is_release=False)
    self.assertTrue(cp.deprecated.startingState)
    self.assertAlmostEqual(cp.deprecated.startAccel, 1.0)
    self.assertAlmostEqual(cp.deprecated.vEgoStarting, 0.4)
    self.assertAlmostEqual(cp.deprecated.vEgoStopping, 0.3)
    self.assertAlmostEqual(cp.deprecated.stoppingDecelRate, 0.4)
    self.assertAlmostEqual(cp.longitudinalActuatorDelay, 0.35)

  def test_release_build_never_gets_wind_long(self):
    cp = wind_cp(alpha_long=True, is_release=True)
    self.assertFalse(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertTrue(cp.pcmCruise)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, EV6_HDA2_STOCK_PARAM)
    self.assertFalse(is_wind_long(cp))

  def test_long_not_requested_keeps_stock_profile(self):
    cp = wind_cp(alpha_long=False, is_release=False)
    self.assertFalse(cp.dashcamOnly)
    self.assertTrue(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertTrue(cp.pcmCruise)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, EV6_HDA2_STOCK_PARAM)
    self.assertAlmostEqual(cp.longitudinalActuatorDelay, 0.5)
    self.assertFalse(is_wind_long(cp))

  def test_missing_camera_fw_never_gets_long(self):
    cp = wind_cp(alpha_long=True, is_release=False, car_fw=[])
    self.assertTrue(cp.dashcamOnly)
    self.assertFalse(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, 0)  # noOutput

  def test_other_bus_topology_never_gets_long(self):
    fp = ev6_fingerprint()
    fp[1].pop(0xea)  # MDPS must be on the ECAN as on the identified car
    cp = wind_cp(alpha_long=True, is_release=False, fingerprint=fp)
    self.assertFalse(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertTrue(cp.dashcamOnly)

  def test_adas_ecu_still_silent_keeps_long_available(self):
    # 2026-12-20: a restart a few seconds after a Wind long drive fingerprinted with the ADAS ECU still silent (no 0x1A0).
    # Long replaces 0x1A0, so it stays available and selected, and upstream does not delete AlphaLongitudinalEnabled.
    fp = ev6_fingerprint()
    fp[1].pop(0x1a0)
    cp = wind_cp(alpha_long=True, is_release=False, fingerprint=fp)
    self.assertTrue(cp.alphaLongitudinalAvailable)
    self.assertTrue(cp.openpilotLongitudinalControl)
    self.assertFalse(cp.dashcamOnly)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, EV6_HDA2_LONG_PARAM)

  def test_adas_ecu_silent_stock_scc_is_dashcam(self):
    # Stock SCC needs the ECU's own 0x1A0: without it there is nothing to steer alongside, so no output at all.
    fp = ev6_fingerprint()
    fp[1].pop(0x1a0)
    cp = wind_cp(alpha_long=False, is_release=False, fingerprint=fp)
    self.assertTrue(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertTrue(cp.dashcamOnly)

  def test_missing_adas_firmware_never_gets_long(self):
    fw = [f for f in wind_car_fw() if f.ecu != Ecu.adas]
    cp = wind_cp(alpha_long=True, is_release=False, car_fw=fw)
    self.assertFalse(cp.alphaLongitudinalAvailable)
    self.assertFalse(cp.openpilotLongitudinalControl)
    self.assertFalse(is_wind_long(cp))

  def test_init_never_silences_adas_ecu_for_wind_long(self):
    sent = []
    cp = wind_cp(alpha_long=True, is_release=False)
    CarInterface.init(cp, lambda *args: [], lambda *args: sent.append(args))
    self.assertEqual(sent, [])

  def test_closer_stopped_gap_only_for_wind_long(self):
    self.assertEqual(ev6_closer_stopped_gap_m(wind_cp(alpha_long=True, is_release=False)), 1.5)
    self.assertEqual(EV6_CLOSER_STOPPED_GAP_M, 1.5)
    self.assertIsNone(ev6_closer_stopped_gap_m(wind_cp(alpha_long=False, is_release=False)))
    self.assertIsNone(ev6_closer_stopped_gap_m(wind_cp(alpha_long=True, is_release=True)))
    self.assertIsNone(ev6_closer_stopped_gap_m(wind_cp(alpha_long=True, is_release=False, car_fw=[])))


if __name__ == "__main__":
  unittest.main()
