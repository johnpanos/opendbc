#!/usr/bin/env python3
import unittest

from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.safety.tests.libsafety.libsafety_py import _build_libsafety

EV6_LONG_PARAM = 0x7895
EV6_STOCK_PARAM = 0x7891
# every TX message of the debug-only long word, with its bus and length
EV6_LONG_TX = [(0x110, 0, 32), (0x362, 0, 32), (0x1CF, 1, 8), (0xCB, 1, 24), (0x12A, 1, 16), (0x1E0, 1, 16), (0x1A0, 1, 32),
               (0x1BA, 1, 24), (0x1E5, 1, 16), (0x100, 0, 24), (0x500, 0, 16), (0x730, 1, 8), (0x160, 1, 16), (0x161, 1, 32),
               (0x162, 1, 32), (0x1EA, 1, 32), (0x200, 1, 8), (0x345, 1, 8), (0x38C, 1, 32), (0x1DA, 1, 32)]


class TestBuild(unittest.TestCase):
  def test_development_build(self):
    _build_libsafety(release=False)

  def test_release_build(self):
    _build_libsafety(release=True)

  def test_release_ev6_long_admits_no_tx(self):
    # the release library has its own state: the long word admits no message, while the stock word still works
    release = libsafety_py.ffi.dlopen(_build_libsafety(release=True))
    release.init_tests()
    release.set_safety_hooks(CarParams.SafetyModel.hyundaiCanfd, EV6_LONG_PARAM)
    release.set_controls_allowed(1)
    for addr, bus, length in EV6_LONG_TX:
      with self.subTest(addr=hex(addr), bus=bus):
        self.assertFalse(release.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, bytes(length))))

    release.set_safety_hooks(CarParams.SafetyModel.hyundaiCanfd, EV6_STOCK_PARAM)
    release.set_controls_allowed(1)
    self.assertTrue(release.safety_tx_hook(libsafety_py.make_CANPacket(0x1CF, 1, bytes([0, 0, 1, 0, 0, 0, 0, 0]))))


if __name__ == "__main__":
  unittest.main()
