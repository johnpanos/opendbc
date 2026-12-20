import unittest

from opendbc.car.hyundai.ev6_long_lead import ABSENT, WindRadarLead


class TestWindRadarLead(unittest.TestCase):
  def test_no_source_is_absent(self):
    self.assertEqual(WindRadarLead().current(), ABSENT)

  def test_valid_radar_lead_is_visible_and_clamped(self):
    lead = WindRadarLead()
    lead.set_radar(True, 42.0, -1.5)
    self.assertTrue(lead.current().visible)
    self.assertEqual((lead.current().distance, lead.current().relative_speed), (42.0, -1.5))
    lead.set_radar(True, 500.0, 50.0)
    self.assertEqual((lead.current().distance, lead.current().relative_speed), (204.7, 34.7))

  def test_invalid_or_stale_radar_is_absent(self):
    lead = WindRadarLead()
    for valid, distance in ((False, 42.0), (True, 0.05), (True, float('nan'))):
      lead.set_radar(valid, distance, 0.0)
      self.assertEqual(lead.current(), ABSENT)


if __name__ == "__main__":
  unittest.main()
