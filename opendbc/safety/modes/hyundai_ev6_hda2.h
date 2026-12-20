#ifndef SAFETY_MODES_HYUNDAI_EV6_HDA2_H
#define SAFETY_MODES_HYUNDAI_EV6_HDA2_H

#include "opendbc/safety/declarations.h"
#include "opendbc/safety/modes/hyundai_common.h"

// 2025 Kia EV6 with HDA II (ccNC camera), stock SCC. openpilot steers with LKAS_ALT (0x110) while the
// stock radar keeps cruise. Safety param 0x7891: EV gas | LKA steer msg | LKA steer msg ALT |
// CANFD angle steering | EV6 model bank (bits 11-13). No longitudinal, no always-on lateral.

#define HYUNDAI_EV6_HDA2_STOCK_PARAM 0x7891U
#define HYUNDAI_EV6_HDA2_OWNER_TIMEOUT_US 300000U

static void hyundai_ev6_hda2_release(void) {
  // Drop ownership and rebase the angle limiter on the measured wheel angle, as the shared limiter does when inactive
  safety.hyundai_ev6_hda2_owned = false;
  safety.hyundai_ev6_hda2_counter_seen = false;
  safety.desired_angle_last = safety_clamp_int(safety.angle_meas.values[0], -3600, 3600);
}

static bool hyundai_ev6_hda2_permitted(void) {
  return safety.controls_allowed && safety.vehicle_moving && safety.hyundai_ev6_hda2_drive && !safety.hyundai_ev6_hda2_eps_fault &&
         !safety.brake_pressed && !safety.gas_pressed && !safety.relay_malfunction && !safety.safety_rx_checks_invalid;
}

static bool hyundai_ev6_hda2_owned_fresh(void) {
  return safety.hyundai_ev6_hda2_owned && hyundai_ev6_hda2_permitted() &&
         (safety_get_ts_elapsed(microsecond_timer_get(), safety.hyundai_ev6_hda2_accepted_ts) <= HYUNDAI_EV6_HDA2_OWNER_TIMEOUT_US);
}

static void hyundai_ev6_hda2_rx_hook(const CANPacket_t *msg, unsigned int pt_bus) {
  // ownership ends as soon as controls drop, even if openpilot sent nothing since
  if (!safety.controls_allowed && safety.hyundai_ev6_hda2_owned) {
    hyundai_ev6_hda2_release();
  }

  // gear: 5 is drive
  if (msg_matches(msg, 0x35U, pt_bus)) {
    safety.hyundai_ev6_hda2_drive = (msg->data[24] & 0x7U) == 5U;
  }

  // EPS-estimated angle (0.1 deg, signed) and the EPS angle-control fault bits
  if (msg_matches(msg, 0xeaU, pt_bus)) {
    update_sample(&safety.angle_meas, to_signed(GET_BYTES_LE(msg, 16, 2), 16));
    safety.hyundai_ev6_hda2_eps_fault = ((msg->data[18] >> 4U) & 0x7U) != 0U;
  }

  // vehicle speed: mean of the four wheel speeds, 0.03125 km/h per count
  if (msg_matches(msg, 0xa0U, pt_bus)) {
    const uint32_t fl = GET_BYTES_LE(msg, 8, 2) & 0x3FFFU;
    const uint32_t fr = GET_BYTES_LE(msg, 10, 2) & 0x3FFFU;
    const uint32_t rl = GET_BYTES_LE(msg, 12, 2) & 0x3FFFU;
    const uint32_t rr = GET_BYTES_LE(msg, 14, 2) & 0x3FFFU;
    const uint32_t speed_sum = fl + fr + rl + rr;
    const float speed_kph = (float)speed_sum * 0.25f * 0.03125f;
    UPDATE_VEHICLE_SPEED(speed_kph * KPH_TO_MS);
  }
}

static bool hyundai_ev6_hda2_steer_tx(const CANPacket_t *msg) {
  // LKAS_ALT: the only steering command. Must be an active 32-byte frame with a valid CRC, a counter that moved
  // forward, zero torque, no FCA/ESA enable, and a valid angle under the EV6 vehicle model.
  if (!hyundai_ev6_hda2_owned_fresh()) {
    // first frame of an ownership: rebase the angle limiter on the measured wheel angle
    hyundai_ev6_hda2_release();
  }

  // EV6 vehicle model: wheelbase 2.9 m, steer ratio 14.26, slip factor from the EV6 HDA II identity
  const AngleSteeringLimits HYUNDAI_EV6_HDA2_ANGLE_LIMITS = {
    .max_angle = 3600,  // 360 deg
    .angle_deg_to_can = 10.0f,
    .frequency = 100U,
  };
  const AngleSteeringParams HYUNDAI_EV6_HDA2_ANGLE_PARAMS = {
    .slip_factor = -0.0008898049378f,
    .steer_ratio = 14.26f,
    .wheelbase = 2.9f,
  };

  const bool permitted = hyundai_ev6_hda2_permitted();
  const unsigned int angle_active = ((unsigned int)msg->data[9] >> 4U) & 0x3U;
  // the TX whitelist already fixes the length at 32 bytes
  bool valid = permitted && (angle_active == 2U) &&
               (hyundai_common_canfd_compute_checksum(msg) == GET_BYTES_LE(msg, 0, 2));

  if (valid && safety.hyundai_ev6_hda2_counter_seen) {
    const uint8_t delta = (uint8_t)(msg->data[2] - safety.hyundai_ev6_hda2_counter);
    valid = (delta > 0U) && (delta <= 127U);
  }

  // checked on every well-formed frame so the angle limiter baseline follows the frame, not only accepted ones
  const int desired_angle = to_signed(((unsigned int)msg->data[11] << 6U) | ((unsigned int)msg->data[10] >> 2U), 14);
  const bool angle_violation = steer_angle_cmd_checks_vm(desired_angle, true, HYUNDAI_EV6_HDA2_ANGLE_LIMITS, HYUNDAI_EV6_HDA2_ANGLE_PARAMS);

  const unsigned int torque_bits = (((unsigned int)msg->data[6] & 0xFU) << 7U) | ((unsigned int)msg->data[5] >> 1U);
  const bool torque_present = (torque_bits != 1024U) || (((msg->data[6] >> 4U) & 0x3U) != 0U);
  const bool fca_esa_enabled = (msg->data[13] & 0x08U) != 0U;

  valid = valid && (msg->data[12] <= 250U) && !torque_present && !fca_esa_enabled && !angle_violation;

  if (valid) {
    // commit ownership only after every check passes
    safety.hyundai_ev6_hda2_owned = true;
    safety.hyundai_ev6_hda2_accepted_ts = microsecond_timer_get();
    safety.hyundai_ev6_hda2_counter_seen = true;
    safety.hyundai_ev6_hda2_counter = msg->data[2];
  }
  return valid;
}

static bool hyundai_ev6_hda2_cam_tx(const CANPacket_t *msg) {
  // CAM_0x362 suppresses the ADAS LFA while openpilot owns steering: allowed only during that ownership
  const bool owned = hyundai_ev6_hda2_permitted() && hyundai_ev6_hda2_owned_fresh();
  if (!owned) {
    hyundai_ev6_hda2_release();
  }
  return owned && (hyundai_common_canfd_compute_checksum(msg) == GET_BYTES_LE(msg, 0, 2));
}

static bool hyundai_ev6_hda2_tx(const CANPacket_t *msg) {
  return (msg->addr == 0x110U) ? hyundai_ev6_hda2_steer_tx(msg) : hyundai_ev6_hda2_cam_tx(msg);
}

static bool hyundai_ev6_hda2_fwd_hook(int bus_num, int addr) {
  // while openpilot owns steering, the camera's own LKAS_ALT and CAM_0x362 are not forwarded to the car
  return safety_setup.hyundai_ev6_hda2_stock && (bus_num == 2) && ((addr == 0x110) || (addr == 0x362)) && hyundai_ev6_hda2_owned_fresh();
}

static safety_config hyundai_ev6_hda2_init(void) {
  safety.hyundai_ev6_hda2_drive = false;
  safety.hyundai_ev6_hda2_eps_fault = false;
  safety.hyundai_ev6_hda2_owned = false;
  safety.hyundai_ev6_hda2_counter_seen = false;
  safety.hyundai_ev6_hda2_counter = 0U;
  safety.hyundai_ev6_hda2_accepted_ts = 0U;

  static const CanMsg HYUNDAI_EV6_HDA2_TX_MSGS[] = {
    {0x110, 0, 32, .check_relay = true, .disable_static_blocking = true},  // LKAS_ALT, angle command
    {0x362, 0, 32, .check_relay = true, .disable_static_blocking = true},  // CAM_0x362, LFA suppression while owned
    {0x1CF, 1, 8, .check_relay = false},                                   // CRUISE_BUTTON
  };

  static const RxCheck HYUNDAI_EV6_HDA2_RX_CHECKS[] = {
    {.msg = {{0x35, 1, 32, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0x175, 1, 24, 50U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0xa0, 1, 24, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0xea, 1, 24, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0x1cf, 1, 8, 50U, .ignore_checksum = true, .max_counter = 0xfU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0x1a0, 1, 32, 50U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
  };

  return BUILD_SAFETY_CFG(HYUNDAI_EV6_HDA2_RX_CHECKS, HYUNDAI_EV6_HDA2_TX_MSGS);
}

#endif  // SAFETY_MODES_HYUNDAI_EV6_HDA2_H
