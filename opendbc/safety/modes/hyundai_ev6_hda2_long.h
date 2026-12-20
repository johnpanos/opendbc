#ifndef SAFETY_MODES_HYUNDAI_EV6_HDA2_LONG_H
#define SAFETY_MODES_HYUNDAI_EV6_HDA2_LONG_H

#include "opendbc/safety/declarations.h"
#include "opendbc/safety/modes/hyundai_common.h"
#include "opendbc/safety/modes/hyundai_ev6_hda2.h"

// 2025 Kia EV6 with HDA II (ccNC camera), openpilot longitudinal ("Wind"). Safety param 0x7895 = 0x7891 | LONG.
// Debug builds only: a release build admits no TX for this param. openpilot steers with CAN 0xCB (LFA_ALT), the
// ADAS ECU's status is 0x12A, and accel goes out on 0x1A0. The camera's LKAS_ALT (0x110) stays blocked.
// Gas does not withdraw steering; brake does. There is no always-on lateral (AOL) permission channel.

#define HYUNDAI_EV6_HDA2_LONG_PARAM 0x7895U
#define HYUNDAI_EV6_HDA2_LONG_BTN_NONE 0U

// one static ADAS frame: the body after the CRC and counter, from data[3]
typedef struct {
  uint32_t addr;
  uint8_t body_len;
  const uint8_t *body;
} Ev6LongBody;

static bool hyundai_ev6_hda2_long_permitted(void) {
  // gas does not withdraw steering in this mode, brake does
  return safety.controls_allowed && safety.vehicle_moving && safety.hyundai_ev6_hda2_drive && !safety.hyundai_ev6_hda2_eps_fault &&
         !safety.brake_pressed && !safety.safety_rx_checks_invalid;
}

static bool hyundai_ev6_hda2_long_owned_fresh(void) {
  return safety.hyundai_ev6_hda2_long_owned && hyundai_ev6_hda2_long_permitted() &&
         (safety_get_ts_elapsed(microsecond_timer_get(), safety.hyundai_ev6_hda2_long_accepted_ts) <= HYUNDAI_EV6_HDA2_OWNER_TIMEOUT_US);
}

static void hyundai_ev6_hda2_long_rx_hook(const CANPacket_t *msg, unsigned int pt_bus) {
  // ownership ends as soon as controls drop, even if openpilot sent nothing since
  if (!safety.controls_allowed) {
    safety.hyundai_ev6_hda2_long_owned = false;
  }

  // gear, EPS angle and fault, wheel speed: the same signals as the stock-SCC mode
  hyundai_ev6_hda2_rx_hook(msg, pt_bus);
}

static void hyundai_ev6_hda2_long_buttons_check(const uint8_t cruise_button, const bool main_button, const bool normal_main_button) {
  // SP's WITHDRAW policy: any main button, or a cancel press, drops controls until a clean sample
  const bool any_main = main_button || normal_main_button;
  const bool was_allowed = safety.controls_allowed;

  if (any_main || (cruise_button == HYUNDAI_BTN_CANCEL) || safety.hyundai_ev6_hda2_long_rearm_blocked) {
    exit_controls();
    safety.cruise_button_prev = HYUNDAI_EV6_HDA2_LONG_BTN_NONE;
    safety.hyundai_ev6_hda2_long_rearm_blocked = any_main || (cruise_button != HYUNDAI_EV6_HDA2_LONG_BTN_NONE);
  } else {
    // SET or RESUME enter controls on their falling edge
    const bool set = (cruise_button != HYUNDAI_BTN_SET) && (safety.cruise_button_prev == HYUNDAI_BTN_SET);
    const bool res = (cruise_button != HYUNDAI_BTN_RESUME) && (safety.cruise_button_prev == HYUNDAI_BTN_RESUME);
    if (set || res) {
      enter_controls();
    }
    safety.cruise_button_prev = cruise_button;
  }

  // a fresh enable starts the inactive-accel count over
  if (!was_allowed && safety.controls_allowed) {
    safety.hyundai_ev6_hda2_long_inactive_accel = 0U;
  }
}

static bool hyundai_ev6_hda2_long_crc_ok(const CANPacket_t *msg) {
  // the CRC xor-out is per length for the 16 and 8 byte frames; 24 and 32 byte frames are covered by the compute
  uint32_t xor_out = 0U;
  if (GET_LEN(msg) == 16U) {
    xor_out = 0x041DU;
  } else if (GET_LEN(msg) == 8U) {
    xor_out = 0x5F29U;
  } else {
    // 24 and 32 byte frames carry their xor-out in the compute
  }
  return GET_BYTES_LE(msg, 0, 2) == (hyundai_common_canfd_compute_checksum(msg) ^ xor_out);
}

static bool hyundai_ev6_hda2_long_button_ok(const CANPacket_t *msg) {
  const uint8_t button = msg->data[2] & 0x7U;
  // cancel is refused: this mode never sets cruise_engaged_prev, which SP's CANCEL rule needs (see the report)
  return (button == HYUNDAI_BTN_RESUME) && safety.controls_allowed;
}

static bool hyundai_ev6_hda2_long_steer_ok(const CANPacket_t *msg) {
  // the EV6 model of the stock-SCC mode, with the 0.1 deg CAN angle
  const AngleSteeringLimits limits = {
    .max_angle = 3600,  // 360 deg
    .angle_deg_to_can = 10.0f,
    .frequency = 100U,
  };
  const AngleSteeringParams params = {
    .slip_factor = -0.0008898049378f,
    .steer_ratio = 14.26f,
    .wheelbase = 2.9f,
  };

  // CAN 0xCB, LFA_ALT: active is 2, inactive is 1 with zero gain; the bytes the ADAS ECU leaves zero must stay zero
  const unsigned int angle_active = ((unsigned int)msg->data[3] >> 4U) & 0xFU;
  const bool steer_req = angle_active == 2U;
  const bool shape_ok = ((angle_active == 1U) || steer_req) && (msg->data[6] <= 250U) && (steer_req || (msg->data[6] == 0U)) &&
                        ((msg->data[3] & 0xFU) == 0U) && ((msg->data[7] & 0x3U) == 0U) && (msg->data[8] == 0U);
  const int desired_angle = to_signed((((unsigned int)msg->data[5] & 0x3FU) << 8U) | (unsigned int)msg->data[4], 14);

  // a frame outside an ownership is judged from the measured wheel angle, as the stock-SCC mode does
  if (!hyundai_ev6_hda2_long_owned_fresh()) {
    safety.desired_angle_last = safety_clamp_int(safety.angle_meas.values[0], -limits.max_angle, limits.max_angle);
  }

  // judged only on a well-formed frame, and the limiter baseline follows every such frame, as in the stock-SCC mode
  const bool angle_ok = shape_ok && !steer_angle_cmd_checks_vm(desired_angle, steer_req, limits, params);
  return angle_ok && (!steer_req || hyundai_ev6_hda2_long_permitted());
}

static bool hyundai_ev6_hda2_long_lfa_ok(const CANPacket_t *msg) {
  // 0x12A is status only: standby (0x40) or active (0x80), or lanes recognised (0x18) only with active. Byte 11 is 1.
  const bool state_ok = ((msg->data[3] == 0U) && ((msg->data[4] == 0x40U) || (msg->data[4] == 0x80U))) ||
                        ((msg->data[3] == 0x18U) && (msg->data[4] == 0x80U));
  bool zeros_ok = true;
  for (unsigned int i = 5U; i < 16U; i++) {
    const uint8_t expected = (i == 11U) ? 0x04U : 0U;
    zeros_ok = zeros_ok && (msg->data[i] == expected);
  }
  return state_ok && zeros_ok;
}

static int hyundai_ev6_hda2_long_accel_raw(const CANPacket_t *msg) {
  return from_offset(GET_BYTES_LE(msg, 16, 2) & 0x7FFU, 1023);
}

static int hyundai_ev6_hda2_long_accel_val(const CANPacket_t *msg) {
  return from_offset(GET_BYTES_LE(msg, 17, 2) >> 4, 1023);
}

static bool hyundai_ev6_hda2_long_accel_ok(const CANPacket_t *msg) {
  // this mode's own envelope, +-3.5 m/s2; HYUNDAI_LONG_LIMITS stays the upstream value
  const LongitudinalLimits limits = {
    .max_accel = 350,   // 1/100 m/s2
    .min_accel = -350,  // 1/100 m/s2
  };
  return !longitudinal_accel_checks(hyundai_ev6_hda2_long_accel_raw(msg), limits) &&
         !longitudinal_accel_checks(hyundai_ev6_hda2_long_accel_val(msg), limits);
}

static bool hyundai_ev6_hda2_long_acan_ok(const CANPacket_t *msg) {
  bool ok = true;
  if (msg->addr == 0x100U) {
    // radar-facing ACAN: fixed bytes, with the motion fields free and byte 20 0x00 or 0xA0 (radar engaged)
    static const uint8_t EV6_FIXED[24] = {
      0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
      0xFFU, 0x1FU, 0U, 0U, 0x55U, 0xFFU, 0xFFU, 0U, 0U, 0U, 0U, 0U,
    };
    for (unsigned int i = 3U; i < 24U; i++) {
      const bool motion = ((i >= 4U) && (i <= 9U)) || (i == 14U) || (i == 15U);
      const bool byte_ok = (i == 20U) ? ((msg->data[i] == 0U) || (msg->data[i] == 0xA0U)) : (motion || (msg->data[i] == EV6_FIXED[i]));
      ok = ok && byte_ok;
    }
  } else {
    // 0x500: byte 3 is the vehicle speed, everything else is zero
    for (unsigned int i = 4U; i < 16U; i++) {
      ok = ok && (msg->data[i] == 0U);
    }
  }
  return ok;
}

static bool hyundai_ev6_hda2_long_body_ok(const CANPacket_t *msg) {
  static const uint8_t WIND_1E0[13] = {
    0x02U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U,
  };
  static const uint8_t WIND_345[5] = {
    0x15U, 0x00U, 0x56U, 0x00U, 0x00U,
  };
  static const uint8_t WIND_38C[29] = {
    0xF7U, 0x9FU, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
  };
  static const uint8_t WIND_160[13] = {
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0xFFU, 0xFCU, 0x01U, 0x00U, 0xA8U, 0x00U, 0x10U,
    0x00U,
  };
  static const uint8_t WIND_1EA[29] = {
    0x08U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0xFFU, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x0FU, 0x0FU, 0x00U,
  };
  static const uint8_t WIND_200[5] = {
    0x0CU, 0x40U, 0x1AU, 0x00U, 0x00U,
  };
  static const uint8_t WIND_1DA[29] = {
    0x22U, 0x00U, 0x31U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
    0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
  };

  static const Ev6LongBody BODIES[] = {
    {0x1E0, sizeof(WIND_1E0), WIND_1E0},
    {0x345, sizeof(WIND_345), WIND_345},
    {0x38C, sizeof(WIND_38C), WIND_38C},
    {0x160, sizeof(WIND_160), WIND_160},
    {0x1EA, sizeof(WIND_1EA), WIND_1EA},
    {0x200, sizeof(WIND_200), WIND_200},
    {0x1DA, sizeof(WIND_1DA), WIND_1DA},
  };

  bool ok = true;
  for (unsigned int k = 0U; k < (sizeof(BODIES) / sizeof(BODIES[0])); k++) {
    if (msg->addr == BODIES[k].addr) {
      for (unsigned int i = 0U; i < BODIES[k].body_len; i++) {
        ok = ok && (msg->data[i + 3U] == BODIES[k].body[i]);
      }
    }
  }
  return ok;
}

static bool hyundai_ev6_hda2_long_frame_ok(const CANPacket_t *msg) {
  bool ok;
  if (msg->addr == 0xCBU) {
    ok = hyundai_ev6_hda2_long_steer_ok(msg);
  } else if (msg->addr == 0x362U) {
    // CAM_0x362 suppresses the ADAS LFA only while openpilot owns steering
    ok = hyundai_ev6_hda2_long_owned_fresh();
  } else if (msg->addr == 0x12AU) {
    ok = hyundai_ev6_hda2_long_lfa_ok(msg);
  } else if (msg->addr == 0x1A0U) {
    ok = hyundai_ev6_hda2_long_accel_ok(msg);
  } else if ((msg->addr == 0x100U) || (msg->addr == 0x500U)) {
    ok = hyundai_ev6_hda2_long_acan_ok(msg);
  } else {
    // static ADAS bodies; the live frames (0x161, 0x162, 0x1E5, 0x1BA) pass on their checksum alone
    ok = hyundai_ev6_hda2_long_body_ok(msg);
  }
  return ok;
}

static void hyundai_ev6_hda2_long_track(const CANPacket_t *msg) {
  // only frames that were sent update ownership and the inactive-accel count
  if ((msg->addr == 0xCBU) && (((msg->data[3] >> 4U) & 0xFU) == 2U)) {
    safety.hyundai_ev6_hda2_long_owned = true;
    safety.hyundai_ev6_hda2_long_accepted_ts = microsecond_timer_get();
  }

  if (msg->addr == 0x1A0U) {
    // no accel and no cruise mode: 10 in a row turns controls off
    const bool inactive = (((msg->data[8] >> 4U) & 0x7U) == 0U) && (hyundai_ev6_hda2_long_accel_raw(msg) == 0) &&
                          (hyundai_ev6_hda2_long_accel_val(msg) == 0);
    safety.hyundai_ev6_hda2_long_inactive_accel = inactive ? safety_min_uint8(safety.hyundai_ev6_hda2_long_inactive_accel + 1U, 10U) : 0U;
    if (safety.hyundai_ev6_hda2_long_inactive_accel >= 10U) {
      exit_controls();
    }
  }
}

static bool hyundai_ev6_hda2_long_tx(const CANPacket_t *msg) {
  // LKAS_ALT (0x110) is never sent in this mode. Every frame is refused while the RX checks are invalid.
  bool tx = !safety.safety_rx_checks_invalid && (msg->addr != 0x110U);
  if (msg->addr == 0x730U) {
    // UDS: only tester present on the ADAS ECU
    tx = tx && (GET_BYTES_64_LE(msg, 0, 8) == 0x0000000000803E02ULL);
  } else if (msg->addr == 0x1CFU) {
    tx = tx && hyundai_ev6_hda2_long_button_ok(msg);
  } else {
    tx = tx && hyundai_ev6_hda2_long_crc_ok(msg) && hyundai_ev6_hda2_long_frame_ok(msg);
  }

  if (tx) {
    hyundai_ev6_hda2_long_track(msg);
  }
  return tx;
}

static bool hyundai_ev6_hda2_long_fwd_hook(int bus_num, int addr) {
  // the camera's LKAS_ALT and CAM_0x362 do not reach the car while openpilot may steer; the radar tracks never reach the camera
  const bool cam_blocked = (bus_num == 2) && ((addr == 0x110) || (addr == 0x362)) && hyundai_ev6_hda2_long_permitted();
  const bool radar_blocked = (bus_num == 0) && (addr >= 0x3A5) && (addr <= 0x3C4);
  return safety_setup.hyundai_ev6_hda2_long && (cam_blocked || radar_blocked);
}

static safety_config hyundai_ev6_hda2_long_init(void) {
  safety.hyundai_ev6_hda2_drive = false;
  safety.hyundai_ev6_hda2_eps_fault = false;
  safety.hyundai_ev6_hda2_long_owned = false;
  safety.hyundai_ev6_hda2_long_accepted_ts = 0U;
  safety.hyundai_ev6_hda2_long_rearm_blocked = false;
  safety.hyundai_ev6_hda2_long_inactive_accel = 0U;
  safety.cruise_button_prev = HYUNDAI_EV6_HDA2_LONG_BTN_NONE;

#ifdef ALLOW_DEBUG
  static const RxCheck HYUNDAI_EV6_HDA2_LONG_RX_CHECKS[] = {
    {.msg = {{0x35, 1, 32, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0x175, 1, 24, 50U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0xa0, 1, 24, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0xea, 1, 24, 100U, .max_counter = 0xffU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{0x1cf, 1, 8, 50U, .ignore_checksum = true, .max_counter = 0xfU, .ignore_quality_flag = true}, { 0 }, { 0 }}},
  };

  static const CanMsg HYUNDAI_EV6_HDA2_LONG_TX_MSGS[] = {
    {0x110, 0, 32, .check_relay = true, .disable_static_blocking = true},  // LKAS_ALT, always refused in this mode
    {0x362, 0, 32, .check_relay = true, .disable_static_blocking = true},  // CAM_0x362, while owned
    {0x1CF, 1, 8, .check_relay = false},                                   // CRUISE_BUTTON
    {0xCB, 1, 24, .check_relay = true},                                    // LFA_ALT, the angle command
    {0x12A, 1, 16, .check_relay = true},                                   // LFA status
    {0x1E0, 1, 16, .check_relay = true},
    {0x1A0, 1, 32, .check_relay = true},                                   // SCC_CONTROL, accel
    {0x1BA, 1, 24, .check_relay = true},
    {0x1E5, 1, 16, .check_relay = true},
    {0x100, 0, 24, .check_relay = true},                                   // ACAN motion
    {0x500, 0, 16, .check_relay = true},                                   // ACAN speed
    {0x730, 1, 8, .check_relay = false},                                   // tester present for the ADAS ECU
    {0x160, 1, 16, .check_relay = true},
    {0x161, 1, 32, .check_relay = true},
    {0x162, 1, 32, .check_relay = true},
    {0x1EA, 1, 32, .check_relay = true},
    {0x200, 1, 8, .check_relay = true},
    {0x345, 1, 8, .check_relay = true},
    {0x38C, 1, 32, .check_relay = true},
    {0x1DA, 1, 32, .check_relay = true},
  };

  return BUILD_SAFETY_CFG(HYUNDAI_EV6_HDA2_LONG_RX_CHECKS, HYUNDAI_EV6_HDA2_LONG_TX_MSGS);
#else
  // longitudinal is debug-only: a release build admits no message for this param
  safety_config ret = {.rx_checks = NULL, .rx_checks_len = 0, .tx_msgs = NULL, .tx_msgs_len = 0, .disable_forwarding = false};
  return ret;
#endif
}

#endif  // SAFETY_MODES_HYUNDAI_EV6_HDA2_LONG_H
