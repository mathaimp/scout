// Scout ESP32 firmware: the 12 leg servos follow joint-angle goals from ROS 2 (micro-ROS over USB serial).
//
//   in  scout/joint_goal  std_msgs/Float32MultiArray  [T, 12 joint angles]: reach the angles in T seconds
//                         (rad, URDF convention, M01-M12 order: FL, FR, BL, BR x hip, upper leg, lower leg)
//   out scout/servo_us    std_msgs/UInt16MultiArray   commanded pulse widths at 10 Hz (dry-run check)
//
// Boots into the lie-down pose and holds it. There is no position feedback, so the first pulse moves the servos
// there at full speed: switch on with the robot lying down. Every servo moves from where it is to its goal over T,
// capped at kMaxSpeed: with a minimum-jerk profile for moves of kEaseMinS or longer (poses), linearly for shorter
// ones (streamed targets, which must not stop at every segment). If the micro-ROS agent is lost, the robot lies
// down over kLieDownS.

#include <Arduino.h>
#include <micro_ros_platformio.h>
#include <rcl/rcl.h>
#include <rclc/executor.h>
#include <rclc/rclc.h>
#include <rmw_microros/rmw_microros.h>
#include <std_msgs/msg/float32_multi_array.h>
#include <std_msgs/msg/u_int16_multi_array.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace
{
constexpr int kN = 12;
constexpr int kPins[kN] = {33, 32, 23, 19, 18, 5, 27, 14, 12, 4, 2, 15};
// servo angle (deg, 0-270 scale) at joint angle 0, and the joint -> servo direction (old fork's mapping)
constexpr float kHomeDeg[kN] = {135, 105, 96, 135, 165, 174, 135, 105, 96, 135, 165, 174};
constexpr float kSign[kN] = {-1, 1, -1, -1, -1, 1, -1, 1, -1, -1, -1, 1};
// joint limits (rad), as the MJCF: hip, upper leg, lower leg
constexpr float kLo[3] = {-1.04f, -1.5708f, -2.9f};
constexpr float kHi[3] = {1.04f, 2.59f, 1.5708f};
// boot and safe pose (scout_rl/docs/09_HARDWARE.md)
constexpr float kLie[kN] = {0, 1.5f, -2.8f, 0, 1.5f, -2.8f, 0, 1.5f, -2.8f, 0, 1.5f, -2.8f};

constexpr float kMinUs = 500.0f;  // DS3235: 500-2500 us across 0-270 deg
constexpr float kMaxUs = 2500.0f;
constexpr float kRangeDeg = 270.0f;
// float, not Arduino's double RAD_TO_DEG: the ESP32 FPU is single precision
constexpr float kDegPerRad = 57.29578f;
constexpr float kMaxSpeed = 1500.0f / kDegPerRad;  // rad/s on any joint, whatever T asks for
constexpr float kLieDownS = 4.0f;
constexpr float kEaseMinS = 0.1f;
// DS3235 accepts up to ~330 Hz; at 50 Hz slow moves step in 20 ms stairs near the servo deadband and jitter
constexpr int kPwmHz = 300;
constexpr int kServoPeriodMs = 3;  // a fresh target for every PWM frame
// LEDC hardware PWM, one fixed channel per servo, all set up once with the same frequency and resolution (the
// channels share timers). 16 bits: 0.05 us steps at 300 Hz.
constexpr int kPwmBits = 16;
constexpr float kTicksPerUs = (1u << kPwmBits) * kPwmHz * 1e-6f;

struct Goal
{
  float q[kN];
  float duration;  // s
};

portMUX_TYPE goal_lock = portMUX_INITIALIZER_UNLOCKED;
Goal pending_goal;
bool goal_pending = false;
volatile uint16_t servo_us[kN];

float clamp_joint(int i, float q)
{
  return std::min(std::max(q, kLo[i % 3]), kHi[i % 3]);
}

float to_us(int i, float q)
{
  const float deg = std::min(std::max(kHomeDeg[i] + kSign[i] * q * kDegPerRad, 0.0f), kRangeDeg);
  return kMinUs + (kMaxUs - kMinUs) * deg / kRangeDeg;
}

void write_servo(int i, float us)
{
  ledcWrite(i, static_cast<uint32_t>(std::lround(us * kTicksPerUs)));
  servo_us[i] = static_cast<uint16_t>(std::lround(us));
}

void set_goal(const float * q, float duration)
{
  portENTER_CRITICAL(&goal_lock);
  std::memcpy(pending_goal.q, q, sizeof(pending_goal.q));
  pending_goal.duration = duration;
  goal_pending = true;
  portEXIT_CRITICAL(&goal_lock);
}

// Owns the servos: interpolates towards the latest goal at a fixed rate, on its own core so micro-ROS
// (pings block while the agent is away) never stalls the motion.
void servo_task(void *)
{
  float cmd[kN];
  float start[kN];
  float goal[kN];
  std::memcpy(cmd, kLie, sizeof(cmd));
  std::memcpy(start, kLie, sizeof(start));
  std::memcpy(goal, kLie, sizeof(goal));
  float duration = 0.0f;
  uint32_t t0 = micros();
  const float max_step = kMaxSpeed * kServoPeriodMs * 1e-3f;
  TickType_t wake = xTaskGetTickCount();
  for (;;) {
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(kServoPeriodMs));
    Goal g;
    bool fresh = false;
    portENTER_CRITICAL(&goal_lock);
    if (goal_pending) {
      g = pending_goal;
      goal_pending = false;
      fresh = true;
    }
    portEXIT_CRITICAL(&goal_lock);
    if (fresh) {  // start the new segment from wherever the servos are now
      std::memcpy(start, cmd, sizeof(start));
      for (int i = 0; i < kN; ++i) {
        goal[i] = clamp_joint(i, g.q[i]);
      }
      duration = g.duration;
      t0 = micros();
    }
    const float t = duration > 0.0f ? std::min((micros() - t0) * 1e-6f / duration, 1.0f) : 1.0f;
    // minimum jerk: zero velocity and acceleration at both ends
    const float s = duration >= kEaseMinS ? t * t * t * (10.0f + t * (6.0f * t - 15.0f)) : t;
    for (int i = 0; i < kN; ++i) {
      const float target = start[i] + (goal[i] - start[i]) * s;
      cmd[i] += std::min(std::max(target - cmd[i], -max_step), max_step);
      write_servo(i, to_us(i, cmd[i]));
    }
  }
}

rcl_allocator_t allocator;
rclc_support_t support;
rcl_node_t node;
rcl_subscription_t goal_sub;
rcl_publisher_t us_pub;
rcl_timer_t us_timer;
rclc_executor_t executor;
std_msgs__msg__Float32MultiArray goal_msg;
float goal_buf[kN + 1];
std_msgs__msg__UInt16MultiArray us_msg;
uint16_t us_buf[kN];

enum class Agent { kWaiting, kAvailable, kConnected, kDisconnected };
Agent agent = Agent::kWaiting;

void on_goal(const void * msgin)
{
  const auto * m = static_cast<const std_msgs__msg__Float32MultiArray *>(msgin);
  if (m->data.size != kN + 1) {
    return;
  }
  for (size_t i = 0; i < m->data.size; ++i) {
    if (!std::isfinite(m->data.data[i])) {
      return;
    }
  }
  if (m->data.data[0] < 0.0f) {
    return;
  }
  set_goal(m->data.data + 1, m->data.data[0]);
}

void on_us_timer(rcl_timer_t *, int64_t)
{
  for (int i = 0; i < kN; ++i) {
    us_buf[i] = servo_us[i];
  }
  us_msg.data.size = kN;
  std::ignore = rcl_publish(&us_pub, &us_msg, nullptr);
}

bool create_entities()
{
  allocator = rcl_get_default_allocator();
  if (rclc_support_init(&support, 0, nullptr, &allocator) != RCL_RET_OK) {
    return false;
  }
  if (rclc_node_init_default(&node, "scout_esp32", "", &support) != RCL_RET_OK) {
    return false;
  }
  if (rclc_subscription_init_default(
      &goal_sub, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32MultiArray),
      "scout/joint_goal") != RCL_RET_OK)
  {
    return false;
  }
  if (rclc_publisher_init_best_effort(
      &us_pub, &node, ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, UInt16MultiArray),
      "scout/servo_us") != RCL_RET_OK)
  {
    return false;
  }
  if (rclc_timer_init_default2(&us_timer, &support, RCL_MS_TO_NS(100), on_us_timer, true) !=
    RCL_RET_OK)
  {
    return false;
  }
  executor = rclc_executor_get_zero_initialized_executor();
  if (rclc_executor_init(&executor, &support.context, 2, &allocator) != RCL_RET_OK) {
    return false;
  }
  return rclc_executor_add_subscription(&executor, &goal_sub, &goal_msg, &on_goal, ON_NEW_DATA) ==
         RCL_RET_OK &&
         rclc_executor_add_timer(&executor, &us_timer) == RCL_RET_OK;
}

void destroy_entities()
{
  rmw_context_t * rmw_context = rcl_context_get_rmw_context(&support.context);
  std::ignore = rmw_uros_set_context_entity_destroy_session_timeout(rmw_context, 0);
  std::ignore = rcl_subscription_fini(&goal_sub, &node);
  std::ignore = rcl_publisher_fini(&us_pub, &node);
  std::ignore = rcl_timer_fini(&us_timer);
  std::ignore = rclc_executor_fini(&executor);
  std::ignore = rcl_node_fini(&node);
  std::ignore = rclc_support_fini(&support);
}
}  // namespace

void setup()
{
  Serial.begin(115200);
  set_microros_serial_transports(Serial);

  goal_msg.data.data = goal_buf;
  goal_msg.data.capacity = kN + 1;
  goal_msg.data.size = 0;
  us_msg.data.data = us_buf;
  us_msg.data.capacity = kN;
  us_msg.data.size = 0;

  for (int i = 0; i < kN; ++i) {
    ledcSetup(i, kPwmHz, kPwmBits);
    ledcAttachPin(kPins[i], i);
    write_servo(i, to_us(i, kLie[i]));
  }
  // core 0: loop() and micro-ROS run on core 1
  xTaskCreatePinnedToCore(servo_task, "servos", 4096, nullptr, 2, nullptr, 0);
}

void loop()
{
  static uint32_t last_ping = 0;
  switch (agent) {
    case Agent::kWaiting:
      if (millis() - last_ping > 500) {
        last_ping = millis();
        if (rmw_uros_ping_agent(100, 1) == RMW_RET_OK) {
          agent = Agent::kAvailable;
        }
      }
      break;
    case Agent::kAvailable:
      if (create_entities()) {
        agent = Agent::kConnected;
      } else {
        destroy_entities();
        agent = Agent::kWaiting;
      }
      break;
    case Agent::kConnected:
      if (millis() - last_ping > 200) {
        last_ping = millis();
        if (rmw_uros_ping_agent(50, 2) != RMW_RET_OK) {
          agent = Agent::kDisconnected;
          break;
        }
      }
      std::ignore = rclc_executor_spin_some(&executor, RCL_MS_TO_NS(5));
      break;
    case Agent::kDisconnected:
      set_goal(kLie, kLieDownS);
      destroy_entities();
      agent = Agent::kWaiting;
      break;
  }
}
