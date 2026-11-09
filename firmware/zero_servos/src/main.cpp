// Assembly zero: every joint at 0 rad (legs straight), held for as long as the ESP32 is on.
// Mount the horns with the legs in this pose.

#include <Arduino.h>
#include <ESP32Servo.h>

#include <cmath>

// DS3235 (270 deg): 500-2500 us across 0-270 deg
constexpr float kMinUs = 500.0f;
constexpr float kMaxUs = 2500.0f;
constexpr float kRangeDeg = 270.0f;

struct Joint
{
  const char * name;
  int pin;
  float deg;  // servo angle at joint angle 0, on the 0-270 deg scale
};

// M01-M12 order; angles from the old firmware's home_angles, pins from its Arduino sketch
constexpr Joint kJoints[12] = {
  {"FL shoulder", 33, 135.0f}, {"FL elbow", 32, 105.0f}, {"FL wrist", 23, 96.0f},
  {"FR shoulder", 19, 135.0f}, {"FR elbow", 18, 165.0f}, {"FR wrist", 5, 174.0f},
  {"BL shoulder", 27, 135.0f}, {"BL elbow", 14, 105.0f}, {"BL wrist", 12, 96.0f},
  {"BR shoulder", 4, 135.0f}, {"BR elbow", 2, 165.0f}, {"BR wrist", 15, 174.0f},
};

Servo servos[12];

int to_us(float deg)
{
  return static_cast<int>(std::lround(kMinUs + (kMaxUs - kMinUs) * deg / kRangeDeg));
}

void setup()
{
  Serial.begin(115200);
  for (int i = 0; i < 12; ++i) {
    const Joint & j = kJoints[i];
    const int us = to_us(j.deg);
    servos[i].setPeriodHertz(50);
    servos[i].attach(j.pin, static_cast<int>(kMinUs), static_cast<int>(kMaxUs));
    // after attach(), which resets it: the default 10 bits round pulses to 19.5 us (2.6 deg) at 50 Hz
    servos[i].setTimerWidth(16);
    servos[i].writeMicroseconds(us);
    Serial.printf("%-12s pin %2d  %6.1f deg  %4d us\n", j.name, j.pin, j.deg, us);
  }
}

void loop()
{
  delay(1000);
}
