// IMU check: reads the BNO055 (NDOF fusion mode) on I2C and prints it over serial at 50 Hz.
//   euler   heading, roll, pitch (deg)          quat  w x y z
//   gyro    rad/s, sensor frame                 accel / grav  m/s^2, sensor frame
//   cal     sys gyro accel mag, 0 (none) .. 3 (fully calibrated)

#include <Adafruit_BNO055.h>
#include <Arduino.h>
#include <Wire.h>

namespace
{
constexpr int kSda = 21;
constexpr int kScl = 22;
constexpr uint8_t kAddress = 0x28;  // ADR pin low; 0x29 if it is pulled high
constexpr uint32_t kPeriodMs = 20;

Adafruit_BNO055 bno(55, kAddress, &Wire);
}  // namespace

void setup()
{
  Serial.begin(115200);
  delay(500);
  Wire.begin(kSda, kScl);
  if (!bno.begin()) {
    Serial.printf("no BNO055 at 0x%02X on SDA %d / SCL %d: check wiring, power and the address\n",
      kAddress, kSda, kScl);
    while (true) {
      delay(1000);
    }
  }
  bno.setExtCrystalUse(true);
  Serial.println("BNO055 found; move the robot to see the values change");
}

void loop()
{
  static uint32_t last = 0;
  if (millis() - last < kPeriodMs) {
    return;
  }
  last = millis();

  const imu::Vector<3> euler = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
  const imu::Quaternion q = bno.getQuat();
  const imu::Vector<3> gyro_dps = bno.getVector(Adafruit_BNO055::VECTOR_GYROSCOPE);  // deg/s
  const imu::Vector<3> accel = bno.getVector(Adafruit_BNO055::VECTOR_ACCELEROMETER);
  const imu::Vector<3> grav = bno.getVector(Adafruit_BNO055::VECTOR_GRAVITY);
  uint8_t sys = 0;
  uint8_t gyro_cal = 0;
  uint8_t accel_cal = 0;
  uint8_t mag_cal = 0;
  bno.getCalibration(&sys, &gyro_cal, &accel_cal, &mag_cal);

  Serial.printf(
    "euler %7.1f %6.1f %6.1f | quat %+.3f %+.3f %+.3f %+.3f | gyro %+6.2f %+6.2f %+6.2f | "
    "accel %+6.2f %+6.2f %+6.2f | grav %+6.2f %+6.2f %+6.2f | cal %u %u %u %u\n",
    euler.x(), euler.y(), euler.z(), q.w(), q.x(), q.y(), q.z(), gyro_dps.x() * DEG_TO_RAD,
    gyro_dps.y() * DEG_TO_RAD, gyro_dps.z() * DEG_TO_RAD, accel.x(), accel.y(), accel.z(), grav.x(),
    grav.y(), grav.z(), sys, gyro_cal, accel_cal, mag_cal);
}
