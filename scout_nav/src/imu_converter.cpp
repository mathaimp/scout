// Republish an IMU with its linear acceleration scaled, e.g. the Livox IMU from g to
// m/s^2. The Livox driver (and livox_gz_sim) report acceleration in g; RKO-LIO expects
// m/s^2 (REP 145). Everything else in the message passes through unchanged.
//
//   ros2 run scout_nav imu_converter --ros-args -p input:=livox/imu -p output:=livox/imu_si

#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"

namespace
{
constexpr double kStandardGravity = 9.80665;  // m/s^2 per g
}  // namespace

class ImuConverter : public rclcpp::Node
{
public:
  ImuConverter()
  : Node("imu_converter")
  {
    const auto input = declare_parameter<std::string>("input", "livox/imu");
    const auto output = declare_parameter<std::string>("output", "livox/imu_si");
    scale_ = declare_parameter<double>("accel_scale", kStandardGravity);
    // as the Livox publisher: reliable, deep enough for 200 Hz bursts
    const auto qos = rclcpp::QoS(50).reliable();
    pub_ = create_publisher<sensor_msgs::msg::Imu>(output, qos);
    sub_ = create_subscription<sensor_msgs::msg::Imu>(
      input, qos, [this](sensor_msgs::msg::Imu::UniquePtr msg) {on_imu(std::move(msg));});
  }

private:
  void on_imu(sensor_msgs::msg::Imu::UniquePtr msg)
  {
    auto & a = msg->linear_acceleration;
    a.x *= scale_;
    a.y *= scale_;
    a.z *= scale_;
    auto & c = msg->linear_acceleration_covariance;
    if (c[0] >= 0.0) {  // -1 marks "no estimate"
      for (auto & v : c) {
        v *= scale_ * scale_;
      }
    }
    pub_->publish(std::move(msg));
  }

  double scale_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ImuConverter>());
  rclcpp::shutdown();
  return 0;
}
