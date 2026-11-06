cmake_minimum_required(VERSION 3.10)
project(scout_nav)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

# livox/imu (g) -> livox/imu_si (m/s^2) for RKO-LIO
add_executable(imu_converter src/imu_converter.cpp)
target_compile_features(imu_converter PRIVATE cxx_std_17)
target_link_libraries(imu_converter rclcpp::rclcpp ${sensor_msgs_TARGETS})
install(TARGETS imu_converter DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # no copyright headers, as in the other scout packages; Python is checked by ruff
  # (ruff.toml), whose style flake8 and pep257 contradict
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  set(ament_cmake_flake8_FOUND TRUE)
  set(ament_cmake_pep257_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
