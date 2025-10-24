# motion type: Go, Stop
# Joystick A
string motion

# movement type: Stepping, Viewing
# Depends on if any of the velocity vals are non-zero.
string movement

# linear velocity
# joystick Left Stick
float64 x_velocity
float64 y_velocity

# angular rate
# Joystick right stick
float64 rate

# viewing params
# joystick Triggers
float64 roll
float64 pitch
float64 yaw

# robot height
# joystick right
float64 z

# Step adjust
# joystick triggers
float64 faster
float64 slower
