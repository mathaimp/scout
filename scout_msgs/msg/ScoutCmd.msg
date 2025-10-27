# motion type: Go:True, Stop:False
# Joystick A
bool motion

# movement type: Stepping:True, Viewing:False
# Depends on if any of the velocity vals are non-zero.
bool movement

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
