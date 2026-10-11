# Joint-target stream for one control period (loco_node -> servos).
# Row i is the target for time header.stamp + (i + 1) * dt; play the rows
# out in order (interpolating is fine). The same message drives Gazebo
# (via gazebo_streamer) and, later, the ESP32 servo link.
std_msgs/Header header   # stamp = start of the period these rows cover
float64 dt               # spacing between rows (s); 0.002 = 500 Hz
string[] joint_names     # column order (12)
uint32 rows              # number of rows (10 per 20 ms period)
float64[] targets        # rad, row-major: rows x len(joint_names)
