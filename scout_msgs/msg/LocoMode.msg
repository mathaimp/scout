# Locomotion mode: requests (teleop -> loco_node, /loco/mode_request) and
# status (loco_node -> /loco/status).
uint8 STANDBY=0    # holding the stand pose, policy off
uint8 WALK=1       # policy running (zero command = standing on the policy)
uint8 ESTOP=2      # targets frozen; leave only by requesting STANDBY
uint8 STOPPING=3   # status only: WALK -> STANDBY, waiting for the gait to settle
uint8 KEEP=255     # request only: keep the mode, just apply heading_hold

uint8 mode
bool heading_hold
string detail      # status only: why (e.g. "fallen", "imu timeout")
