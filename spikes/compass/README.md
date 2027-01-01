# The IMU's compass: taking out the robot's own magnets

Servos and speaker carry magnets. Their field turns with the robot, so it can be told from the earth's by
turning the robot in the hand and then be subtracted (`picrawler_sensor_settings.imu.mag_offset_ut`).
Measure again whenever the IMU or a servo next to it moves.

1. Robot sitting, IMU fixed. Copy `record.py` to the robot's `/tmp` and run it as root with `PYTHONPATH=.`
   in `/opt/picrawler/src` for 120 s, output to `turn.log`.
2. Hold level; camera to the floor; level; right side down; level; then turn once slowly in a circle, all
   at one spot, away from radiators and laptops. The two tilts also show `mount_yaw_deg`: with the right
   value, camera to the floor is pitch > 0 and right side down is roll > 0.
3. `uvx --with numpy python fit_offset.py turn.log --mount M --offset X Y Z` with the values set meanwhile.

2027-01-01: at the first place 193-198 uT (dip 8 deg), at the second 67-87 uT. Offset there
[40.2, -36.1, -8.8]; left over 44.3 uT, dip 75.8 deg, unexplained 1.8 uT; north within 3 deg (median) and
9 deg (95 %) over a full turn. Not yet measured: whether it holds after a restart and while standing.
