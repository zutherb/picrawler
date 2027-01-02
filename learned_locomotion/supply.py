"""What the servos take from their 5 V, so that short peaks show: they make the Pi's supply dip, not the mean.

A servo switches its supply on and off (duty: how far its error drives it, 1 = fully on); the motor's current is
what the duty leaves over after the voltage the turning motor makes itself, and the supply sees it only while
switched on: amps = STALL_A * duty * (duty - speed / no-load speed). Added: what the gears take just to turn.
A servo that starts with a large error takes the full STALL_A until it is at speed. Capacitors of a few hundred
uF smooth over SMOOTH_S. STALL_A is from shops (hardware/compute_board/README.md), the friction from the robot's
battery voltage in the air; nothing of it is measured at a servo: compare gaits with it, do not plan fuses.
"""
import numpy as np

VOLTS = 5.0
STALL_A = 1.0                # per servo at 5 V, 0.85 to 1.1
TURNING_A = 0.09             # per rad/s: 0.46 W at 5 V, the middle of what simulate_power.py finds
SMOOTH_S = 0.005


def amps(push, force, speed, no_load):
    """Amperes of all servos together. push: torque the error asks for (Nm), force: the largest (Nm), speed and no_load in rad/s."""
    force, no_load = np.asarray(force), np.asarray(no_load)
    duty = np.minimum(np.abs(push) / force, 1.0)
    motor = np.clip(duty - np.sign(push) * speed / no_load, 0.0, 1.0)
    return float(np.sum(STALL_A * duty * motor + TURNING_A * np.minimum(np.abs(speed), no_load)))


def smoothed(before, now, dt):
    return before + (now - before) * min(1.0, dt / SMOOTH_S)
