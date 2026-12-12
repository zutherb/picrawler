# Robot HAT only. The Fusion HAT+ has a ZERO button for this: press it twice
# and every PWM channel goes to 1500 us (servo centre).
from robot_hat import Servo
from robot_hat.utils import reset_mcu
from time import sleep

reset_mcu()
sleep(0.2)


if __name__ == '__main__':
    for i in range(12):
        print(f"Servo {i} set to zero")
        Servo(i).angle(10)
        sleep(0.1)
        Servo(i).angle(0)
        sleep(0.1)
    while True:
        sleep(1)