# Wiring: Robot HAT V4 and Fusion HAT+

The robot runs on either servo board (`board = "auto"`, see
`services/README.md`, "Servo board"). This page says where every cable goes
on each board, and how to check it after a board swap. `picrawler test map`
on the Pi prints the same tables.

## Servos

Every servo keeps its channel number on both boards. The channels per leg
(`Picrawler.PIN_LIST`; the third channel of a leg is the hip, which swings
the leg sideways):

```
                     FRONT (head, ultrasonic)
   left front (LF)                        right front (RF)
   channels 3, 4, 5                       channels 9, 10, 11

   left rear (LR)                         right rear (RR)
   channels 0, 1, 2                       channels 6, 7, 8
                          REAR
```

| | Robot HAT V4 | Fusion HAT+ |
|---|---|---|
| Header | `PWM`, a row of 12 (0-11) | `PWM`, a column of 12 left of the speaker, 11 at the top, 0 at the bottom |
| Plug | upright: SIG (yellow/orange), 5V, GND (brown) | sideways: SIG next to the number, then 5V, GND (brown) at the outer edge |

On our robot the Robot HAT is mounted turned by 180 degrees (battery
connector at the bottom), so its PWM row is at the top and channel 0 on the
right. Go by the numbers printed on the board, not by up and down.

Both boards map -90..90 degrees to 500..2500 us, so the calibration
(`~/.config/.picrawler.config`) carries over.

## Ultrasonic sensor (HC-SR04 style, 4 wires)

The Fusion HAT+ labels its `DIGITAL` header with the Pi's GPIO numbers
(22, 27, 4, 17 from the left) instead of D0-D3. Same Pi pins, other names:

| Robot HAT | Pi | Fusion HAT+ |
|---|---|---|
| D0 | GPIO17, header pin 11 | 17 (4th column) |
| D1 | GPIO4, header pin 7 | 4 (3rd column) |
| D2 | GPIO27, header pin 13 | 27 (2nd column) |
| D3 | GPIO22, header pin 15 | 22 (1st column) |

Our robot (differs from SunFounder's guide, which uses D2/D3):

| Wire | Robot HAT V4 | Fusion HAT+ |
|---|---|---|
| TRIG | D1, SIG | 4, SIG |
| ECHO | D0, SIG | 17, SIG |
| VCC | D0, 3V3 | 17, 3V3 |
| GND | D0, GND | 17, - |

The middle row of both `DIGITAL` headers is 3.3 V, which keeps ECHO safe
for the Pi's GPIO. Other pins: `picrawler_sensor_settings.ultrasonic`
(`trig_pin`, `echo_pin`; D0-D3 or a GPIO number) and `picrawler test
ultrasonic --trig ... --echo ...`.

## I2C devices (IMU, OLED display)

The BNO085 IMU and the OLED display use the Pi's I2C bus 1 (3V3, GND, SDA,
SCL); both boards bring it out on an I2C header and a 4-pin connector. The
servo controller sits on the same bus (Robot HAT 0x14, Fusion HAT+ 0x17).
If the IMU disturbs it, give the IMU its own bus on D2/D3 (see
`services/README.md`, IMU).

## Fusion HAT+ only

Leave GPIO26 (its power-off detect) and GPIO20 (I2S audio) alone; nothing
of ours may be wired there. Its power button is handled by the driver; there
is no RST button.

## Check after a swap

```bash
picrawler test map          # these tables
picrawler test ultrasonic   # hold a hand 10-50 cm in front of the sensor
picrawler test servos       # robot lifted, battery on; one servo at a time
picrawler test servos --channel 9
```

The servo test moves each channel to its calibrated centre, 20 degrees out
and back, and marks the leg in the sketch above (Enter: next, r: again,
b: back, q: quit). Both tests run under sudo and pause the body or the
ultrasonic service while they run.
