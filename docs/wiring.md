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
   3 knee, 4 thigh, 5 hip                 9 knee, 10 thigh, 11 hip

   left rear (LR)                         right rear (RR)
   0 knee, 1 thigh, 2 hip                 6 knee, 7 thigh, 8 hip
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

## Servos fitted

The leg's channels in order are joint 1 (knee), joint 2 (femur) and joint 3 (hip).
SunFounder's kit has SF006FM. Replacements on our robot:

| Channel | Joint | Servo | Since |
|---|---|---|---|
| 4 | left front, joint 2 | EMAX ES08MA II (12 g) | 2027-01-01; the one before it, same make, was fitted before 2026-12-25 and repaired 2026-12-28 |
| 2 | left rear, joint 3 (hip) | EMAX ES08MA II (12 g) | 2026-12-28, after a fall |
| 10 | right front, joint 2 | EMAX ES08MA II (12 g) | 2027-01-01, the old one gave way while standing up |

| | SF006FM | ES08MA II |
|---|---|---|
| Torque at 4.8 V | at least 0.13 Nm | 0.157 Nm |
| Speed at 4.8 V | 0.18 s/60 deg | 0.12 s/60 deg |

The gait is trained with one servo of the other make in some of the simulated robots
(`OTHER_SERVO_*` in `learned_locomotion/sim_env.py`). After a replacement the horn
sits differently on the shaft: test the channel with the legs hanging free
(`picrawler test servos --channel N`), then calibrate.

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

## I2C devices (IMU, OLED display, more)

The OLED display uses the Pi's I2C bus 1 (3.3 V), the same bus as the
servo controller. Each board brings it out twice:

| | Robot HAT V4 | Fusion HAT+ |
|---|---|---|
| 4-pin connector | `I2C Port`, next to the RST/USR buttons | white connector at the board edge, labelled GND, 3V3, SDA, SCL |
| Pin header | `I2C Pin` (SCL, SDA, 3V3, GND), next to the SPI header | `3V3 SDA SCL` block with a GND row, next to the UART header |

Addresses already taken on bus 1:

| Address | Device |
|---|---|
| 0x14 / 0x17 | servo controller: Robot HAT / Fusion HAT+ |
| 0x3C | OLED display |
| 0x4A or 0x4B | BNO085 IMU, only if it is wired here |
| 0x40 (0x41, 0x44, 0x45 with solder jumpers) | INA226 battery current sensor |

More devices:

- **Same bus:** I2C is a bus, so any number of devices can share the four
  wires (a small I2C hub board, or modules with a pass-through connector),
  as long as every address is unique. Check with `i2cdetect -y 1`.
- **Second bus on D2/D3:** the IMU's own. D2 and D3 (Fusion HAT+: 27 and 22)
  are a software I2C bus 3, because the IMU stretches the clock and, when a
  read breaks off, can block the bus it is on, with the servo controller if
  that is bus 1. VIN, GND and SDA to the three pins of D2 / 27, SCL to D3 / 22.
  Ansible adds the bus to `/boot/firmware/config.txt` (`picrawler_imu_own_bus`):
  `dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=27,i2c_gpio_scl=22` and `gpio=22,27=pu`;
  then reboot and check with `i2cdetect -y 3`.
- **Not:** bus 0 (GPIO0/1) belongs to the HAT's ID EEPROM.

Use 3.3 V modules (or ones with 3.3 V logic) and short cables. The HATs
already have pull-ups; many modules with their own pull-ups can make the
bus too stiff.

## Battery current (INA226)

The module sits in the battery's plus wire, between the pack and the HAT.
Switch the robot off and unplug pack and charger first; never let plus
touch minus, a pack delivers enough current to burn a wire.

| INA226 module | Goes to |
|---|---|
| IN+ (Current +) | plus of the pack |
| IN- (Current -) | plus of the HAT's battery socket |
| VBS, VBUS or V+ | IN+ or IN- (gives the voltage; without it only the current) |
| VCC | 3V3 of the I2C connector, not 5 V |
| GND | GND of the I2C connector |
| SDA, SCL | SDA, SCL |

Minus of the pack goes straight to the HAT as before. The wires to IN+ and
IN- carry everything the robot draws: as thick as the pack's own.

**Our module** (red MJKDZ board, 20 A): shunt R002, so the default
`shunt_mohm: 2` is right. Jumpers A0 and A1 are soldered to G: address 0x40.
The names are on the back. Seen from above with the 4 pins toward you, from
left to right:

| Terminal | Name on the back | Goes to |
|---|---|---|
| orange, outside | V+ | short wire to Current + beside it (gives the voltage) |
| orange, inside | Current + | plus of the pack |
| green, inside | Current - | plus of the HAT's battery socket |
| green, outside | V- | **stays empty**: it is GND, plus of the pack here is a short circuit |

Pins, seen the same way from left to right: GND, SCL, SDA, VCC (3V3).
Go by the names on the back of your board, not by the colours.

Check with a multimeter (continuity) before anything is connected:

| Between | Must be |
|---|---|
| Current + and Current - | beep (the shunt is almost 0 ohm) |
| V- and the GND pin | beep |
| the GND pin and Current +, Current -, V+ | **no beep**; with a beep connect nothing, the pack would be shorted |

**Shunt.** The current is calculated from the big resistor between IN+ and
IN-, so `picrawler_sensor_settings.current.shunt_mohm` must be what is printed on it:

| Print | shunt_mohm | Range |
|---|---|---|
| R002 | 2 (default) | 41 A by calculation; the module's own limit counts (20 A) |
| R004 | 4 | 20 A |
| R010 | 10 | 8 A |
| R100 | 100 | 0.8 A: not for this robot, it also costs 0.1 V per ampere |

Check: `i2cdetect -y 1` shows 40, then `picrawler current`. Sitting it must
show more watts than the Pi alone (`pi_w` in the battery log, about 3-4 W).
Charging instead of discharging: IN+ and IN- are swapped, turn them or set `reversed: true`.

## Fusion HAT+ only

Leave GPIO26 (its power-off detect) and GPIO20 (I2S audio) alone; nothing
of ours may be wired there. Its power button is handled by the driver; there
is no RST button.

## Check after a swap

```bash
picrawler test map          # these tables
picrawler test ultrasonic   # hold a hand 10-50 cm in front of the sensor
picrawler test imu          # tilt and turn the robot by hand, no servo moves
picrawler test power        # robot sits: watts of the Hailo or Coral (needs the INA226, stops vision for a while)
picrawler test servos       # robot lifted, battery on; one servo at a time
picrawler test servos --channel 9
```

The servo test moves each channel to its calibrated centre, 20 degrees out
and back, and marks the leg in the sketch above (Enter: next, r: again,
b: back, q: quit). Both tests run under sudo and pause the body or the
ultrasonic service while they run.

## Camera

The camera goes to the Pi 5's CAM1 port (22-pin to 15-pin adapter cable).
The firmware looks for it at boot only, so reboot after plugging one in.
`rpicam-hello --list-cameras` lists it.

Some third-party modules are not found by `camera_auto_detect`. An IMX708
clone (SainSmart, 120 degrees, NoIR) reports the module ID 0x0000 in the kernel
log and needs these lines in `/boot/firmware/config.txt`:

```
camera_auto_detect=0
dtoverlay=imx708
```

To try an overlay without a reboot: `sudo dtoverlay imx708`, for the CAM0 port
`sudo dtoverlay imx708 cam0`.
