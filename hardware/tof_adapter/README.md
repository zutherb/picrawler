# Adapter: VL53L8CX in place of the ultrasonic sensor

![Preview](preview.png)

A printed plate with the outline and screw holes of the HC-SR04. It goes behind PiCrawler's front plate, the sensor
(8x8 distances, 45 x 45 degrees) looks through one of the two round holes. Drawn, not yet printed or fitted.

| File | |
|---|---|
| `tof_adapter.stl` | for the printer |
| `template.pdf` | 1:1 on paper, to compare with the HC-SR04 **before** printing |
| `make_adapter.py` | writes both; all dimensions at the top; checks that nothing stands in the sensor's view |

The dimensions of the HC-SR04 are the usual ones (45 x 20 mm, screws 42 x 17, eyes 16 mm and 26 apart), not measured on
our robot. The sensor's board is Pololu 3419 (22.9 x 12.7 mm, drawing 0J2032). Other boards have other dimensions: change
`TOF`.

Print: PLA or PETG, black and matt, 0.2 mm layers, flat side down, no support. Fit the board from behind with two M2x4
screws (they cut their own thread) and the plate with the HC-SR04's four screws. Take the liner off the sensor.

## Wiring (Pololu 3419)

With the HC-SR04 gone its two pins are free. Robot off before plugging.

| Sensor | Fusion HAT+ | Pi |
|---|---|---|
| VIN | 17, 3V3 | 3.3 V, up to 150 mA |
| GND | 17, - | |
| SDA | 17, SIG | GPIO17 |
| SCL | 4, SIG | GPIO4 |
| SPI/I2C | to GND next to it on the board | without it the board speaks SPI |

The planned main board (`hardware/compute_board`) has a socket for this sensor above the camera and needs no adapter.

## Still missing

- The software: an I2C bus on GPIO17/4 (as for the IMU, `docs/wiring.md`), ST's driver, and an adapter in
  `services/sensor_ultrasonic` like `microduck.py`. Until then the robot has no distance sensor.
- The sensor lies turned by 90 degrees and 11 mm beside the middle: to be taken into account there.
- Whether the lip of the body plate stands in the lower rows, to be seen on the robot.
- It measures with infrared light: glass and mirrors, which the ultrasonic sensor hears, it may miss.
