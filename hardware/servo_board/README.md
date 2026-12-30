# Servo board (step 2 of the own board)

Gives the twelve servos their own 5 V and every leg its own fuse and current
measurement, so that a jammed servo stops one leg instead of switching the
robot off. It takes the place of today's display plate (92 x 61 mm, same four
holes) and carries the display and the IMU. The Raspberry Pi, the Raft and the
Fusion HAT+ stay; unplugging the servos and putting them back on the Fusion
HAT+ undoes it. Why and what comes after: `../compute_board/README.md`.

**Status: rev A, a draft. Not built, not reviewed. Do not order yet, see
"Before ordering".**

## Files

| File | What |
|---|---|
| `design.py` | the circuit and the placement: the only file to edit |
| `make_library.py`, `make_schematic.py`, `make_board.py` | turn it into KiCad files |
| `servo_board.kicad_sch`, `.kicad_pcb`, `.kicad_pro` | open with KiCad 9 or later |

```bash
python3 design.py                                  # finds loose nets
python3 make_schematic.py $KICAD/SharedSupport
$KICAD_PYTHON make_board.py place $KICAD/SharedSupport
java -jar freerouting.jar -de servo_board.dsn -do servo_board.ses --router.optimizer.enabled=false -mp 10
$KICAD_PYTHON make_board.py finish
kicad-cli sch erc servo_board.kicad_sch; kicad-cli pcb drc --schematic-parity servo_board.kicad_pcb
```

## Circuit

```
 pack J1 --+-- J2 to the Fusion HAT+ (charges as before)
           +-- fuse 7 A -- reverse protection Q1 -- U1 5 V, about 8 A --+-- U3 -- RF 9 10 11
                                                                       +-- U4 -- LF 3 4 5
 Raspberry Pi J3: GND 3V3 SDA SCL INT RUN                               +-- U5 -- LR 0 1 2
           +-- U2 RP2040: 12 pulses, 4 currents, 4 fuses, U1, lights    +-- U6 -- RR 6 7 8
           +-- J5 BNO085 module, J6 display
```

- Without the Pi's 3.3 V all fuses and U1 are off: the servos have no power.
- Power button SW2: only a second contact for the Fusion HAT+'s own button, over
  two wires from J8 soldered to it. So it does the same: press = on, 2 s =
  orderly shutdown, 5 s = off at once. The HAT has no plug for one. Without
  the wires SW2 does nothing. Off means off for the servos too.
- Battery lights as on the Fusion HAT+: two green for the level, one orange for
  charging. The HAT does the charging; the Pi reads its driver
  (`/sys/class/power_supply/fusion-hat`) and tells the controller over I2C. So
  they are dark while the Pi is off. In the full board the charger drives them
  itself.
- Values from the data sheets: U1 5 V (30 k / 4.12 k), 4.7 uH, limit 9.6 A
  typical (30.1 k at MODE). Fuses 3334 / 1300 ohm = 2.56 A per leg, 100 nF at
  ITIMER: about 80 ms above it, then off until switched on again.
- The controller's pins follow the order of the legs on the board (`design.py`),
  so its 12 pulses have to come from the PIO, not from the PWM blocks.
- Current signal: about 0.24 V per ampere (182 uA/A into 1300 ohm).

## Before ordering

1. Measure today's plate and the distance to the folded knees.
2. **Measure what a leg draws** standing up and walking. 2.56 A is a guess.
3. **Pin order of the two modules** (J5, J6): compare with the print on them.
   J5 is laid out as VCC GND SCL SDA ADO CS INT RST PS1 PS0, J6 as GND VCC SCL
   SDA. The wrong order destroys a module.
4. Pin order of the pack's plug: J1 is laid out as GND, cell tap, BAT+;
   SunFounder names the same three for its XH2.54 plug, but which end is plus is
   **not checked.** The wrong order destroys the board.
5. The pack's XH plug is meant for about 3 A; servos and computer together can
   draw more. Thicker connection or a lower limit.
6. Find the two contacts of the Fusion HAT+'s power button with a meter, and
   that nothing but the button is between them.
7. Review of U1's part of the board by somebody who has built converters: its
   loops, copper areas and heat.
8. Firmware for the RP2040 and a driver in `picrawler/board.py`: not written.

First tests without servos and without the pack: a bench supply at 7.4 V with a
0.5 A limit, then 5 V with a load resistor, then one servo.
