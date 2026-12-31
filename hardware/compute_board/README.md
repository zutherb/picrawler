# Main board for the PiCrawler

One board for everything: Compute Module 5, Hailo-10H and NVMe on M.2, twelve
servos, charger, sound, IMU and the connectors of the Fusion HAT+ except its
motor drivers. It replaces the Raspberry Pi 5, the SunFounder Dual NVMe Raft
and the Fusion HAT+.

Status 2026-12-30: circuit drawn (`main_board.kicad_sch`, 373 parts, KiCad's
electrical check without errors) and laid out (`main_board.kicad_pcb`, 6 layers, 8000 pieces of trace, 900 vias; KiCad's
design check: one open connection, no short, no clearance error). **Not ready to be made, see "Open faults". Simulated only,
nothing built or measured, not reviewed by anybody.**
Values marked (e) are estimates.

| File | What |
|---|---|
| `design.py` | the circuit; the only file to edit |
| `cm5_pins.txt` | pin names of the Compute Module 5 |
| `make_library.py`, `make_schematic.py` | write `own.*` and `main_board.*` (argument: KiCad's share folder) |
| `simulate_power.py` | battery, converter, leg fuses and servos under load |
| `simulate_board.py` | the whole circuit in SPICE, made from `design.py` (argument: KiCad's Contents folder) |
| `placement.json`, `pairs.json`, `planes.json`, `routes.json` | the layout: parts, fast pairs, wide supply paths, all other traces |
| `make_board.py` | builds `main_board.kicad_pcb` from them (runs in KiCad's Python) |
| `make_planes.py`, `make_routes.py`, `router.cpp` | find the supply paths and the traces |
| `make_production.py`, `production/` | design check, then Gerber files, parts list and positions |
| `simulate_layout.py`, `solve.c`, `resistance.json` | voltage lost in the copper, heat, fast pairs; the resistances go into `simulate_board.py` |
| `make_floorplan.py` | packs all parts at their real size, writes `floorplan.svg` |
| `layout.py`, `layout.svg` | first sketch with the old size and holes, replaced by the floor plan |

## Taken over from the Fusion HAT+

- **Servos P0-P11**, three pins each: signal, 5 V, ground. The board prints the
  number at every connector and the leg over every three:
  LR 0 1 2, LF 3 4 5, RR 6 7 8, RF 9 10 11 (`Picrawler.PIN_LIST`).
- D17, D4, D27, D22 with 3.3 V, A0-A3, SPI, UART, I2C (pins and QWIIC), WS2812,
  speaker, microphone: same Raspberry Pi pins.
- Power button, USR button and light, battery lights, charging over USB-C.
- The controller (RP2350B) is meant to answer at I2C address 0x17 with the same
  registers, so that SunFounder's driver goes on working. That firmware is not written.

New: 5 V for the computer apart from the servos' 5 V, fuse and current per leg,
IMU, micro HDMI (the Raspberry Pi 5's cable fits), USB 3 and USB 2, charging
light also while the computer is off. Left out: Ethernet, second HDMI and
second camera, SD card (take a CM5 with eMMC), 40-pin header.

## Does it fit?

**100 x 75 mm.** Today's plate is about 93 x 60 mm (photos of 2026-12-30, scaled
by the holes). The holes are the Raspberry Pi's and stay where they are. The board
grows to the rear (14 mm), left (6 mm) and right (1 mm), **not to the front**: that
edge stays 6 mm before the front holes, or it gets into the camera's picture. No
cable leaves at the front either. It lies above the legs on longer standoffs.

| Extra room around each part | Result |
|---|---|
| 0.3 mm | fits, 29 % free |
| 0.45 mm | 2 parts left over: the plugs for the speaker and the battery's temperature sensor |

On 92 x 61 mm 7 parts were left over. `floorplan.svg` shows the result: each leg's
servo plugs at its own corner, module between the holes, NVMe beside it, Hailo
below. That was the plan before the layout; the parts have moved since (`placement.json`). Room for the printed labels is included.

Printed on the board: every servo channel with its leg, S + -, and a name at
every pin of UART, I2C, SPI, OLED and the clock battery. The digital and the
analog pins are one block each (D17 D4 D27 D22 and A0 to A3, each with S,
3V3, GND). TX is what the Raspberry Pi sends. Every light has its name; the one
beside a leg's name shows that this leg has its 5 V. Only the SWD plug has no
pin names, from pin 1 (square pad): SWCLK, GND, SWDIO.

`preview-top.png` and `preview-bottom.png` show the finished layout with 3D models, without the
module and the two cards. The module is shown as its two plugs. KiCad has no model for
21 of the parts: `make_models.py` draws them as plain bodies (`own.3dshapes/`).

**PICRAWLER on the lower side** is written with 71 resistors the circuit needs anyway (`strokes()` in
`make_floorplan.py`), in front of the Hailo card, so the card does not hide it. Thin printed lines beside them make it
readable. Only resistors that may lie anywhere are used (pull-ups, straps, lights, servo signals); which of them
makes which stroke was chosen for short traces. Feedback, current limits, clocks and crystal stay at their
chips. Above the word is the module's connector with the slow signals; its vias have to fit between the letters.

## Open faults

Found on 2026-12-31 by adding the ways between chips and coils to `simulate_layout.py`. KiCad's check does not see them,
because everything is connected, only much too thin:

- **PI_SW (U3 to L2, about 8 A) and V33_SW (U5 to L4, about 5 A):** a fast pair crosses the copper between chip and coil; what
  is left are traces of 0.1 mm and single vias. They would burn.
- **PMID (U1 to L1, 3 A):** cut by a signal, one trace of 0.1 mm, at the moment open.
- **SRV_SW (U4 to L3, 10 A):** connected, but very narrow at the end of the chip's pin.

Planned: vias at both ends of the chips' SW pins and in the coils' pads, and a wide area on the upper side between them, as for the leg
switches (`FLANK` in `make_board.py`); then route the signals around it. Until then `make_production.py` writes nothing.
The heat in "Simulated: the layout" does not contain these narrow places.

## Layout

Six layers, JLC06161H-3313: parts and signals outside, ground on 2 and 5, supplies and some signals on 3 and 4.
Traces 0.1 mm at least, vias 0.4/0.2 mm, fast pairs 89 and 100 ohm. To build it again:

```
KP=$K/Frameworks/Python.framework/Versions/Current/bin/python3      # K = KiCad.app/Contents
$KP make_board.py place $K/SharedSupport && $KP make_board.py power && $KP make_board.py route
python3 make_production.py $K
```

After a change of circuit or placement `planes.json` and `routes.json` have to be found anew (`make_planes.py`, `make_routes.py`,
`router.cpp`; hours on 12 cores from nothing, minutes from saved routes).

- **Many vias lie in pads.** They must be filled and capped (JLCPCB calls it POFV); ask for the price.
- **The module's plugs:** no part may stand in their 22.6 x 3.8 mm; `make_board.py place` stops if one does. The length is that of
  Hirose's DF40HC with the same pattern: compare it with Amphenol's drawing 10164227 before ordering.
- **Accepted by eye:** low parts under the module, plugs side by side, the solder rings of the two card spacers, three pairs
  of parts closer than the library likes (`HARMLESS` and `NARROW` in `make_production.py`), two pairs of vias with 0.247
  instead of 0.25 mm between the holes.
- The controller's crystal is about 12 mm away from its pins. That works as a rule, closer would be better.

## To check before ordering

- Length of the standoffs: the Hailo and the parts below the board must clear the legs in every pose.
- Heights under the module (4 mm connectors) and under both M.2 cards (e).
- Current of one leg while standing up: the 2.56 A limit is a guess.
- Plug of the battery pack (which end is plus) and whether the pack has its own
  protection. Without a temperature sensor at J3 the charger does not start.
- PCIe switch: use of REXT_GND, clock levels from the CM5, starting from the NVMe
  behind a switch. Review by somebody who has built such a board.

## Why

- **The computer gets its own 5 V.** Today it shares 5 V / 5 A with twelve
  servos. On 2026-12-30 the robot went off while walking; a servo was jammed.
- **Every leg gets its own fuse and current measurement.** A jammed servo then
  stops one leg and is reported, instead of switching the robot off.
- One flat board, no ribbon cable, no pogo pins, the IMU always at the same place.

Not faster: the CM5 has one PCIe Gen 2 lane, as the Pi 5 has today.

## Blocks

```
 USB-C --- charger ------------------- battery 2S (6.0-8.4 V, with cell tap)
                  |
                  +-- buck 5 V / 8 A -- CM5, USB, fan --+-- buck 3.3 V -- Hailo
                  |                                     +-- buck 3.3 V -- NVMe
                  +-- buck 5 V / 8 A --+-- fuse 1 -- leg RF (9, 10, 11)
                        (servos)       +-- fuse 2 -- leg LF (3, 4, 5)
                                       +-- fuse 3 -- leg LR (0, 1, 2)
                                       +-- fuse 4 -- leg RR (6, 7, 8)

 CM5 --+-- PCIe Gen 2 x1 -- switch --+-- M.2 key M 2280, lower side: Hailo-10H
       |                             +-- M.2 key M 2242, upper side: NVMe
       +-- I2C -- servo microcontroller -- 12 servo signals, 4 leg currents, fuses on/off
       +-- I2C -- IMU BNO086 (interrupt, reset), charger, ID EEPROM, plug for OLED and more
       +-- I2S -- amplifier -- speaker
       +-- GPIO -- D0-D3 (ultrasonic), buttons, LED
       +-- camera (22 pins), USB, fan, USB-C for flashing
```

## Parts

Candidates, to be checked against their full datasheets before a schematic.

| Topic | Choice | Reason |
|---|---|---|
| Computer | CM5, 8 GB, 55 x 40 mm | same processor as now; the software stays |
| Screws | CM5: 4 x M2.5 through its own holes, 4 mm spacers (needs the 4 mm connector Amphenol 10164227-1004A1RLF, so that parts fit below). NVMe and Hailo: one M2 x 3 each into a soldered 2.5 mm spacer, Würth 9774025243R | distance from socket to screw measured on Raspberry Pi's CM5 IO board; check the spacer's height against the socket's drawing |
| PCIe switch | Diodes PI7C9X2G304EL (1 up, 2 down) | public datasheet; none was found for today's ASM1182e |
| 5 V, twice | 8 A buck, e.g. TI TPS56837H (4.5-28 V in) | computer 5.3 A worst case, see below; the same part for the servos |
| Leg fuses | 4 x TI TPS25947 | limit adjustable 0.5-6 A, tells the current on a pin |
| Charger | TI BQ25887 | two cells from 5 V USB-C, balances them; protection must be in the pack |
| Servo signals | RP2350B | exact pulses, 8 analog inputs (leg currents, A0-A3, battery), relaxes the servos if the computer hangs |
| IMU | BNO086 | same family as the BNO085 that `services/sensor_imu` is written for; has to be tried |
| Sound | I2S amplifier, e.g. MAX98357A | what the Fusion HAT+ does today |
| Display | the present 0.96 in OLED module (I2C 0x3C) on a 4-pin socket and two standoffs above the NVMe | replaces the plate on top; can be swapped; the CM5 keeps its cooler |
| Left out | motor drivers, 40-pin header | nothing here uses them |

## 5 V budget of the computer, worst case

| Load | Power |
|---|---|
| CM5 under load | 10 W (e) |
| Hailo-10H | 8.25 W maximum, 2.5 W typical (datasheet) |
| NVMe | 4 W (e), depends on the drive |
| losses of the 3.3 V converters | 1.4 W (e) |
| USB and fan | 3 W (e) |
| **Sum** | **about 27 W, 5.3 A at 5 V** |

From a pack sagging to 6.5 V that is about 4.5 A. The servos add about 4.2 A
at 5 A of servo current: 9 A in all. Cells, plug and wires have to stand that.

## Simulated: servos at full load

`python3 simulate_power.py` (stall current per servo from servodatabase.com: 0.85 to 1.0 A for the SF006FM, 0.9 to
1.1 A for the ES08MA II; the pack's resistance is a guess; measure both):

- **Good pack (4.0 V per cell), computer at 12 W:** all twelve starting at once ask for more than the converter gives.
  The servos' 5 V falls to 4.7 V for a moment at 0.9 A per servo, to 3.9 V at 1.1 A. Starting the legs 40 ms apart
  while standing up keeps it at 5.0 V: the controller has to do that. The computer has its own 5 V and does not notice.
- **Walking:** the same short dips, 4.8 V at 0.9 A and 3.9 V at 1.1 A per servo. The battery gives 9 A in peaks, about
  5 A on average.
- **Pack nearly empty (3.4 V per cell) and the computer at 27 W:** the input falls to 5.6 V, 15 A in peaks, 8 to 13 A on
  average. The computer keeps its 5 V, but not by much, and this is too much for the 10 A fuse in the long run. The
  controller should stop the legs by input voltage before that.
- **One jammed servo is not noticed by the leg fuse** (about 1 A, it cuts at 2.56 A). The controller has to
  watch the leg currents.

## Simulated: the whole circuit

`python3 simulate_board.py ~/Applications/KiCad/KiCad.app/Contents` builds the netlist from `design.py` and runs it in
KiCad's ngspice, ten cases in a few seconds. The chips are models from their data sheets, the converters are averaged
(no switching ripple), servos at 1.0 A stall current. It found two faults in the circuit, both repaired:

- **The controller never started.** The module programs it through 330 ohm at its reset pin; a switched-off module can
  hold that pin at 0.8 V. Now a transistor (Q3) resets it, GPIO16 high = reset.
- **The robot never went off.** The IMU's pull-ups fed the switched-off module through its pins; the 1.9 to 2.4 V there
  kept both converters running. Now the pull-ups hang on the module's own 3.3 V, 330 ohm empty that rail and PI_KILL
  stops both converters directly (Q4).

Both assume that the module's pins conduct to its 3.3 V while it is off. Its data sheet does not say so, it only forbids
voltage at the pins before the 5 V; the circuit now works either way.

| Case | Result |
|---|---|
| switching on | 5 V after 2 ms, module's 3.3 V 8 ms, 3.3 V 9 ms, 1.0 V 10 ms, in this order |
| standing up, legs 40 ms apart | servos' 5 V at least 4.99 V, battery 10.5 A in peaks |
| standing up, all at once | servos' 5 V down to 4.1 V, computer's 5 V steady |
| cells at 3.4 V, computer, Hailo and NVMe at full load | input 5.4 V, battery 14 A in peaks, all supplies hold |
| short circuit at one leg | that leg off after 7 ms (e), the others keep 4.9 V, the computer notices nothing |
| one servo jammed | no fuse trips; the controller has to see it in the leg current |
| forced off, and shutdown | everything below 0.5 V within 70 ms and stays off |

Fixed values (voltages, limits, measuring ranges, charger's temperature window, I2C, crystal, lights) are checked too.

The resistance of the real traces and areas is in it (`resistance.json`). At a servo plug at least 4.8 V are left with the
legs 40 ms apart, 4.7 V with a nearly empty battery and everything at full load, 4.0 V when all start at once; the module gets at least 5.07 V.

Not simulated: the charger's regulation (only its set values), and the firmware, which does not exist yet: a script plays its part.

## Simulated: the layout

State before the parts beside the module's plugs were moved (2026-12-30), without the ways between chips and coils:

`python3 simulate_layout.py copper.json resistance.json` (`copper.json` from `make_board.py copper`):

| What | Result |
|---|---|
| lost on the way at full load | battery to fuse 32 mV, to the converters 51 mV, servos' 5 V 62 mV and 45 mV more to the plugs, module 44 mV, 3.3 V 8 mV, ground 16 mV |
| busiest via | 2.8 A (battery voltage, at 59, 25 mm): warm; a second via beside it is worth it in a next revision |
| fast pairs | 89 or 100 ohm, less than 1 dB lost in the copper, plus and minus at most 0.9 mm apart on PCIe data, USB 3, HDMI and camera |
| heat while walking (e) | 5 W in the board, hottest spot 77 deg C at 25 deg C still air |
| **heat, everything at full load for long** | **16 W, more than 200 deg C at Q1, F1 and the converters: not allowed** |

The last line is a limit of the board, not of the traces: full load is for seconds. The controller has to end it (time,
input voltage, leg current), and the fan should blow over the converters. The heat model is simple (no radiation details, no
case, no module cooler): good for comparing, not for degrees.

The pairs are checked by formula, not with a field solver: no reflections at vias and plugs, no eye diagram.

## Cost

`python3 make_bom.py` writes `bom.csv` for quotes: 75 part types (341 parts, with the module's two plugs) by machine, 32 through-hole parts by
hand. Fewer types and cheaper parts, without losing a function:

- One 100 nF (50 V), one 10 uF (25 V), one 22 uF, one 30.1 k, one 100 k, 330 Ohm also in the servo signals.
- Coils of the three converters: TDK SPM7054VT-4R7M-D instead of Coilcraft XAL7070, about 0.6 instead of 6.9 USD
  (LCSC, one piece, 2026-12-30). It saturates at 11.2 A (-20 %), the converter cuts at about 9.6 A; 7.8 A for
  40 K warmer. Coils for 0.2 USD saturate at 8 to 9 A: too little for the servos.
- 22 uF: Samsung CL31A226KAHNNNE instead of Murata, same size and voltage.

Not found at LCSC on that day, so they come from DigiKey or Mouser: PCIe switch, IMU, L6, USB 3 socket. TPS259470L
was nearly sold out there; the A version has the same pins but switches on again by itself. The M.2 sockets were
listed with another ending than -6: compare the drawings before taking one. Not saved on: 6 layers, and the review.

## Battery

XT30 (15 A) and the usual 3-pin balance plug (JST XH), of which only the middle pin is connected. Today's pack has
one JST XH plug for everything, rated for 3 A: enough for the Fusion HAT+ (5 V / 5 A for Raspberry Pi and servos
together, about 3.6 A from the pack), not for this board.

Pack: 2 x Molicel INR18650-P28A in series (2800 mAh, 35 A, 46 g each), welded, with a 2S protection board of
20 A (one connection for charging and discharging), side by side about 38 x 70 mm and below 20 mm high if the
protection board sits at the end. A temperature sensor (103AT, 10 k) on the cells for J3, or it does not charge.
A bare LiPo has no protection against deep discharge: the board does not add one.

## Rules for the design

- Computer and servos meet only at the battery, not at 5 V.
- Servos start off. The computer switches the legs on one after the other.
- Limit per leg: above what a leg draws while standing up, below what the
  5 V converter gives. Measure both first.
- The power button starts the computer's converter; the computer holds it and
  lets go after shutting down. A long press cuts it.
- IMU: near the centre line, flat, no screws or hot parts next to it, far from
  inductors and battery wires (compass): `make_floorplan.py` keeps every coil,
  converter and the battery switch at least 38 mm away, on both sides (now 45). It stretches the I2C clock: its own
  bus, away from the servo controller.
- A plug for an external BNO085 board stays as a fallback.

## Software

- `picrawler/board.py`: a third board beside Robot HAT and Fusion HAT+ (12
  channels, -90..90 degrees to 500..2500 us as now), found by its ID EEPROM.
- Firmware of the servo microcontroller: small, but new.
- New: leg currents to MQTT, an alarm for a jammed servo.
- Battery, buttons and LED: `services/body/battery.py`, `services/sensor_hat`.

## Display

It sits one floor above the NVMe, dashed in the drawing. The gap has to leave
air for the drive (e: 8 mm). With the Fusion HAT+ on top (step 3) it would be
covered: then it stays on today's plate, the socket takes its cable.

## Fallback: the Fusion HAT+ stays

The robot must work with the Fusion HAT+ at any time; no step may depend on
the next one succeeding.

- Today's parts (Raspberry Pi 5, Raft, Fusion HAT+) are kept, not taken apart
  for the new board. Same holes and standoffs: going back is a matter of screws.
- `picrawler/board.py` keeps both HATs, the board is still detected at start,
  servo channels and calibration are the same on all of them.
- The computer board comes first in a version with the 40-pin header in place
  of the servo part and the charger. The Fusion HAT+ plugs on as on a Pi.
  Then its 5 V pins must not be joined with the computer's 5 V.

## Way there

Each step is useful alone, and each one can be the last.

1. Measure the space in the robot and the current of one leg. Fusion HAT+.
2. Servo board: 5 V for the servos, leg fuses, servo microcontroller, IMU; a
   plain board beside today's Pi, no fast signals. If it fails, the servos go
   back to the Fusion HAT+, which keeps charging and sound in any case.
3. Computer board with 40-pin header: CM5, PCIe switch, Hailo, NVMe, own 5 V.
   6 layers (e), PCIe as 90 ohm pairs. If it fails: today's Pi and Raft.
4. Everything on one board, with the parts of 2 and 3 that have proven
   themselves, plus charger and sound. Only this step replaces the Fusion HAT+.

PCIe, power and above all the charger get a review by somebody who has built
such boards. Plan for a second revision of 3 and 4.

## Risks

- **The charger is the dangerous part:** lithium cells can burn. Ready-made
  protection in the pack, a review, and first tests with a bench supply.
- PCIe through a switch on an own board is hard; without measuring equipment
  a fault there is hard to find.
- A fault in the power part can destroy CM5, Hailo and drive: test it with a
  dummy load first.
- Heat: everything sits closer together than now.

## Sources

- [CM5 datasheet](https://pip-assets.raspberrypi.com/categories/944-raspberry-pi-compute-module-5/documents/RP-008180-DS-7-cm5-datasheet.pdf), [CM5 IO Board](https://datasheets.raspberrypi.com/cm5/cm5io-datasheet.pdf)
- [PI7C9X2G304EL](https://diodes.com/part/view/PI7C9X2G304EL), [TPS56837H](https://ti.com/lit/pdf/SLVSHH7), [TPS25947](https://www.ti.com/lit/pdf/slvsfc9), [BQ25887](https://www.ti.com/lit/ds/symlink/bq25887.pdf), [BNO086](https://www.digikey.com/en/products/detail/ceva-technologies-inc/BNO086/14114190)
- [Fusion HAT+ features](https://docs.sunfounder.com/projects/fusion-hat/en/latest/hardware/features.html)
- Hailo-10H: `docs/hailo-10h.md`
