# Main board for the PiCrawler

One board for everything: Compute Module 5, Hailo-10H and NVMe on M.2, twelve
servos, charger, sound, IMU and the connectors of the Fusion HAT+ except its
motor drivers. It replaces the Raspberry Pi 5, the SunFounder Dual NVMe Raft
and the Fusion HAT+.

Status 2027-01-02: circuit drawn (`main_board.kicad_sch`, KiCad's electrical check without errors) and laid out
(`main_board.kicad_pcb`, 6 layers, 8900 pieces of trace, 1020 vias of the router; KiCad's design check: nothing open, no short, no clearance error
besides the two accepted spacers). **No fault that the checks can find is open, but nothing is built or measured, and
nobody has reviewed it, see "Before ordering". No Gerber files yet.**
Values marked (e) are estimates.

| File | What |
|---|---|
| `design.py` | the circuit; the only file to edit |
| `cm5_pins.txt` | pin names of the Compute Module 5 |
| `make_library.py`, `make_schematic.py` | write `own.*` and `main_board.*` (argument: KiCad's share folder) |
| `simulate_power.py` | battery, converter, leg fuses and servos under load; evaluates `spikes/battery/` |
| `simulate_board.py` | the whole circuit in SPICE, made from `design.py` (argument: KiCad's Contents folder) |
| `placement.json`, `pairs.json`, `planes.json`, `routes.json` | the layout: parts, fast pairs, wide supply paths, all other traces |
| `make_board.py` | builds `main_board.kicad_pcb` from them (runs in KiCad's Python) |
| `make_planes.py`, `make_routes.py`, `router.cpp` | find the supply paths and the traces |
| `make_production.py`, `production/` | design check, then Gerber files, parts list and positions |
| `simulate_layout.py`, `solve.c`, `resistance.json` | voltage lost in the copper, heat, fast pairs; the resistances go into `simulate_board.py` |
| `parts.csv`, `make_bom.py`, `bom.csv` | order numbers with ratings, evidence and status; the list for quotes |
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

New: 5 V for the computer apart from the servos' 5 V, fuse and current per leg, current of every servo,
IMU, a socket for a distance sensor above the camera, micro HDMI (the Raspberry Pi 5's cable fits), two USB 3 sockets one above the other as on the Pi, charging
light also while the computer is off. Left out: Ethernet, second HDMI and
second camera, SD card (take a CM5 with eMMC), 40-pin header.

## Does it fit?

**100 x 75 mm.** Today's plate is about 93 x 60 mm (photos of 2026-12-30, scaled
by the holes). The holes are the Raspberry Pi's and stay where they are. The board
grows to the rear (14 mm), left (6 mm) and right (1 mm), **not to the front**: that
edge stays 6 mm before the front holes, or it gets into the camera's picture. No
cable leaves at the front either; the distance sensor stands upright on that edge (see "Distance sensor"). It lies above the legs on longer standoffs.

| Extra room around each part | Result |
|---|---|
| none | fits, 32 % free |
| 0.3 mm | 1 part left over by this simple packing: the speaker's plug. In the real layout everything has its place |
| 0.45 mm | 3 parts left over |

On 92 x 61 mm 7 parts were left over. `floorplan.svg` shows the result: each leg's
servo plugs at its own corner, module between the holes, NVMe beside it, Hailo
below. That was the plan before the layout; the parts have moved since (`placement.json`). Room for the printed labels is included.

Printed on the board: every servo channel with joint (K knee, T thigh, H hip) and leg, S + -, and a name at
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

## Protection of module and cards

A converter can fail so that its upper transistor becomes a short circuit. Then the battery (up to 8.4 V) stands at its output. The CM5 stands 6.0 V at
its 5 V input and 0.5 V more than its own 3.3 V at its pins; the cards are made for 3.3 V +-5 %, no maker names a limit for a fault (3.8 V is ours, e).

| Guard (TPS259470L) | Between | Opens at (all tolerances) | Highest behind it, simulated with a full battery |
|---|---|---|---|
| U25 | 5 V converter U3 and the module | 5.41 to 5.78 V | about 5.5 V, in front of it 9.7 V |
| U27 | the same converter and sound, lights, fan, USB, HDMI | 5.41 to 5.78 V | about 5.6 V |
| U26 | 3.3 V converter U5 and Hailo, NVMe, everything on the board's 3.3 V | 3.51 to 3.73 V | about 3.55 V, in front of it 9.7 V |

- They open within 1.2 us (data sheet, typical) and also cut at more than 5.5 A, U27 at 3.3 A (its parts take 2.7 A at most). After an overvoltage they may stay open although the voltage is right again
  (it closes below 1.09 V at its pin, 1.09 to 1.13 V is normal): switch off and on. That is the safe side.
- U27 is there because every one of its parts has a line to the module (GPIO10, 18, 19, 21, fan, USB, HDMI): broken by 9 V they could pass it on.
  Behind U25 they would be too much for one chip. In front of the guards are only capacitors for 25 V and the converter's own feedback.
- Not covered either: static electricity at plugs without a protection chip, a short circuit made by hand, a wrong card.
- A guard does not empty what is behind it: R140, R141 and R148 do. R142 in the IMU's interrupt line keeps the switched-off module from being fed (below).

## Starting from the NVMe

Possible with this switch according to Raspberry Pi, **not tried on this board**. Release notes of the CM5's bootloader (rpi-eeprom, firmware-2712):
2024-05-13 "Add preliminary support for booting NVMe devices behind PCIe switches", 2024-10-21 "Fix PCIe BAR setup issue which prevented NVMe boot from
working with some PCIe switches". The developer's comment names ASMedia and Pericom switches as tested, and the report behind it
([firmware issue 1833](https://github.com/raspberrypi/firmware/issues/1833)) shows a PI7C9X2G304 EL/SL, our U17.

- Bootloader of 2024-10-21 or newer; in its settings (`rpi-eeprom-config -e`) `BOOT_ORDER=0xf16` (read from the right: NVMe, then the module's eMMC, then again)
  and `PCIE_PROBE=1` (own board without the HAT's EEPROM). With more than one drive `NVME_CONTROLLER` chooses.
- Take a CM5 **with eMMC** and keep a small system on it: if the NVMe does not start, the robot still does. nRPIBOOT (SW4) is the last way in.
- Some drives (Phison E12/E13) hang behind a switch without `dtparam=pciex1_no_l0s=on` in config.txt (same issue).
- Order at power-up: the module should release PERST long after the 3.3 V (e), which stand 21 ms after the button; the switch passes the reset on to both cards. The switch wants 100 ms of
  stable supply and clock before that: to be measured. A report about another board with a PI7C9X2G304EV had one failed start in ten.

## Before ordering

- **Review by somebody who has built such a board**, above all PCIe, charger, the three guards.
- **Numbers without evidence (UNBELEGT):** current per contact of the M.2 sockets (TE's specification 108-115042 was not accessible).
- **The double USB socket** (Molex 48406-0003) is taken from KiCad's library and distributors' lists, Molex's page was not accessible. Read in its drawing: holes, height
  (15.6 mm is a guess), which row of pins is the upper socket, whether it stands over the board's edge. It is as high as on a Raspberry Pi: does the robot's cover leave that room?
- **Hard to get (2026-12-31):** PI7C9X2G304ELZXAE: none at DigiKey and JLCPCB, 40 weeks. ICS-43434 (microphone) is out of production, 41,000 left at DigiKey.
  SPM7054VT-2R2M-D and BNO086 not at JLCPCB. RP2350: only stepping A3 or newer (E9), that is SC1510-A4; JLCPCB's C42415655 does not say which.
- **Capacitance behind U5:** its data sheet wants 20 to 100 uF, about 84 uF are on the board (e); what the cards add is not known, but it is behind U26.
- **Full load for long is not allowed** (heat, see below): firmware has to end it.
- **+5V_RR stays the longest way:** 17 mOhm from U22 to the plugs, 7 to 9 for the other legs. 41 mV at 2.5 A, less than 1 %.
- **Pairs:** the CM5's data sheet asks for 0.15 mm within a pair; ours differ by up to 0.9 mm on PCIe (about 6 ps of a 200 ps bit).

First start of a built board, before the module and the cards are plugged in: supply with 7.4 V and 0.5 A limit, measure 5 V, 3.3 V and 1.0 V; then raise the voltage at
R130/R131, R143/R144 and R135/R136 (guards) and see them open; only then module, last the cards.

Repaired on 2026-12-31 in the circuit:

- **U5** was a TPS56837H, whose output range starts at 4 V. Now a TPS56637 (0.6 to 13 V, 6 A) with 2.2 uH.
- **The robot did not go off after a shutdown:** the IMU's interrupt line, high from the board's 3.3 V, kept the switched-off module at 2 V, and that kept the converters on.
  The simulation had hidden it: its comparators jumped by themselves. 5.1 k in the line (R142).
- **The simulation of a short circuit at a leg stopped at the short circuit** and printed the values from before it. Runs that stop early are errors now; the result (leg off after 7 ms) is the same.
- **Neck at U25's output:** all of the module's current (5 A) left the chip at one 0.3 mm high pin end. The other end now takes a part over layer 3
  (`BOTH_ENDS` in `make_board.py`).
- Charger: 2 x 22 uF at its BAT pins (about 17 uF at 8.4 V, 10 wanted). R6 47 instead of 39 ohm. USB port 0.84 to 0.99 A (since 2027-01-01 1.16 to 1.34 A for both sockets together), a resettable fuse for the lights' plug.
  2N7002 replaced by AO3400A, which is specified for 2.5 V at its gate.

Repaired on 2026-12-31, all found by adding the ways between chips and coils to `simulate_layout.py` (KiCad's check only sees whether
something is connected, not how thin):

- PMID was cut by two signals. PI_SW and V33_SW had been cut to rests of 0.1 mm by fast pairs, SRV_SW was very narrow. Now each has a wide area
  of its own on the lower side in which no other trace or via may lie (`SWITCH` in `make_board.py`), coils and bootstrap capacitors moved for it.
- `simulate_layout.py` itself cut diagonal traces (1634 of 8945) and called these ways open. Repaired.

Changed on 2027-01-01:

- **Two USB 3 sockets** (J51) instead of one and a small USB 2 plug (J52). The module has two USB 3 ports, each socket gets its own. They share U14: about 1.2 A together,
  less than the 1.6 A of a Raspberry Pi 5 with its 5 A supply.
- **The battery's current is measured** (U28, INA238): the voltage across the main fuse F1, no further resistor in the way. F1's resistance differs from piece to piece and grows with its
  temperature (5.6 mOhm cold): good for telling a load from a lost contact, not for counting charge before it is calibrated.
- **The controller outlives the battery by 16 ms** instead of 5 (D15, C160): time to write down the last moment.
- **VBUS_OUT and +5V_EXT had been cut by signals** while the board was routed again: 0.78 V lost on the way to USB, and KiCad's check found nothing wrong. Now no signal may enter their
  ways (`UNCUT` in `make_board.py`). After every new routing look at `simulate_layout.py`.

## Layout

Six layers, JLC06161H-3313: parts and signals outside, ground on 2 and 5, supplies and some signals on 3 and 4.
Traces 0.1 mm at least, vias 0.4/0.2 mm, fast pairs 89 and 100 ohm. To build it again:

```
KP=$K/Frameworks/Python.framework/Versions/Current/bin/python3      # K = KiCad.app/Contents
$KP make_board.py place $K/SharedSupport && $KP make_board.py power && $KP make_board.py route
python3 make_production.py $K
```

After a change of circuit or placement `planes.json` and `routes.json` have to be found anew (`make_planes.py`, `make_routes.py`,
`router.cpp`; hours on 12 cores from nothing). After a small change:

```
python3 make_routes.py mend copper.json                  # copper.json without routes: takes out what is in the way now
python3 make_routes.py board copper.json b.txt && python3 make_routes.py start b.txt start.txt
ROUTES=start.txt ./router b.txt SEED SECONDS > r.txt     # starts from the old traces, a minute; try several seeds
python3 make_routes.py take b.txt r.txt copper.json && python3 make_routes.py wide copper.json
```

- **Many vias lie in pads.** They must be filled and capped (JLCPCB calls it POFV); ask for the price.
- **The module's plugs:** no part may stand in their 22.6 x 3.8 mm; `make_board.py place` stops if one does. The length is that of
  Hirose's DF40HC with the same pattern: compare it with Amphenol's drawing 10164227 before ordering.
- **Accepted by eye:** low parts under the module, plugs side by side, the solder rings of the two card spacers, fifteen pairs
  of parts closer than the library likes (`HARMLESS` and `NARROW` in `make_production.py`), two pairs of vias with 0.247
  instead of 0.25 mm between the holes.
- The controller's crystal is about 12 mm away from its pins. That works as a rule, closer would be better.

## To check before ordering

- Length of the standoffs: the Hailo and the parts below the board must clear the legs in every pose.
- F1's clip: height, breaking capacity at 8.4 V, and its body stands about 0.2 mm from the solder rings of the battery plug and from Q1.
- Heights under the module (4 mm connectors) and under both M.2 cards (e).
- Current of one leg while standing up: the 2.56 A limit is a guess.
- Plug of the battery pack (which end is plus) and whether the pack has its own
  protection. Without a temperature sensor at J3 the charger does not start.
- PCIe switch: use of REXT_GND, clock levels from the CM5.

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
       +-- I2C -- servo microcontroller -- 12 servo signals, 4 leg currents, fuses on/off; 12 servo currents over I2C
       |     +-- buffer -- plugs for OLED and more
       +-- I2C -- IMU BNO086 (interrupt) ------+-- 3.3 V of their own,
       +-- I2C -- distance sensor VL53L8CX ----+   switched by GPIO23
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
| 5 V, twice | 8 A buck, TI TPS56837H (4.5-28 V in) | computer 5.3 A worst case, see below; the same part for the servos |
| 3.3 V | 6 A buck, TI TPS56637 | same package, may go below 4 V |
| Guards | 3 x TI TPS259470L, as in the legs | a broken converter must not reach module and cards |
| Leg fuses | 4 x TI TPS25947 | limit adjustable 0.5-6 A, tells the current on a pin |
| Charger | TI BQ25887 | two cells from 5 V USB-C, balances them; protection must be in the pack |
| Servo signals | RP2350B | exact pulses, 8 analog inputs (leg currents, A0-A3, battery), relaxes the servos if the computer hangs |
| Supply of the sensors | TI TLV75533P, 0.5 A | can be switched off, then empties its output |
| I2C buffer | TI TCA4307 | frees a blocked bus by itself |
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

## Measured: today's pack while the robot sits

`spikes/battery/`, 2026-12-31 and 2027-01-01, last table of `simulate_power.py`. With all servos plugged in and no command, a
quarter of the readings were for 17 minutes more than 0.15 V below the resting voltage (typically 0.23 V, at most 0.50 V); without
servos 1 %. One jammed servo (0.7 to 0.8 A from the pack) explains that only if pack, wires and plug have about 0.3 ohm together,
two servos with about 0.15 ohm. The current was not measured, so this is a limit, not the cause.

## Simulated: servos at full load

`python3 simulate_power.py` prints first where each number comes from. **None of the model's numbers is measured yet:** the pack's resistance and the stall current
(0.85 to 1.1 A per servo) are from shops, wires, a servo's time to speed and the chips' warming are estimated. The copper is from
`resistance.json`, without the ground's.

- **Good pack (4.0 V per cell), computer at 12 W:** all twelve starting at once ask for more than the converter gives.
  The servos' 5 V falls to 4.8 V for a moment at 0.9 A per servo, to 3.9 V at 1.1 A (3.8 V at the plugs). The computer has its own 5 V and does not notice.
- **Time between the legs while standing up** (1.1 A): 10 ms 4.6 V, 20 ms 4.9 V, from 30 ms on 5.0 V (4.9 V at the plugs). 40 ms leaves a reserve
  for a servo that takes twice as long to get to speed (4.9 V, 4.7 V at the plugs): the controller has to do that. Pack, capacitors and
  their ESR hardly matter, the converter's limit does.
- **Walking:** the same short dips, 4.8 V at 0.9 A and 4.0 V at 1.1 A per servo. The battery gives 9 A in peaks, about
  5 A on average.
- **Pack nearly empty (3.4 V per cell) and the computer at 27 W:** the input falls to 5.5 V, 15 A in peaks, 8 to 14 A on
  average. The computer keeps its 5 V, but not by much, and this is too much for the 10 A fuse in the long run. The
  controller should stop the legs by input voltage before that.
- **One jammed servo is not noticed by the leg fuse** (about 1 A, it cuts at 2.56 A). The controller has to
  watch the leg currents.

**And with the robot's present pack?** `battery-20270102-walking.csv`, last lines of the output: following a person over the floor the voltage fell from 7.42 to
6.88 V on average and the robot went off after 28 s. For 2.7 to 7.8 W of servo power (not measured) that is 0.4 to 1.2 ohm of pack, wires and plug, five
to fourteen times the 0.086 ohm assumed here. At three times (0.26 ohm) the computer's converter loses its 5 V in this simulation. No board cures a worn pack; this one can
measure it (rule 5).

## Simulated: the whole circuit

`python3 simulate_board.py ~/Applications/KiCad/KiCad.app/Contents` builds the netlist from `design.py` and runs it in
KiCad's ngspice, 18 cases in half a minute. The chips are models from their data sheets, the converters are averaged
(no switching ripple), servos at 1.0 A stall current. It found two faults in the circuit, both repaired:

- **The controller never started.** The module programs it through 330 ohm at its reset pin; a switched-off module can
  hold that pin at 0.8 V. Now a transistor (Q3) resets it, GPIO16 high = reset.
- **The robot never went off.** The IMU's pull-ups fed the switched-off module through its pins; the 1.9 to 2.4 V there
  kept both converters running. Now IMU and pull-ups have a supply that ends with the module's own 3.3 V (U29), 330 ohm empty that rail and PI_KILL
  stops both converters directly (Q4).

Both assume that the module's pins conduct to its 3.3 V while it is off. Its data sheet does not say so, it only forbids
voltage at the pins before the 5 V; the circuit now works either way.

| Case | Result |
|---|---|
| switching on | 5 V after 2 ms, module's 3.3 V 15 ms, 1.0 V 20 ms, 3.3 V 21 ms |
| standing up, legs 40 ms apart | servos' 5 V at least 4.99 V, battery 10.5 A in peaks |
| standing up, all at once | servos' 5 V down to 4.1 V, computer's 5 V steady |
| cells at 3.4 V, computer, Hailo and NVMe at full load | input 5.4 V, battery 14 A in peaks, all supplies hold |
| short circuit at one leg | that leg off after 7 ms (e), the others keep 4.9 V, the computer notices nothing |
| one servo jammed | no fuse trips; the controller has to see it in that servo's current |
| one leg jammed, all three servos | 2.9 A, the computer notices nothing. After 83 ms the leg's chip holds 2.56 A (about 4.3 V left for the leg, 2 W in the chip): it need not switch off, the controller has to |
| battery's plug without contact for 0.05 ms | input falls to 4.9 V, the module keeps 4.9 V. Much longer and everything is off |
| battery's plug pulled | the 5 V converter reports it after 0.2 ms, the module is off after 1.3 ms, the controller works for 16 ms |
| forced off, and shutdown | everything below 0.5 V within 50 ms and stays off |
| IMU and distance sensor switched off and on by GPIO23 | supply, reset, interrupt and both buses at 0.00 V, nothing feeds them from behind; on again within 0.2 ms, the other 3.3 V do not notice |
| upper transistor of U3 or U5 a short circuit, 8.4 V | module at most 5.5 V, sound, USB and fan 5.6 V, 3.3 V at most 3.6 V, see "Protection" |

Fixed values (voltages, limits, measuring ranges, charger's temperature window, I2C, crystal, lights) are checked too.

The resistance of the real traces and areas is in it (`resistance.json`). At a servo plug at least 4.8 V are left with the
legs 40 ms apart, 4.7 V with a nearly empty battery and everything at full load, 4.0 V when all start at once; the module gets at least 4.97 V (4.75 needed).

Not simulated: the charger's regulation (only its set values), and the firmware, which does not exist yet: a script plays its part.

## Simulated: the layout

`python3 simulate_layout.py copper.json resistance.json` (`copper.json` from `make_board.py copper`):

| What | Result |
|---|---|
| lost on the way at full load | battery to fuse 28 mV, to the converters 64 mV, servos' 5 V 61 mV, 37 mV more to the shunts and 22 mV from there to the plug (1.1 A), module 100 mV, USB 82 mV, 3.3 V 16 mV, ground 26 mV |
| chip to coil | at most 15 mV; 11 A per mm of width at PI_SW, 8 at SRV_SW, 4 at V33_SW, 3 at PMID; 25 is the limit in the program (e) |
| busiest via | 3.3 A (battery voltage beside Q1, at 61, 24 mm), 2.8 A before the second USB port: its pairs part Q1 from U3 on the lower side, so more goes down here although two vias were added. Warm at full load, to be watched on the first board |
| fast pairs | 89 or 100 ohm, less than 1 dB lost in the copper, plus and minus at most 0.9 mm apart on PCIe data, USB 3, HDMI and camera. The CM5's data sheet asks for 0.15 mm within a pair; several miss that |
| heat while walking (e) | 6 W in the board, hottest spot 85 deg C (55 at the IMU) at 25 deg C still air |
| **heat, everything at full load for long** | **19 W, more than 200 deg C at Q1, F1 and the converters: not allowed** |

The last line is a limit of the board, not of the traces: full load is for seconds. The controller has to end it (time,
input voltage, leg current), and the fan should blow over the converters. The heat model is simple (no radiation details, no
case, no module cooler): good for comparing, not for degrees.

`resistance.json` holds two kinds of values. `+5V_PI` and so on: the voltage a part loses with everything on, divided by its own current; `simulate_board.py`
needs that, but a part with a small current gets a large number (J45: 0.3 ohm). `+5V_PI alone`: the way itself with no other load, 1 to 27 mOhm. Compare traces with the second.

The pairs are checked by formula, not with a field solver: no reflections at vias and plugs, no eye diagram.

## Cost

`python3 make_bom.py` writes `bom.csv` for quotes: 87 part types (407 parts, with the module's two plugs) by machine, 33 through-hole parts by
hand. Fewer types and cheaper parts, without losing a function:

- One 100 nF (50 V), one 10 uF (25 V), one 22 uF, one 30.1 k, one 100 k, 330 Ohm also in the servo signals.
- Coils of the 5 V converters: TDK SPM7054VT-4R7M-D instead of Coilcraft XAL7070, about 0.6 instead of 6.9 USD
  (LCSC, one piece, 2026-12-30). It saturates at 11.2 A (-20 %), the converter cuts at about 9.6 A; 7.8 A for
  40 K warmer. Coils for 0.2 USD saturate at 8 to 9 A: too little for the servos.
- 22 uF: Samsung CL31A226KAHNNNE instead of Murata, same size and voltage.

Not found at LCSC on that day, so they come from DigiKey or Mouser: PCIe switch, IMU, L4, L6, USB 3 socket. TPS259470L
was nearly sold out there; the A version has the same pins but switches on again by itself. The M.2 sockets were
listed with another ending than -6: compare the drawings before taking one. Not saved on: 6 layers, and the review.

## What the failures of 2026-12-31 ask for

With the Fusion HAT+ the robot went off again and again within a week, and it took hours to look for one bad servo or contact.

| Seen on the robot | This board |
|---|---|
| a servo pulls the computer's 5 V down with it | cannot happen: two converters, they meet only at the battery |
| twelve servos to choose from | current of every leg; the controller names the servo (rule 2) |
| off, and no trace of why | the controller writes it down, with the battery's current and the last milliseconds (rule 3) |
| off while only sitting there | the same log tells the two causes apart: much current while the voltage falls = something on the board or a servo, none = pack, its protection or the plug |
| channel 9 trembles, better after plugging it in again | test for loose contacts (rule 2). Fix the servos' cables to the standoff beside each group of plugs |
| NVMe gone, camera upside down after a dip | computer, NVMe and camera do not hang on the servos' 5 V |
| knee and hip mixed up | the joint is printed at each plug: 9K 10T 11H = knee, thigh, hip |
| does a fuse have to be soldered? | no. The legs' and the guards' chips are switched on again (off and on), F2 recovers by itself, F1 (10 A, at the battery) sits in a clip |

Rules for the controller's firmware (not written yet):

1. **Jammed servo:** a servo (or a whole leg) above its usual current for longer than a movement takes: relax its three servos, then switch the leg off, tell the computer,
   sit down with the others. The chips do not do that (see above). Thresholds and times have to be measured.
2. **Test of the servos**, robot lifted: move one after the other by some degrees and watch its leg's current. No rise = no contact or dead,
   much more than the same joint of the other legs = jammed or stiff. While walking the twelve currents say it without a test (see "Current of every servo").
3. **Black box:** once a second into the flash U9, in a ring: lowest input voltage, highest current of each leg, commands, which leg was off. The controller runs
   from the battery, so only a lost battery contact stops it: a gap in the log without a shutdown before it means plug, pack or F1.
   Also in the log: charger plugged or unplugged, and the lowest input voltage U28 saw in between, not a sample per second.
   **Last entry:** keep battery voltage (also in front of the converters, U28) and current of the last 20 ms in memory, one value per millisecond. When PG_PI falls, write them at once into a page of U9 that
   was erased before; a page takes some milliseconds at most, 16 are there. Switch off the lights and the charger first.
4. **After such a gap** the computer stays off until the button is pressed. Starting it again by itself (EN_PI) is possible, the legs always stay off.

The board cannot bridge a loose battery plug: for 5 ms at 12 W some 3 mF would be needed. Hence the XT30.

## What the failures up to 2027-01-02 ask for

| Seen on the robot | This board, changed on 2027-01-02 |
|---|---|
| after an undervoltage the IMU held its I2C bus low. Its reset and switching the robot off at the charger did not help, ten seconds without 3.3 V did | IMU and distance sensor have their own 3.3 V (U29), GPIO23 low switches it off. All their pull-ups hang on it, so nothing keeps them alive from behind. This replaces the reset line: every start is a clean one |
| on the shared bus the hung IMU cut off servo controller and display | IMU and distance sensor have a bus each (GPIO12/13, GPIO0/1). Everything on the I2C plugs and the OLED sits behind U30: held low for 40 ms it is cut off and clocked free, the controller stays reachable |
| ultrasonic sensor: one distance, soft things not heard | a socket for an 8 x 8 distance sensor above the camera; D17/D4 stay for the ultrasonic one |
| dips that the log's 2 s steps did not show, only the kernel's "undervoltage" | U28 measures every 50 us to 4 ms, the controller keeps the lowest value (rule 3) |
| a worn pack, guessed at for a week | the controller works out its resistance (rule 5) |
| cut at the moment of plugging or unplugging the charger, or not? | "charger plugged, unplugged" goes into the log (rule 3) |
| a badly calibrated thigh servo (10 degrees) looked like a broken one and was replaced | the current of its leg while standing tells stiff from wrongly set; calibrate first |
| vision model and detection now run on the Hailo all the time | count with its 8.25 W in the 5 V budget, not with the typical 2.5 W; cooling has to be tried with both running |

More rules for the firmware and the computer's software:

5. **Resistance of the pack:** voltage and current (U28) before and after a leg is switched on or starts to move; the quotient of the two steps, averaged, goes to the computer. Above
   0.2 ohm (e) warn, above 0.25 walk with fewer legs starting together or not at all. F1's resistance has to be calibrated for that.
6. **Hung sensor:** no answer for a second: GPIO0, 1, 5, 12 and 13 low, GPIO23 low for ten seconds, then start anew. Distance sensor and IMU go off together: the IMU's heading starts anew
   too, the map has to be told.

## Distance sensor

`J56`, 9-pin socket in the middle of the front edge, for Pololu's 3419 (VL53L8CX, 8 x 8 distances, 45 x 45 degrees, up to 4 m). The module
gets a row of **angled** pins on its long side (CORE to INT) and stands upright, chip to the front, CORE on the robot's right. Its middle is then about 16 mm above the board (e) and on the
robot's centre line, above the camera. It is plugged, so it can be replaced, and the robot works without it.

- On the module, join `SPI/I2C` to the `GND` beside it, or it does not speak I2C.
- Its view opens by up to 29 degrees to each side: what stands 20 mm in front of it has to stay below 5 mm over the board. **Check the camera and its
  holder on the robot before ordering.** The camera itself does not see the module as long as it does not see the board's edge.
- No interrupt line, every GPIO is taken: software asks, at 15 pictures a second that is enough. Bus 400 kHz (the pull-ups are too weak for 1 MHz).
- 3.3 V from U29; the maker wants 3.2 V at least, 3.28 V arrive in the simulation.
- Plugged in the wrong way round it gets no supply. Its pins and the current of its laser are 5 mm from the IMU: compare the compass with and without it.
- Another maker's module has other pins. The software is missing, as for `hardware/tof_adapter`.

## Current of every servo

Added on 2027-01-02: thigh servos are what fails on this robot, and its simulations only calculate servo currents, nobody has measured one.
Each leg has an INA3221 (U31 LR, U32 LF, U33 RR, U34 RF, addresses 0x40 to 0x43) beside its plugs on the lower side, and a 10 mOhm resistor
(RS0 to RS11, the number is the channel) between leg fuse and every servo's 5 V pin.

- **What it can tell:** steps of 4 mA, an offset of 8 mA at most (measure it with the legs switched off and subtract it), up to 16 A. So a servo that
  holds, one that turns and one that is jammed are told apart. Torque follows from it only after calibrating.
- **What it costs the servo:** 11 mV in the resistor and 4 to 22 mV in its own trace at 1.1 A (jammed). In the simulation at most 0.03 V less at the plugs than before.
- **Only the resistor is measured:** two copper taps under its body (`SHUNT_0805_KELVIN` in `make_library.py`) lead to the chip, not the pads that carry the current.
- **Bus:** the charger's, 400 kHz. All twelve values take about 1.5 ms (calculated), so 50 times a second is no problem. U28 moved to 0x44 for it. They hang on the controller's own
  3.3 V: 0.35 mA each, so the firmware has to put them to sleep when the robot is off.
- The leg's fuse still gives its own current signal: faster, and the two can be compared.
- Price on 2027-01-02: chip 0.93 to 2.36 USD for one (listings differ), resistor about 0.02 USD: **about 4 to 10 USD a board**, without extra assembly fees.
- Not written: the firmware, and what counts as "tired". That needs recordings of healthy servos first.

## Battery

XT30 (15 A) and the usual 3-pin balance plug (JST XH), of which only the middle pin is connected. Today's pack has
one JST XH plug for everything, rated for 3 A: enough for the Fusion HAT+ (5 V / 5 A for Raspberry Pi and servos
together, about 3.6 A from the pack), not for this board.
**The pack in the robot does not fit this board:** it is closed and has two wires, the middle contact of its plug is empty. The charger BQ25887 needs the middle of the two cells. A new pack is part of this board.

Pack: 2 x Molicel INR18650-P28A in series (2800 mAh, 35 A, 46 g each), welded, with a 2S protection board of
20 A (one connection for charging and discharging), side by side about 38 x 70 mm and below 20 mm high if the
protection board sits at the end. A temperature sensor (103AT, 10 k) on the cells for J3, or it does not charge.
The way from the pack may have about 0.13 ohm in all (the model has 0.086). With three times as much (0.26 ohm) the computer
loses its 5 V in the simulation when the robot stands up, also with the legs 40 ms apart: measure the pack before the first
start. The pack ordered for today's robot (AOLIKES 2S1P, 2600 mAh, XH 3P) is not meant for this board.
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
  bus, away from the servo controller. Speaker and fan are magnets too: not next to it.
- Whatever hangs has to be switched off by software, with its pull-ups, and must not share a bus with the servo controller.
- A plug for an external BNO085 board stays as a fallback.

## Software

- `picrawler/board.py`: a third board beside Robot HAT and Fusion HAT+ (12
  channels, -90..90 degrees to 500..2500 us as now), found by its ID EEPROM.
- Firmware of the servo microcontroller: small, but new.
- New: servo and leg currents to MQTT, an alarm for a jammed servo, a warning for a tired one.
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
2. (Dropped on 2026-12-31: a servo board beside today's Pi. Its draft is in the git history, commit 8fd6b5b.)
3. Computer board with 40-pin header: CM5, PCIe switch, Hailo, NVMe, own 5 V.
   6 layers (e), PCIe as 90 ohm pairs. If it fails: today's Pi and Raft.
4. Everything on one board, with the parts of 3 that have proven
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
