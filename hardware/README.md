# Hardware: building the wrist sensor

A step-by-step guide for the wearable (Madison's subsystem), from a breadboard
on a desk to a sealed wristband that records a full night and gives the web app
a CSV file. It also has a starter program for the ESP32.

**Status: a plan and a starting point, not tested on real hardware yet.**
The parts, pins and 50 Hz rate come from the Project Proposal (section 2.2).
Anything marked *suggested* is an idea for the team to decide on, not a decision.

| File | What it is |
|---|---|
| `README.md` | This guide |
| `firmware/sleep_logger/sleep_logger.ino` | Starter program for the ESP32: reads the MPU-6050 at 50 Hz and prints the CSV the app reads (stages 1 and 2 below). **Not yet tested on real hardware.** |
| `figures/breadboard_wiring.svg` | The wiring drawing below |

## 1. The breadboard prototype (from the proposal)

![Wiring: MPU-6050 VCC to ESP32 3V3, GND to GND, SDA to GPIO 21, SCL to GPIO 22](figures/breadboard_wiring.svg)

| MPU-6050 pin | ESP32 pin | Wire | Job |
|---|---|---|---|
| VCC | 3V3 | red | 3.3 V power |
| GND | GND | black | ground |
| SDA | GPIO 21 | yellow | I²C data |
| SCL | GPIO 22 | blue | I²C clock |
| INT | GPIO 27 | *optional* | "new reading ready" signal; the starter program does not need it |

The USB cable powers the ESP32, loads the program from the Arduino IDE, and
carries the readings to the computer.

## 2. The finished wearable

Once the breadboard works, the computer is replaced by a battery, a memory card
and a Bluetooth (BLE) link, all inside a closed case on a strap. Dashed boxes
are suggestions.

```mermaid
flowchart LR
    subgraph CASE["Inside a nonconductive case on a wrist strap"]
        BAT["LiPo battery<br/>rechargeable"] --> CHG["Charger + protection<br/>S.6, S.7"]
        CHG --> SW["Power switch"]
        SW --> ESP["ESP32<br/>timing, buffering,<br/>battery watch, BLE"]
        CHG -.->|"battery level to ADC<br/>S.8, S.10"| ESP
        IMU["MPU-6050<br/>6 channels, 50 Hz"] -->|I²C| ESP
        BTN["Button + status LED<br/>U.2, U.3"] --> ESP
        ESP -->|SPI| SD["microSD card<br/>F.16, F.17"]
    end
    ESP -.->|"BLE, F.19 to F.22"| PH["Phone or computer<br/>checks parts, saves CSV"]
    PH -->|upload| APP["Web app<br/>sleep stages + report"]

    classDef sugg stroke-dasharray: 6 4
    class CHG,SW,BTN,SD sugg
```

## 3. The order to build it in

Each stage has a check to pass before starting the next.

| # | Stage | Check before moving on | Requirements |
|---|---|---|---|
| 1 | **Wire the breadboard and read the sensor.** Upload `sleep_logger.ino`, open the Serial Monitor at 115200. | Lying flat and still: `az` about 1.0 (or -1.0), `ax` and `ay` near 0, the gyroscope near 0. | F.14 |
| 2 | **Timing and units, then try the app.** 50 lines per second, timestamps in seconds, g and °/s (the starter program does this). Save 30 minutes as a CSV (section 5) and upload it. | The app accepts the file and shows no "slow recording" or "gaps" warning. | F.14, F.15 |
| 3 | **Add storage.** A microSD card on SPI. Keep one minute in memory, then write it to the card. Save the session's start and end times. | Pull the power mid-recording: at most one minute is lost, and the file is marked incomplete. | F.16, F.17, F.18 |
| 4 | **Run on a battery.** LiPo cell, charger with protection, power switch, and a voltage divider so the ESP32 can read the battery level. | A full 10-hour recording on one charge. Low battery blinks the LED; critical battery saves the file and shuts down. | F.16, S.8, S.10 |
| 5 | **Send the night over Bluetooth.** Numbered chunks, each with a checksum. The receiver asks again for missing or damaged chunks and can resume after a dropout. The device erases its copy only after the whole file is confirmed. | An 8-hour file arrives complete in under 10 minutes from 5 meters away. | F.19 to F.22, S.4 |
| 6 | **Put it in a case on a strap.** Light, nonconductive case, parts held still, adjustable strap, the sensor pointing the same way on the wrist every night. Never charge it while it is worn. | Wear it for a night: nothing loose, no warm spot, comfortable enough to sleep in. | S.6, S.7, S.9 |
| 7 | **Compare with a reference device.** Record a few nights while also wearing a consumer sleep tracker, and run both through the web app. Our device is in no training set, so this is how we learn whether its results hold up. | The same night gives a similar sleep time and timeline on both. | System test |

## 4. Four sums to check early

These decide which parts to buy. They are rough: measure on the prototype.

| What | Sum | Result | What it means |
|---|---|---|---|
| Storage for 10 hours | 50 readings/s × 36,000 s × 16 bytes (six 2-byte channels + a 4-byte time) | **about 29 MB** | A typical ESP32 has only 4 MB of flash, so a microSD card is needed. Save binary on the device and make the CSV on the computer. |
| Bluetooth speed for F.22 | 8-hour file (about 23 MB) ÷ 600 s | **about 38 KB/s** | ESP32 Bluetooth speed depends a lot on its settings (packet size, connection interval). Measure it on the breadboard before building the rest. |
| Battery | about 50 mA average (a guess, radio off) × 10 h | **about 500 mAh** | A cell around twice that leaves room. Measure the real draw first. |
| Memory buffer for one minute | 60 s × 50 readings × 16 bytes | **48 KB** | Fits easily in the ESP32's few hundred KB of RAM, so writing once a minute (F.17) works. |

## 5. Saving a recording from the starter program

Close the Arduino Serial Monitor first (only one program can use the port).

**Mac or Linux.** Find the port name (`ls /dev/cu.*` on a Mac, `ls /dev/ttyUSB*`
on Linux), then start recording. Opening the port restarts the ESP32, so the
recording starts from 0. Press `Ctrl + C` to stop.

```bash
(stty 115200; cat) < /dev/cu.usbserial-0001 > raw.txt
```

The ESP32 prints a few start-up lines before the CSV. Keep only the part from
the header line on:

```bash
sed -n '/^timestamp,/,$p' raw.txt > night.csv
```

**Windows.** In PuTTY choose *Serial*, the COM port and speed 115200. Under
*Session → Logging* choose *All session output* and a file name. Afterwards,
open the file in Notepad and delete every line above `timestamp,ax,ay,az,gx,gy,gz`.

Then upload `night.csv` in the web app. Only record yourself or teammates who
agree. Git ignores every `.csv` file, so recordings never reach GitHub.

## 6. Firmware settings and why

| Setting | Value | Why |
|---|---|---|
| Sample rate | 50 Hz (`SMPLRT_DIV` = 19) | F.14. With the filter on, the chip runs at 1 kHz, and 1000 / (1 + 19) = 50. |
| Built-in low-pass filter | `DLPF_CFG` = 4 (about 20 Hz) | Removes shaking faster than 25 Hz, which 50 readings per second cannot capture and would otherwise show up as fake slow movement. |
| Timing | The sensor's "reading ready" flag | The sensor's own clock sets the pace, so readings stay evenly spaced. A missed reading shows as a gap in the timestamps, which the app finds and skips. |
| Ranges | ±4 g and ±500 °/s | Plenty for a wrist in bed while keeping small movements precise. |
| Units in the CSV | g and °/s, 4 decimals for acceleration | What the app expects ([docs/CSV_FORMAT.md](../docs/CSV_FORMAT.md)). Sleep movements are tiny, so fewer decimals would hide them. |

What the finished firmware does, from the proposal's state diagram:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Recording: button
    Recording --> Saved: button
    Recording --> Saved: battery critical (marked incomplete)
    Saved --> Sending: phone or computer in range
    Sending --> Sending: resend missing or damaged parts
    Sending --> Idle: whole file confirmed, copy erased
```

## Where this comes from

The parts (MPU-6050, ESP32), the four wires, the Arduino IDE, the 50 Hz rate,
the battery, storage, case and strap are from the Project Proposal, section 2.2.
The requirement numbers (F.14 to F.22, S.4, S.6 to S.10) are from section 2.1.
The charger, power switch, microSD card, button and LED, GPIO 27, the
measuring ranges and the four sums are suggestions. Madison owns the hardware
subsystem and makes the final choices.
