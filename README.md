# IMU Sleep Monitor

> **Demo version.** This is a demo of the planned web app for our Engineering
> Design 1 project (Group 3). File upload and analysis are turned off. Click
> **Try the sample night** on the live page to see example results made from
> made-up data. Nothing on the page is a real result.

The project is a wearable IMU system that monitors sleep and movement. My part is
the software. The demo shows the planned flow: a night of wrist motion goes in as a
CSV file, and the page shows:

- a sleep timeline (Awake, Light, Deep, REM), with unsure stretches marked
- the night in numbers (sleep time, sleep efficiency, awakenings, restless minutes)
- a screening result: *Typical*, *Somewhat unusual* or *Unusual night*
  (in the demo, compared with made-up example ranges, not measured on anyone)
- flagged periods, each explained in one plain sentence
- a PDF report and a JSON file to download

Live demo: https://group3-sleep-monitor-whypcy7pqmmbzirsop6aii.streamlit.app/

![The demo page after clicking Try the sample night: the demo banner, the screening result, the night in numbers and the sleep timeline](docs/figures/app_screenshot.png)

*The demo page after clicking **Try the sample night** (made-up data, not a real person).
See the [whole page](docs/figures/app_screenshot_full.png).*

> **Not a diagnosis.** Sleep stages from wrist movement alone are rough
> estimates. Anyone worried about their sleep should talk to a doctor.

**Cost: $0.** It runs on a laptop, or online for free on Streamlit Community Cloud.

## How it will work

```mermaid
flowchart TD
    W["Wrist wearable (IMU)<br/>records one night"] -->|"CSV file, later Bluetooth or WiFi"| U
    subgraph APP["Application"]
        U["Recording comes in"] --> C["Check the file"]
        C --> S["Team preprocessing<br/>5-second windows<br/>spectrograms"]
        S --> M["Team's selected model<br/>Awake, Light, Deep, REM"]
        M --> N["Night in numbers<br/>timeline, flagged periods"]
    end
    N --> O1["Results page"]
    N --> O2["PDF and JSON downloads"]
```

The demo shows the results page with a made-up sample night. The live processing will
be connected once the team selects its model and the platform (web app or phone app)
is chosen.

## Privacy

Sleep data is health data, so the app is designed to keep nothing:

- Uploads are read **in memory only** and never saved to disk.
- Nothing from the file is written to the logs. Error messages never quote the recording.
- Results stay in your own browser session only. Other visitors cannot see them.
- Each session is named by a **random 6-character code**, never by a name.
- **Clear my data** forgets the file and all results at once. Closing the tab does the same.

## CSV format

This is the planned recording format. One row per
sensor reading, with these column names on the first line.

```
timestamp,ax,ay,az,gx,gy,gz,hr
0.00,0.0121,-0.0045,0.9987,0.42,-0.31,0.05,62
0.02,0.0118,-0.0051,0.9991,0.38,-0.29,0.07,
```

- `timestamp` = seconds, counting up
- `ax, ay, az` = accelerometer (g). Always needed.
- `gx, gy, gz` = gyroscope (degrees per second). Optional: all three or none.
- `hr` = heart rate (beats per minute). Optional, and may be blank on most rows.

Any sampling rate works: every recording is converted to 50 per second
automatically.

## Install (one time)

You need Python 3.10 or newer (3.12 is what we test with). Open the **Terminal**
app and go into this folder:

```bash
cd ~/group3-sleep-monitor
```

Make a private box for this project's packages (a "virtual environment"):

```bash
python3.12 -m venv .venv
```

Turn it on. You will see `(.venv)` at the start of the line:

```bash
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

## Run the app

Every time, open Terminal, go to the folder, and run:

```bash
source .venv/bin/activate
```

```bash
streamlit run app.py
```

Your browser opens at http://localhost:8501. Click **Try the sample night**. The sample is made up by a script and is labelled as such
on the page. Upload is turned off in this demo.

To stop the app, click the Terminal window and press `Ctrl + C`.

## Next steps

- Research how commercial wearables (Fitbit, Apple Watch, Oura, Garmin) move wrist
  data into their apps and turn it into results.
- Decide how the wrist sensor connects: Bluetooth to a phone, or WiFi to a server.
- Choose between a web app and a phone app with the team.
- Connect the team's preprocessing and selected model, then test with real users.
