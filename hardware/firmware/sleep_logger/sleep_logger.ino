/*
  sleep_logger.ino - starter program for the wrist sensor (stages 1 and 2 in
  hardware/README.md).

  What it does:
    - Sets up the MPU-6050 to measure 50 times per second, with its built-in
      low-pass filter on.
    - Every time the sensor has a new reading, prints one line of CSV over USB,
      in exactly the format the web app reads (docs/CSV_FORMAT.md):

        timestamp,ax,ay,az,gx,gy,gz
        0.0200,0.0121,-0.0045,0.9987,0.42,-0.31,0.05

      timestamp in seconds since the start, acceleration in g, rotation in
      degrees per second.

  What it does NOT do yet (later stages in the README): save to a microSD
  card, run on a battery, send over Bluetooth, start/stop with a button.

  STATUS: NOT YET TESTED ON REAL HARDWARE. It was written from the MPU-6050
  register map and the wiring in the Project Proposal (section 2.2). The first
  person to run it should check stage 1 in the README (still sensor reads
  about 1 g) before trusting the numbers.

  Wiring (Project Proposal, section 2.2):
    MPU-6050 VCC -> ESP32 3V3
    MPU-6050 GND -> ESP32 GND
    MPU-6050 SDA -> ESP32 GPIO 21
    MPU-6050 SCL -> ESP32 GPIO 22
  The INT pin is not needed: the program asks the sensor whether a new
  reading is ready, so the sensor's own clock sets the pace.

  How to use it:
    1. Arduino IDE: install the "esp32" boards (Boards Manager), choose your
       ESP32 board and port, then Upload.
    2. Open the Serial Monitor at 115200 baud. You should see the header line,
       then 50 lines per second.
    3. To save a recording to a file, see "Saving a recording" in the README.
*/

#include <Wire.h>
#include "esp_timer.h"   // esp_timer_get_time(): microseconds since boot, 64-bit (never wraps in practice)

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

const int SDA_PIN = 21;            // from the Project Proposal
const int SCL_PIN = 22;
const long SERIAL_BAUD = 115200;   // 50 lines/s x about 55 characters = about 2,750 characters/s; 115200 baud carries about 11,500

// MPU-6050 address on the I2C bus. 0x68 is the usual one; it is 0x69 if the
// module's AD0 pin is connected to 3.3 V.
const uint8_t MPU_ADDR = 0x68;

// Measuring ranges. A wrist in bed rarely goes past these, and a smaller range
// keeps small sleep movements precise. If readings ever sit stuck at the
// edge (about 4 g or 500 deg/s), pick the next range up and change the scale too.
//   accel: 0x00 = +-2 g (16384 per g), 0x08 = +-4 g (8192 per g), 0x10 = +-8 g (4096 per g)
//   gyro:  0x00 = +-250 deg/s (131 per deg/s), 0x08 = +-500 deg/s (65.5 per deg/s)
const uint8_t ACCEL_RANGE = 0x08;
const float ACCEL_PER_G = 8192.0;
const uint8_t GYRO_RANGE = 0x08;
const float GYRO_PER_DEG_S = 65.5;

// ---------------------------------------------------------------------------
// MPU-6050 register numbers (from the MPU-6050 register map document)
// ---------------------------------------------------------------------------

const uint8_t REG_SMPLRT_DIV   = 0x19;  // sample rate = 1000 / (1 + this), when the filter is on
const uint8_t REG_CONFIG       = 0x1A;  // built-in low-pass filter
const uint8_t REG_GYRO_CONFIG  = 0x1B;
const uint8_t REG_ACCEL_CONFIG = 0x1C;
const uint8_t REG_INT_ENABLE   = 0x38;
const uint8_t REG_INT_STATUS   = 0x3A;  // bit 0 = a new reading is ready; reading this register clears it
const uint8_t REG_DATA_START   = 0x3B;  // 14 bytes: accel x,y,z, temperature, gyro x,y,z
const uint8_t REG_PWR_MGMT_1   = 0x6B;
const uint8_t REG_WHO_AM_I     = 0x75;

// ---------------------------------------------------------------------------
// Small helpers for talking to the sensor
// ---------------------------------------------------------------------------

void writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// Reads `count` bytes starting at `reg`. Returns false if the sensor did not answer.
bool readRegisters(uint8_t reg, uint8_t *buffer, int count) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {   // false = keep the bus for the read that follows
    return false;
  }
  if (Wire.requestFrom((int)MPU_ADDR, count) != count) {
    return false;
  }
  for (int i = 0; i < count; i++) {
    buffer[i] = Wire.read();
  }
  return true;
}

// Two bytes (high, low) from the sensor make one signed 16-bit number.
int16_t toInt16(const uint8_t *bytes) {
  return (int16_t)((bytes[0] << 8) | bytes[1]);
}

// ---------------------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------------------

int64_t startMicros = 0;   // time of the first reading; timestamps count from here

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(500);   // give the Serial Monitor a moment to connect

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);   // fast I2C (400 kHz), so each read takes well under 1 ms

  // Is the sensor there? Genuine MPU-6050s answer 0x68. Some clone modules
  // answer something else but still work, so this only warns.
  uint8_t who = 0;
  if (!readRegisters(REG_WHO_AM_I, &who, 1)) {
    Serial.println("ERROR: no answer from the MPU-6050. Check the four wires and the 3.3 V power.");
    while (true) { delay(1000); }   // stop here; press the board's reset button after fixing it
  }
  if (who != 0x68) {
    Serial.printf("WARNING: the sensor says it is 0x%02X, not 0x68. It may be a clone; carrying on.\n", who);
  }

  writeRegister(REG_PWR_MGMT_1, 0x80);   // reset the sensor to its defaults
  delay(100);
  writeRegister(REG_PWR_MGMT_1, 0x01);   // wake up, use the gyroscope's clock (steadier than the default)
  delay(100);
  writeRegister(REG_CONFIG, 0x04);       // low-pass filter at about 20 Hz: removes shaking faster than 50 readings/s can capture
  writeRegister(REG_SMPLRT_DIV, 19);     // 1000 / (1 + 19) = 50 readings per second (requirement F.14)
  writeRegister(REG_GYRO_CONFIG, GYRO_RANGE);
  writeRegister(REG_ACCEL_CONFIG, ACCEL_RANGE);
  writeRegister(REG_INT_ENABLE, 0x01);   // raise the "new reading ready" flag after each reading
  delay(100);                            // let the filter settle

  // From here on, print nothing but CSV, so the saved file is clean.
  Serial.println("timestamp,ax,ay,az,gx,gy,gz");
}

// ---------------------------------------------------------------------------
// Main loop: wait for the sensor's next reading, then print it
// ---------------------------------------------------------------------------

void loop() {
  uint8_t status = 0;
  if (!readRegisters(REG_INT_STATUS, &status, 1) || !(status & 0x01)) {
    return;   // no new reading yet; ask again
  }

  // The time is taken when the reading is collected. If a reading is ever
  // missed (for example the computer stops listening), the timestamps show a
  // gap, and the web app finds and skips it (requirement F.15).
  int64_t now = esp_timer_get_time();
  if (startMicros == 0) {
    startMicros = now;
  }

  uint8_t data[14];
  if (!readRegisters(REG_DATA_START, data, 14)) {
    return;   // a failed read becomes a gap, not a wrong number
  }

  float ax = toInt16(&data[0]) / ACCEL_PER_G;
  float ay = toInt16(&data[2]) / ACCEL_PER_G;
  float az = toInt16(&data[4]) / ACCEL_PER_G;
  // data[6] and data[7] are the chip's temperature; not used.
  float gx = toInt16(&data[8]) / GYRO_PER_DEG_S;
  float gy = toInt16(&data[10]) / GYRO_PER_DEG_S;
  float gz = toInt16(&data[12]) / GYRO_PER_DEG_S;

  double seconds = (now - startMicros) / 1000000.0;

  // 4 decimals for acceleration: sleep movements are tiny (docs/CSV_FORMAT.md
  // asks for at least 3).
  Serial.printf("%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f\n", seconds, ax, ay, az, gx, gy, gz);
}
