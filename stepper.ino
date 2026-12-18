
#include <Wire.h>
#include "MAX30105.h"
#include "heartRate.h"
#include <math.h>

MAX30105 particleSensor;

// ESP32 pins
const int GSR_PIN = 34;
const int SDA_PIN = 21;
const int SCL_PIN = 22;

// Pulse detection
const long FINGER_THRESHOLD = 50000;
const unsigned long SAMPLE_INTERVAL_MS = 500;
const unsigned long MIN_IBI_MS = 300;   // 200 BPM maximum
const unsigned long MAX_IBI_MS = 2000;  // 30 BPM minimum

// Heart-rate smoothing
const int HR_BUFFER_SIZE = 4;
float hrBuffer[HR_BUFFER_SIZE];
int hrIndex = 0;
int hrCount = 0;

float currentHR = 0.0;
unsigned long lastBeatTime = 0;
unsigned long lastOutputTime = 0;

// Store recent beat-to-beat intervals for approximate RMSSD
const int IBI_BUFFER_SIZE = 20;
float ibiBuffer[IBI_BUFFER_SIZE];
int ibiCount = 0;
int ibiIndex = 0;

float calculateRMSSD() {
  if (ibiCount < 3) {
    return 0.0;
  }

  float sumSquaredDifferences = 0.0;
  int differences = 0;

  for (int i = 1; i < ibiCount; i++) {
    float difference = ibiBuffer[i] - ibiBuffer[i - 1];
    sumSquaredDifferences += difference * difference;
    differences++;
  }

  if (differences == 0) {
    return 0.0;
  }

  return sqrt(sumSquaredDifferences / differences);
}

void addIBI(float intervalMs) {
  if (ibiCount < IBI_BUFFER_SIZE) {
    ibiBuffer[ibiCount++] = intervalMs;
  } else {
    // Shift older intervals out
    for (int i = 1; i < IBI_BUFFER_SIZE; i++) {
      ibiBuffer[i - 1] = ibiBuffer[i];
    }
    ibiBuffer[IBI_BUFFER_SIZE - 1] = intervalMs;
  }
}

void addHeartRate(float bpm) {
  hrBuffer[hrIndex] = bpm;
  hrIndex = (hrIndex + 1) % HR_BUFFER_SIZE;

  if (hrCount < HR_BUFFER_SIZE) {
    hrCount++;
  }

  float total = 0.0;
  for (int i = 0; i < hrCount; i++) {
    total += hrBuffer[i];
  }

  currentHR = total / hrCount;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);  // ESP32 ADC: nominal range 0-4095
  pinMode(GSR_PIN, INPUT);

  Wire.begin(SDA_PIN, SCL_PIN);

  // Wait for the MAX30102 to be detected
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("# ERROR: MAX30102 not detected. Check wiring.");
    while (true) {
      delay(1000);
    }
  }

  // Configure the optical sensor
  particleSensor.setup(
    60,    // LED brightness
    4,     // sample average
    2,     // Red + IR LEDs
    100,   // sample rate
    411,   // pulse width
    4096   // ADC range
  );

  particleSensor.setPulseAmplitudeRed(0x0A);
  particleSensor.setPulseAmplitudeIR(0x1F);
  particleSensor.setPulseAmplitudeGreen(0);

  Serial.println("# PHASE-VR sensor reader ready");
  Serial.println("# Place a finger gently over the MAX30102 sensor.");
}

void loop() {
  unsigned long now = millis();

  // Read optical signal from MAX30102
  long irValue = particleSensor.getIR();

  if (irValue > FINGER_THRESHOLD) {
    if (checkForBeat(irValue)) {
      if (lastBeatTime != 0) {
        unsigned long interval = now - lastBeatTime;

        if (interval >= MIN_IBI_MS && interval <= MAX_IBI_MS) {
          float bpm = 60000.0 / interval;

          addIBI((float)interval);
          addHeartRate(bpm);
        }
      }

      lastBeatTime = now;
    }
  } else {
    // No finger detected; wait for a new valid pulse
    lastBeatTime = 0;
    currentHR = 0.0;
    hrCount = 0;
    hrIndex = 0;
    ibiCount = 0;
  }

  // Send one data row every 500 ms
  if (now - lastOutputTime >= SAMPLE_INTERVAL_MS) {
    lastOutputTime = now;

    int gsrADC = analogRead(GSR_PIN);
    float hrvRMSSD = calculateRMSSD();
    Serial.print("D,");
    Serial.print(currentHR, 1);
    Serial.print(",");
    Serial.print(gsrADC);
    Serial.print(",");
    Serial.print(hrvRMSSD, 1);
    Serial.println(",0");
  }

  delay(5);
}
