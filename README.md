# vr-therapy-haptics
A closed-loop research prototype for virtual reality exposure therapy

A closed-loop research prototype for virtual reality exposure therapy. It plays a fear-of-heights scene (a glass elevator whose floor opens), estimates the patient's arousal from heart rate and skin conductance, and moves the exposure up or down to keep arousal inside a target window. A separate safety monitor can interrupt exposure and start a recovery phase, and phone vibration (over WebSocket) gives the patient haptic cues.

Status
-The controller, safety monitor, dashboard, phone haptics and reports are implemented and tested with a simulated patient.
-Hardware mode (ESP32 + MAX30102 pulse sensor + GSR) was developed and run on real sensors; the board later failed, so all reported results use the simulated patient. The firmware and serial integration are included.

