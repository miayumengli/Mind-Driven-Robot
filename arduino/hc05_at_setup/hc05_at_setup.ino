// Created: 2026-03-23    Final version: 2026-03-23
// Dates are Mia's local time (US Eastern), from the phase 1 chat history.
// Saved as a file 2026-12-09 from a code snippet in the chat.
/*
 * HC-05 AT-mode passthrough — one-time setup for pairing with MindWave Mobile 2
 *
 * 1. Hold the HC-05 button while powering it on (LED blinks slowly = AT mode).
 * 2. Upload this sketch to the Nano 33 BLE Sense Rev2.
 * 3. Open Serial Monitor at 9600 baud, line ending "Both NL & CR".
 * 4. Enter, one at a time:
 *      AT
 *      AT+ROLE=1
 *      AT+CMODE=0
 *      AT+UART=57600,0,0
 *      AT+PSWD=0000
 *      AT+BIND=XXXX,XX,XXXXXX     <- your MindWave's Bluetooth address
 *      AT+RESET
 * 5. Power-cycle the HC-05 without holding the button. It fast-blinks while
 *    searching, then double-blinks once connected to the MindWave.
 * 6. Upload mindwave_spike_ei.ino again.
 */

void setup() {
  Serial.begin(9600);
  Serial1.begin(38400);  // HC-05 AT-mode baud
}

void loop() {
  if (Serial.available())  Serial1.write(Serial.read());
  if (Serial1.available()) Serial.write(Serial1.read());
}
