// Created: 2026-03-20    Final version: 2026-03-23
// Dates are Mia's local time (US Eastern), from the phase 1 chat history.
// HC-05 wiring comment changed from 3.3V to 5V on 2026-12-09.
/*
 * ═══════════════════════════════════════════════════════════════════
 * MindWave Mobile 2 → HC-05 → Arduino Nano 33 BLE Sense Rev2
 * Edge Impulse Data Collection + SPIKE Prime BLE Broadcast
 * ═══════════════════════════════════════════════════════════════════
 *
 * BLE broadcast: 2 values on channel 2
 *   data[0] = attention  × 100  (int16)  → SPIKE divides by 100.0
 *   data[1] = blink count       (int16)  → raw, resets each second
 *
 * ARCHITECTURE — 4 RTOS threads:
 *   loop()            — ThinkGear parser + CSV output
 *   ble_thread        — Mbed BLE stack events
 *   broadcast_thread  — BLE advertisement swap
 *   blink_thread      — Raw EEG spike detection at 512 Hz
 *
 * ── Wiring ────────────────────────────────────────────────────────
 *  HC-05 VCC  → Nano 5V   (Nano on USB power; 3.3V caused dropouts)
 *  HC-05 GND  → Nano GND
 *  HC-05 TX   → Nano pin 0 (RX1)
 *  HC-05 RX   → Nano pin 1 (TX1)  [optional]
 *
 * ── CSV output (13 columns) ───────────────────────────────────────
 *  timestamp_ms, delta, theta, lo-alpha, hi-alpha, lo-beta, hi-beta,
 *  lo-gamma, mid-gamma, attention, meditation, signal, blink
 *
 * ── Edge Impulse axes (skip col 1 timestamp) ─────────────────────
 *  delta,theta,lo-alpha,hi-alpha,lo-beta,hi-beta,lo-gamma,mid-gamma,attention,meditation,signal,blink
 *  Frequency: 1 Hz
 *
 * ── Serial baud: 115200 ──────────────────────────────────────────
 *  edge-impulse-data-forwarder --baud-rate 115200
 *  python record_eeg.py --port COM8 --label focused --baud 115200
 *
 * ── Serial commands ───────────────────────────────────────────────
 *  'c' — toggle CSV mode         (default: ON)
 *  'd' — toggle debug mode       (default: OFF)
 *  'r' — reset timestamp to 0
 *  'b' — toggle BLE broadcast    (default: ON)
 *  't' — print peak raw EEG value (blink threshold tuning)
 */

#include <mbed.h>
#include <BLE.h>
using namespace ble;
using events::EventQueue;

// ── Serial ports ──────────────────────────────────────────────────
#define MW_SERIAL  Serial1
#define MW_BAUD    57600
#define USB_BAUD   115200

// ── ThinkGear ─────────────────────────────────────────────────────
#define GOOD_SIGNAL_THRESHOLD  10

// ── Blink detection ───────────────────────────────────────────────
#define BLINK_THRESHOLD   500
#define BLINK_REFRACTORY  100

// ── Raw EEG ring buffer ───────────────────────────────────────────
#define RAW_BUF_SIZE  256
#define RAW_BUF_MASK  (RAW_BUF_SIZE - 1)

volatile int16_t  rawBuf[RAW_BUF_SIZE];
volatile uint16_t rawHead = 0;
volatile uint16_t rawTail = 0;

static inline void rawPush(int16_t sample) {
    uint16_t next = (rawHead + 1) & RAW_BUF_MASK;
    if (next != rawTail) { rawBuf[rawHead] = sample; rawHead = next; }
}
static inline bool rawPop(int16_t& out) {
    if (rawTail == rawHead) return false;
    out = rawBuf[rawTail];
    rawTail = (rawTail + 1) & RAW_BUF_MASK;
    return true;
}

// ── Pybricks BLE protocol ─────────────────────────────────────────
// 2 int16 values: attention + blink
// Payload structure (11 bytes):
//   [0x09][0xFF][CID_LO][CID_HI][CH]
//   [HDR_INT16][attn_lo][attn_hi]
//   [HDR_INT16][blink_lo][blink_hi]
#define CH           2
#define LEGO_CID_LO  0x97
#define LEGO_CID_HI  0x03
#define HDR_INT16    0x62
#define PAYLOAD_SIZE 11

// ── EEG state ─────────────────────────────────────────────────────
int      signalQuality   = 200;
int      attentionLevel  = 0;
int      meditationLevel = 0;

uint32_t bandDelta    = 0;
uint32_t bandTheta    = 0;
uint32_t bandLoAlpha  = 0;
uint32_t bandHiAlpha  = 0;
uint32_t bandLoBeta   = 0;
uint32_t bandHiBeta   = 0;
uint32_t bandLoGamma  = 0;
uint32_t bandMidGamma = 0;

volatile bool bandDataReady = false;

// ── Blink state ───────────────────────────────────────────────────
volatile int     blinkCount    = 0;
volatile int     blinkCountOut = 0;
volatile int16_t peakRawAbs    = 0;

// ── Timestamp ─────────────────────────────────────────────────────
unsigned long timestampOffset = 0;

// ── Mode flags ────────────────────────────────────────────────────
bool csvMode   = true;
bool debugMode = false;
bool bleEnabled= true;

// ── Session counters ──────────────────────────────────────────────
int           lastSignal    = -1;
unsigned long lastHeartbeat = 0;
unsigned long lastPacket    = 0;
bool          streaming     = false;
int           samplesLogged = 0;
int           samplesSkipped= 0;

// ── ThinkGear parser ──────────────────────────────────────────────
uint8_t parserState = 0;
uint8_t payloadBuf[256];
uint8_t payloadLen  = 0;
uint8_t payloadIdx  = 0;
uint8_t checksum    = 0;

// ── Mbed BLE ──────────────────────────────────────────────────────
static BLE&       ble_instance = BLE::Instance();
static EventQueue ble_queue;
static EventQueue broadcast_queue;
static bool       ble_ready = false;

// ─────────────────────────────────────────────────────────────────
// Build Pybricks BLE payload — 2 int16 values: attention + blink
// ─────────────────────────────────────────────────────────────────
static void fillPayload(uint8_t* buf, int16_t attention, int16_t blink) {
    buf[0]  = 0x09;          // length: 9 bytes follow
    buf[1]  = 0xFF;          // AD type: Manufacturer Specific Data
    buf[2]  = LEGO_CID_LO;
    buf[3]  = LEGO_CID_HI;
    buf[4]  = CH;

    // attention × 100 (int16 little-endian) — SPIKE divides by 100.0
    buf[5]  = HDR_INT16;
    buf[6]  = (uint8_t)(attention  & 0xFF);
    buf[7]  = (uint8_t)((attention  >> 8) & 0xFF);

    // blink count (int16 little-endian) — raw, no scaling
    buf[8]  = HDR_INT16;
    buf[9]  = (uint8_t)(blink & 0xFF);
    buf[10] = (uint8_t)((blink >> 8) & 0xFF);
}

static void doBroadcast(int attention, int blink) {
    if (!ble_ready || !bleEnabled) return;
    int16_t attnVal  = (int16_t)constrain(attention * 100, -32768, 32767);
    int16_t blinkVal = (int16_t)constrain(blink,            -32768, 32767);
    uint8_t buf[PAYLOAD_SIZE];
    fillPayload(buf, attnVal, blinkVal);
    Gap& gap = ble_instance.gap();
    gap.stopAdvertising(LEGACY_ADVERTISING_HANDLE);
    gap.setAdvertisingPayload(LEGACY_ADVERTISING_HANDLE, mbed::make_Span(buf, PAYLOAD_SIZE));
    gap.startAdvertising(LEGACY_ADVERTISING_HANDLE);
}

static void broadcastEEG(int attention, int blink) {
    broadcast_queue.call(doBroadcast, attention, blink);
}

// ── Mbed BLE callbacks ────────────────────────────────────────────
static void processBLEEvents() { ble_instance.processEvents(); }
static void onBLEEventsToProcess(BLE::OnEventsToProcessCallbackContext*) {
    ble_queue.call(processBLEEvents);
}
static void onBLEInitComplete(BLE::InitializationCompleteCallbackContext* ctx) {
    if (ctx->error != BLE_ERROR_NONE) { Serial.println("[BLE] Init error!"); return; }
    Gap& gap = ble_instance.gap();
    AdvertisingParameters params(
        advertising_type_t::NON_CONNECTABLE_UNDIRECTED,
        adv_interval_t(millisecond_t(100))
    );
    gap.setAdvertisingParameters(LEGACY_ADVERTISING_HANDLE, params);
    uint8_t zero[PAYLOAD_SIZE] = {};
    fillPayload(zero, 0, 0);
    gap.setAdvertisingPayload(LEGACY_ADVERTISING_HANDLE, mbed::make_Span(zero, PAYLOAD_SIZE));
    gap.startAdvertising(LEGACY_ADVERTISING_HANDLE);
    ble_ready = true;
    Serial.println("[BLE] Ready — broadcasting attention + blink on CH2");
}

static void bleThread()       { ble_queue.dispatch_forever();       }
static void broadcastThread() { broadcast_queue.dispatch_forever(); }

// ── Blink detection thread ────────────────────────────────────────
static int blinkRefractorySamples = 0;
static void blinkDetectionThread() {
    while (true) {
        int16_t sample;
        if (rawPop(sample)) {
            int16_t absVal = abs(sample);
            if (absVal > peakRawAbs) peakRawAbs = absVal;
            if (blinkRefractorySamples > 0) {
                blinkRefractorySamples--;
            } else if (absVal > BLINK_THRESHOLD) {
                blinkCount++;
                blinkRefractorySamples = BLINK_REFRACTORY;
            }
        } else {
            rtos::ThisThread::sleep_for(1);
        }
    }
}

// ─────────────────────────────────────────────────────────────────
void setup() {
    Serial.begin(USB_BAUD);
    while (!Serial);

    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    setLED(false, false, true);

    MW_SERIAL.begin(MW_BAUD);

    ble_instance.onEventsToProcess(onBLEEventsToProcess);
    ble_instance.init(onBLEInitComplete);
    static rtos::Thread ble_t;
    ble_t.start(bleThread);

    static rtos::Thread broadcast_t;
    broadcast_t.start(broadcastThread);

    static rtos::Thread blink_t;
    blink_t.start(blinkDetectionThread);

    Serial.println("─────────────────────────────────────────");
    Serial.println("MindWave + SPIKE Prime EEG collector");
    Serial.println("BLE CH2: attention + blink only");
    Serial.println("CSV: 13 cols  Baud: 115200");
    Serial.print(  "Blink threshold: "); Serial.println(BLINK_THRESHOLD);
    Serial.println("Commands: 'c' CSV  'd' debug  'r' reset  'b' BLE  't' peak");
    Serial.println("─────────────────────────────────────────");
}

// ─────────────────────────────────────────────────────────────────
void loop() {

    // ── Serial commands ───────────────────────────────────────────
    if (Serial.available()) {
        char cmd = Serial.read();
        if (cmd == 'c') { csvMode = !csvMode; Serial.print("[MODE] CSV="); Serial.println(csvMode ? "ON" : "OFF"); }
        if (cmd == 'd') { debugMode = !debugMode; Serial.print("[MODE] Debug="); Serial.println(debugMode ? "ON" : "OFF"); }
        if (cmd == 'r') { timestampOffset = millis(); samplesLogged = 0; samplesSkipped = 0; Serial.println("[TIME] Reset"); }
        if (cmd == 'b') { bleEnabled = !bleEnabled; Serial.print("[BLE] "); Serial.println(bleEnabled ? "ON" : "OFF"); if (!bleEnabled) broadcastEEG(0, 0); }
        if (cmd == 't') { Serial.print("[TUNE] Peak raw EEG: "); Serial.print(peakRawAbs); Serial.print("  Threshold: "); Serial.println(BLINK_THRESHOLD); }
    }

    // ── Drain HC-05 into ThinkGear parser ────────────────────────
    while (MW_SERIAL.available()) {
        parseThinkGear(MW_SERIAL.read());
        lastPacket = millis();
        if (!streaming) { streaming = true; Serial.println("[INFO] Stream detected"); setLED(false, true, false); }
    }

    // ── Process new band packet ───────────────────────────────────
    if (bandDataReady) {
        bandDataReady = false;

        blinkCountOut = blinkCount;
        blinkCount    = 0;

        if (timestampOffset == 0) timestampOffset = millis();
        unsigned long ts = millis() - timestampOffset;

        if (signalQuality <= GOOD_SIGNAL_THRESHOLD) {

            // Broadcast attention + blink only
            broadcastEEG(attentionLevel, blinkCountOut);

            if (csvMode) {
                Serial.print(ts);              Serial.print(",");
                Serial.print(bandDelta);       Serial.print(",");
                Serial.print(bandTheta);       Serial.print(",");
                Serial.print(bandLoAlpha);     Serial.print(",");
                Serial.print(bandHiAlpha);     Serial.print(",");
                Serial.print(bandLoBeta);      Serial.print(",");
                Serial.print(bandHiBeta);      Serial.print(",");
                Serial.print(bandLoGamma);     Serial.print(",");
                Serial.print(bandMidGamma);    Serial.print(",");
                Serial.print(attentionLevel);  Serial.print(",");
                Serial.print(meditationLevel); Serial.print(",");
                Serial.print(signalQuality);   Serial.print(",");
                Serial.println(blinkCountOut);
                samplesLogged++;
            }

            if (debugMode) {
                Serial.print("[t="); Serial.print(ts); Serial.print("ms] ");
                Serial.print("attn=");   Serial.print(attentionLevel);
                Serial.print(" sig=");   Serial.print(signalQuality);
                Serial.print(" blink="); Serial.println(blinkCountOut);
            }

            updateLED();

        } else {
            samplesSkipped++;
            broadcastEEG(0, 0);
            if (debugMode) { Serial.print("[SKIP] signal="); Serial.println(signalQuality); }
            setLED(false, false, true);
        }
    }

    // ── Heartbeat ─────────────────────────────────────────────────
    if (!csvMode && millis() - lastHeartbeat > 5000) {
        lastHeartbeat = millis();
        bool active = streaming && (millis() - lastPacket < 5000);
        Serial.print("[STATUS] sig=");  Serial.print(signalQuality);
        Serial.print(" attn=");         Serial.print(attentionLevel);
        Serial.print(" blink=");        Serial.print(blinkCountOut);
        Serial.print(" logged=");       Serial.print(samplesLogged);
        Serial.print(" stream=");       Serial.println(active ? "YES" : "NO");
    }

    if (abs(signalQuality - lastSignal) >= 5) { lastSignal = signalQuality; updateLED(); }
}

// ═════════════════════════════════════════════════════════════════
// ThinkGear UART parser
// ═════════════════════════════════════════════════════════════════
void parseThinkGear(uint8_t b) {
    switch (parserState) {
        case 0: if (b == 0xAA) parserState = 1; break;
        case 1: parserState = (b == 0xAA) ? 2 : 0; break;
        case 2:
            if (b == 0xAA) break;
            if (b > 169) { parserState = 0; break; }
            payloadLen = b; payloadIdx = 0; checksum = 0; parserState = 3; break;
        case 3:
            payloadBuf[payloadIdx++] = b; checksum += b;
            if (payloadIdx >= payloadLen) { checksum = (~checksum) & 0xFF; parserState = 4; }
            break;
        case 4:
            if (b == checksum) processPayload(payloadBuf, payloadLen);
            else if (debugMode) Serial.println("[PARSER] Checksum mismatch");
            parserState = 0; break;
    }
}

void processPayload(uint8_t* p, uint8_t len) {
    int i = 0;
    while (i < len) {
        uint8_t code = p[i++];
        if (code == 0xAA) continue;
        if (code < 0x80) {
            if (i >= len) break;
            uint8_t val = p[i++];
            switch (code) {
                case 0x02: signalQuality   = val; break;
                case 0x04: attentionLevel  = val; break;
                case 0x05: meditationLevel = val; break;
            }
        } else {
            if (i >= len) break;
            uint8_t vlen = p[i++];
            switch (code) {
                case 0x80: {
                    for (int s = 0; s + 1 < vlen; s += 2) {
                        int16_t sample = (int16_t)((p[i+s] << 8) | p[i+s+1]);
                        rawPush(sample);
                    }
                    break;
                }
                case 0x83: {
                    if (vlen >= 24) {
                        bandDelta    = read3(p + i,  0);
                        bandTheta    = read3(p + i,  3);
                        bandLoAlpha  = read3(p + i,  6);
                        bandHiAlpha  = read3(p + i,  9);
                        bandLoBeta   = read3(p + i, 12);
                        bandHiBeta   = read3(p + i, 15);
                        bandLoGamma  = read3(p + i, 18);
                        bandMidGamma = read3(p + i, 21);
                        bandDataReady = true;
                    }
                    break;
                }
            }
            i += vlen;
        }
    }
}

uint32_t read3(uint8_t* buf, int offset) {
    return ((uint32_t)buf[offset] << 16) | ((uint32_t)buf[offset+1] << 8) | (uint32_t)buf[offset+2];
}

void setLED(bool r, bool g, bool b) {
    digitalWrite(LEDR, r ? LOW : HIGH);
    digitalWrite(LEDG, g ? LOW : HIGH);
    digitalWrite(LEDB, b ? LOW : HIGH);
}

void updateLED() {
    if (signalQuality > GOOD_SIGNAL_THRESHOLD) setLED(false, false, true);
    else if (attentionLevel >= 70)             setLED(true,  false, false);
    else if (attentionLevel >= 40)             setLED(true,  true,  false);
    else                                       setLED(false, true,  false);
}
