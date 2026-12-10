# Created: 2026-03-21    Final version: 2026-03-23
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
# ═══════════════════════════════════════════════════════════════════
# Focus Driver — DriveBase version
# Attention = speed, Eye blink = direction toggle
# ═══════════════════════════════════════════════════════════════════
#
# CONTROLS:
#   Attention > 30   → speed scales linearly 0–MAX_SPEED mm/s
#   Attention <= 30  → stop (deadzone)
#   Single blink     → toggle forward / reverse
#
# DISPLAY:
#   Attention number on screen
#   Red  = forward
#   Blue = reverse
#
# WIRING:
#   Port C — right drive motor
#   Port D — left drive motor
#
# BLE channel 2:
#   data[0] = attention × 100   → divide by 100.0 to recover 0–100
#   data[1] = blink count       → raw integer, resets each second

from pybricks.hubs import PrimeHub
from pybricks.pupdevices import Motor
from pybricks.parameters import Port, Color, Direction
from pybricks.robotics import DriveBase
from pybricks.tools import wait

# ── Hardware ──────────────────────────────────────────────────────
hub = PrimeHub(observe_channels=[2])

left_motor  = Motor(Port.D, Direction.CLOCKWISE)
right_motor = Motor(Port.C, Direction.COUNTERCLOCKWISE)

# ── Wheel dimensions — adjust to match your robot ─────────────────
WHEEL_DIAMETER = 56    # mm
AXLE_TRACK     = 112   # mm — distance between wheel centres

robot = DriveBase(left_motor, right_motor, WHEEL_DIAMETER, AXLE_TRACK)
robot.settings(
    straight_speed=400,
    straight_acceleration=200,
    turn_rate=100,
    turn_acceleration=100
)

# ── Constants ─────────────────────────────────────────────────────
MAX_SPEED     = 400   # mm/s at attention = 100
ATTN_DEADZONE = 30    # attention must exceed this to move

# ── State ─────────────────────────────────────────────────────────
going_forward = True
last_blink    = 0
last_state    = None

# ── Helpers ───────────────────────────────────────────────────────
def toggle_direction():
    global going_forward
    going_forward = not going_forward
    robot.stop()
    if going_forward:
        hub.speaker.beep(frequency=880, duration=100)
        hub.light.on(Color.RED)
        print(">> FORWARD")
    else:
        hub.speaker.beep(frequency=440, duration=100)
        hub.light.on(Color.BLUE)
        print(">> REVERSE")

def attention_to_speed(attention):
    """Linear map: attention 30–100 → speed 0–MAX_SPEED mm/s."""
    if attention <= ATTN_DEADZONE:
        return 0
    ratio = (attention - ATTN_DEADZONE) / (100.0 - ATTN_DEADZONE)
    return int(ratio * MAX_SPEED)

# ── Startup ───────────────────────────────────────────────────────
hub.display.text("EEG")
hub.speaker.beep(frequency=440, duration=150)
wait(300)
hub.speaker.beep(frequency=660, duration=150)
wait(300)
hub.speaker.beep(frequency=880, duration=300)
wait(500)
hub.display.off()
hub.light.on(Color.RED)
print("Ready — attention>30 to move, blink to change direction")

# ── Main loop ─────────────────────────────────────────────────────
while True:
    data = hub.ble.observe(2)

    if data:
        attention   = data[0] / 100.0  # recover 0–100 from int16×100
        blink_count = int(data[1])     # raw blink count this second

        # Single blink edge detection → toggle direction
        if blink_count > 0 and last_blink == 0:
            toggle_direction()
        last_blink = blink_count

        # Attention → speed mm/s
        speed = attention_to_speed(attention)

        # Drive — negative speed = reverse
        if speed > 0:
            actual_speed = speed if going_forward else -speed
            robot.drive(actual_speed, 0)
        else:
            robot.stop()

        hub.display.number(min(int(attention), 99))
        print("attn={:.0f}  speed={}mm/s  dir={}  blink={}".format(
            attention, speed,
            "FWD" if going_forward else "REV",
            blink_count
        ))

    else:
        if last_state != "no_signal":
            robot.stop()
            hub.display.text("---")
            hub.light.on(Color.ORANGE)
            last_state = "no_signal"
            print("No BLE signal — check Arduino and headset")
        last_blink = 0

    wait(100)
