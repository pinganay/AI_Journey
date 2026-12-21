import time
import RPi.GPIO as GPIO

# Change these BCM numbers ONLY if your physical wires use different BCM pins
ENA, IN1, IN2 = 18, 17, 27  # Left motor
ENB, IN3, IN4 = 25, 22, 23  # Right motor

ALL_PINS = [ENA, IN1, IN2, ENB, IN3, IN4]


def main():
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)

    for pin in ALL_PINS:
        GPIO.setup(pin, GPIO.OUT)
        GPIO.output(pin, GPIO.LOW)

    # Enable both channels (assumes ENA/ENB jumper caps are removed and wired to 18 and 25)
    GPIO.output(ENA, GPIO.HIGH)
    GPIO.output(ENB, GPIO.HIGH)

    try:
        print("1. Testing Left Motor (IN1=HIGH, IN2=LOW)...")
        GPIO.output(IN1, GPIO.HIGH)
        GPIO.output(IN2, GPIO.LOW)
        time.sleep(2)

        print("   Stopping Left Motor...")
        GPIO.output(IN1, GPIO.LOW)
        GPIO.output(IN2, GPIO.LOW)
        time.sleep(1)

        print("2. Testing Right Motor (IN3=HIGH, IN4=LOW)...")
        GPIO.output(IN3, GPIO.HIGH)
        GPIO.output(IN4, GPIO.LOW)
        time.sleep(2)

        print("   Stopping Right Motor...")
        GPIO.output(IN3, GPIO.LOW)
        GPIO.output(IN4, GPIO.LOW)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        for pin in ALL_PINS:
            GPIO.output(pin, GPIO.LOW)
        GPIO.cleanup()
        print("GPIO cleaned up.")


if __name__ == "__main__":
    main()