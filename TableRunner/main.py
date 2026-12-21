import time
import cv2
import numpy as np
import onnxruntime as ort
import RPi.GPIO as GPIO

MODEL_PATH = "tabletop_binary.onnx"
CAM_INDEX = 0
SIZE = 256 #Image size expected by the model

SAFE_THRESHOLD = 70.0 #Minimum safe percentage needed on both left and right halves of image to go straight
DUTY = 50.0 #Speed of the motors (0-100% for PWM)

ENA, IN1, IN2 = 18, 17, 27  # Left (L293D pins 1, 2, 7)
ENB, IN3, IN4 = 25, 22, 23  # Right (L293D pins 9, 10, 15)
PINS = [ENA, IN1, IN2, ENB, IN3, IN4]

# ImageNet channel means and standard deviations (for pretrained backbones),
# reshaped to (3, 1, 1) so NumPy can broadcast across all pixels per channel.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def set_motor(pwm, in_a, in_b, mode):
    if mode == "fwd":
        GPIO.output(in_a, GPIO.HIGH)
        GPIO.output(in_b, GPIO.LOW)
        pwm.ChangeDutyCycle(DUTY)
    elif mode == "rev":
        GPIO.output(in_a, GPIO.LOW)
        GPIO.output(in_b, GPIO.HIGH)
        pwm.ChangeDutyCycle(DUTY)
    else:
        GPIO.output(in_a, GPIO.LOW)
        GPIO.output(in_b, GPIO.LOW)
        pwm.ChangeDutyCycle(0)


def preprocess(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (SIZE, SIZE)) #Resizes frames to 256x256
    #When an image comes through the camera feed, it has these dimensions (height, width, channels). ONNX models expect (channels, height, width). This line converts the dimensions so that the model can use the images
    chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0 
    #This line normalizes the lighting so that one bright image doesn't trip up the model.
    #Also changes the dimensions from (channels, height, width) to (batch, channels, height, width), since models expect the amount of images it is recieving (how many images in a batch)
    return ((chw - MEAN) / STD)[None, ...]


GPIO.setmode(GPIO.BCM) #Uses the BCM numbering for GPIO pins (Example: The code reads GPIO 18 instead of physical pin 18; both are 2 different pins)
GPIO.setwarnings(False) #Suppresses any unnecessary warnings

#Confugures all of the motor pins as outputs and keeps them at low
for pin in PINS:
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)

#Creates PWM pins for both enable pins on the motor driver
pwm_l = GPIO.PWM(ENA, 250)
pwm_r = GPIO.PWM(ENB, 250)

#Keeps the enable pins at low for now
pwm_l.start(0)
pwm_r.start(0)

sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"]) #Loading the ONNX model onto the CPU

#Storing the tensor names
in_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

cap = cv2.VideoCapture(CAM_INDEX) #Opens a camera stream (Basically turning the camera on)

#If the stream fails to open, it stops and cleans up the GPIO pins before giving an error
if not cap.isOpened():
    pwm_l.stop()
    pwm_r.stop()
    GPIO.cleanup()
    raise RuntimeError(f"Could not open camera {CAM_INDEX}")

print("Press Ctrl+C to stop.")
try:
    while True:
        #Reads a frame and skips any bad ones
        ok, frame = cap.read()
        if not ok:
            continue
        
        logits = sess.run([out_name], {in_name: preprocess(frame)})[0] #Takes the probabilities from the model
        mask = (logits[0, 0] > 0.0).astype(np.uint8) #Converts the probability the model returns as either a 1 (safe) or a 0 (danger)
        mid = mask.shape[1] // 2 #Finds the midpoint of the image
        left_safe = mask[:, :mid].mean() * 100.0 #Checks for the percentage of safe pixels on the left side
        right_safe = mask[:, mid:].mean() * 100.0 #Checks for the percentage of safe pixels on the right side

        if left_safe >= SAFE_THRESHOLD and right_safe >= SAFE_THRESHOLD: #If both halves are safe, move forward
            cmd_l, cmd_r, label = "fwd", "fwd", "FORWARD"
        elif left_safe > right_safe:
            cmd_l, cmd_r, label = "stop", "fwd", "TURN_LEFT" #If there is danger on the right side, turn left
        else:
            cmd_l, cmd_r, label = "fwd", "stop", "TURN_RIGHT" #If there is danger on the left side, turn right

        #Sends the commands to the motor driver
        set_motor(pwm_l, IN1, IN2, cmd_l)
        set_motor(pwm_r, IN3, IN4, cmd_r)

        #Prints out the percentage of safe pixels on both sides and the decision the robot took (FORWARD, TURN_LEFT, TURN_RIGHT) and then sleeps for a while
        print(f"{label:10s} | L:{left_safe:5.1f}% R:{right_safe:5.1f}%")
        time.sleep(0.05)
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    #Stops and cleans up GPIO pins and ends the camera stream before finally stopping the program
    set_motor(pwm_l, IN1, IN2, "stop")
    set_motor(pwm_r, IN3, IN4, "stop")
    pwm_l.stop()
    pwm_r.stop()
    GPIO.cleanup()
    cap.release()