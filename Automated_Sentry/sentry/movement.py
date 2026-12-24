from adafruit_motor import servo
import board
import pwmio
import time
from adafruit_servokit import ServoKit

x_direction = 0
y_direction = 0
# Initialize what servos will move

# create a PWMOut object on Pin A2.
pwm = pwmio.PWMOut(board.GP5, duty_cycle=2 ** 16 - 1, frequency=99)
pwm2 = pwmio.PWMOut(board.GP6, duty_cycle=2 ** 16 - 1, frequency=99)

# Create a servo object, my_servo.
my_servo = servo.Servo(pwm, min_pulse = 500, max_pulse = 2500)
my_servo2 = servo.Servo(pwm2, min_pulse = 500, max_pulse = 2500)


# Moving the inconjuction with the detection signals

#TODO: Implement servo movement (continuous)
# have the servo take 
## intiliaze the 16 channels
kit = ServoKit(channels=16)

#pretent the first channel has the servo
x_servo = kit.continuous_servo[0]
y_servo = kit.continuous_servo[1]

# range is from -1.0 to 1.0
# need to get the x and y coordinates from the detection 



# This is a demo plate of a normal servo sweep from 0 to 180 degrees and back.
while True:
    for angle in range(0, 180, 10):  # 0 - 180 degrees, 5 degrees at a time.
        print(angle)
        my_servo.angle = angle
        my_servo2.angle = angle * 2
        time.sleep(0.01)
    for angle in range(180, 0, -5): # 180 - 0 degrees, 5 degrees at a time.
        print(angle)
        my_servo.angle = angle
        my_servo2.angle = angle
        time.sleep(0.01)

def move_servo(x_coor, y_coor):
    # Ensure the direction values are within the valid range
    if x_coor < 0:
        x_direction = -1.0
    elif x_coor > 0:
        x_direction = 1.0
    if y_coor < 0:
        y_direction = -1.0
    elif y_coor > 0:
        y_direction = 1.0
    x_servo.throttle = x_direction
    y_servo.throttle = y_direction