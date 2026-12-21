from adafruit_motor import servo
import board
import pwmio
import time


# Initialize what servos will move

# create a PWMOut object on Pin A2.
pwm = pwmio.PWMOut(board.GP5, duty_cycle=2 ** 16 - 1, frequency=99)

# Create a servo object, my_servo.
my_servo = servo.Servo(pwm, min_pulse = 500, max_pulse = 2500)


# Moving the inconjuction with the detection signals

#TODO: Implement servo movement
# have the servo take 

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

