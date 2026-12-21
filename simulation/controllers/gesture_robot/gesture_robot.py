import socket
import time

from controller import Keyboard, Robot

PORT = 47832
TIMEOUT = 0.30
WHEELS = {
    b"stop": (0.0, 0.0),
    b"forward": (3.0, 3.0),
    b"reverse": (-2.0, -2.0),
    b"left": (-1.6, 1.6),
    b"right": (1.6, -1.6),
}
KEYS = {Keyboard.UP: b"forward", Keyboard.DOWN: b"reverse",
        Keyboard.LEFT: b"left", Keyboard.RIGHT: b"right", ord(" "): b"stop"}


def main():
    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    motors = (robot.getDevice("left wheel motor"), robot.getDevice("right wheel motor"))
    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", PORT))
        receiver.setblocking(False)
        command = b"stop"
        last_received = float("-inf")
        keyboard_mode = False
        while robot.step(timestep) != -1:
            for _ in range(64):
                try:
                    packet, _ = receiver.recvfrom(64)
                except BlockingIOError:
                    break
                command = packet if packet in WHEELS else b"stop"
                last_received = time.monotonic()
            else:
                command = b"stop"

            key_command = b"stop"
            key = keyboard.getKey()
            while key != -1:
                if key == ord("K"):
                    keyboard_mode = True
                    print("Keyboard mode: arrows to move, space to stop")
                elif key == ord("G"):
                    keyboard_mode = False
                    last_received = float("-inf")
                    print("Gesture mode")
                elif key in KEYS:
                    key_command = KEYS[key]
                    if key == ord(" "):
                        last_received = float("-inf")
                key = keyboard.getKey()

            if keyboard_mode:
                active = key_command
            elif time.monotonic() - last_received <= TIMEOUT:
                active = command
            else:
                active = b"stop"
            for motor, speed in zip(motors, WHEELS[active]):
                motor.setVelocity(speed)


if __name__ == "__main__":
    main()
