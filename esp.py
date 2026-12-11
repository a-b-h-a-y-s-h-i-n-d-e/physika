import subprocess
import sys
import time
import serial

PORT = "/dev/ttyACM0"

STOP_CODE = """
from machine import Pin, I2C
i2c = I2C(0, scl=Pin(5), sda=Pin(4), freq=100000)
i2c.writeto_mem(0x40, 0xFD, bytes([0x10]))
print('Servos stopped')
"""

def run(filename):
    subprocess.run(
        ["mpremote", "connect", PORT, "run", filename],
        check=True
    )

def stop():
    # Interrupt the program still running on the ESP32
    with serial.Serial(PORT, 115200, timeout=1) as s:
        s.write(b"\r\x03\x03")   # Ctrl+C
        time.sleep(0.5)
        s.write(b"\r\x02")       # normal REPL
        time.sleep(0.5)

    # Turn off all servo channels
    subprocess.run(
        ["mpremote", "connect", PORT, "exec", STOP_CODE],
        check=True
    )

if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except KeyboardInterrupt:
        print("\nStopping servos...")
        time.sleep(0.5)
        stop()
