from machine import Pin, I2C

i2c = I2C(0, scl=Pin(5), sda=Pin(4), freq=100000)

# Turn off all 16 PCA9685 channels
i2c.writeto_mem(0x40, 0xFD, bytes([0x10]))
print("Servos stopped")
