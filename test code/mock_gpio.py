import sys

class MockGPIO:
    BCM = "BCM"
    OUT = "OUT"
    IN = "IN"
    HIGH = True
    LOW = False

    def setmode(self, *a): pass
    def setwarnings(self, *a): pass
    def setup(self, *a, **kw): pass
    def output(self, pin, state):
        print(f"[GPIO SIMULÉ] Pin {pin} → {'HIGH' if state else 'LOW'}")
    def cleanup(self, *a, **kw): pass
    def input(self, *a): return False

mock_gpio_instance = MockGPIO()
sys.modules['RPi'] = type(sys)('RPi')
sys.modules['RPi.GPIO'] = mock_gpio_instance

class MockLED:
    def __init__(self, *a, **kw): pass
    def on(self): print("[GPIO SIMULÉ] LED ON — frelon détecté !")
    def off(self): pass
    def blink(self, *a, **kw): pass

gpiozero_mock = type(sys)('gpiozero')
gpiozero_mock.LED = MockLED
sys.modules['gpiozero'] = gpiozero_mock