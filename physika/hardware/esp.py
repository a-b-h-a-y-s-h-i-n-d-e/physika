"""Host-side MicroPython bridge for controlling ESP32 hardware from Physika.

Runs on the host PC while executing Physika/PyTorch programs, forwarding
``Pin`` and ``I2C`` operations to an ESP32 over a persistent serial raw-REPL
connection (with an ``mpremote`` fallback for safe servo shutdown on exit or
``KeyboardInterrupt``).

Set ``PHYSIKA_ESP_PORT`` (default ``/dev/ttyACM0``) to override the serial
device, or ``PHYSIKA_ESP_MOCK=1`` to run without physical hardware attached.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import time
from typing import Any, Optional

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_BAUD = 115200

STOP_CODE = """
from machine import Pin, I2C
i2c = I2C(0, scl=Pin(5), sda=Pin(4), freq=100000)
i2c.writeto_mem(0x40, 0xFD, bytes([0x10]))
print('Servos stopped')
"""

_ACTIVE_SESSIONS: list["_ESPRawREPL"] = []


def _to_int(val: Any) -> int:
    """Coerce Python scalars or 0-D torch tensors to ``int``."""
    if hasattr(val, "item"):
        return int(val.item())
    return int(val)


def _to_bytes_list(buf: Any) -> list[int]:
    """Convert ``bytes``, sequences, or tensors into a list of byte ints."""
    if isinstance(buf, (bytes, bytearray)):
        return list(buf)
    if hasattr(buf, "tolist"):
        buf = buf.tolist()
    return [_to_int(b) & 0xFF for b in buf]


class _ESPRawREPL:
    """Persistent MicroPython raw-REPL session over pyserial."""

    def __init__(self,
                 port: Optional[str] = None,
                 baud: int = DEFAULT_BAUD,
                 mock: Optional[bool] = None) -> None:
        self.port = port or os.environ.get("PHYSIKA_ESP_PORT", DEFAULT_PORT)
        self.baud = baud
        if mock is None:
            mock = os.environ.get("PHYSIKA_ESP_MOCK", "0") == "1"
        self.mock = mock
        self._serial: Any = None
        self.mock_log: list[str] = []

        if not self.mock:
            try:
                import serial  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "pyserial is required for ESP32 hardware control "
                    "(install pyserial or set PHYSIKA_ESP_MOCK=1)") from exc
            self._serial = serial.Serial(self.port, self.baud, timeout=2)
            self._enter_raw_repl()

        _ACTIVE_SESSIONS.append(self)

    def _read_until(self, marker: bytes) -> bytes:
        buf = bytearray()
        while not buf.endswith(marker):
            chunk = self._serial.read(1)
            if not chunk:
                raise TimeoutError(
                    f"Timed out waiting for {marker!r} from ESP32 on "
                    f"{self.port}")
            buf.extend(chunk)
        return bytes(buf)

    def _enter_raw_repl(self) -> None:
        # Interrupt any running loop and enter raw REPL (Ctrl-C, Ctrl-C, Ctrl-A)
        self._serial.write(b"\r\x03\x03")
        time.sleep(0.1)
        self._serial.reset_input_buffer()
        self._serial.write(b"\r\x01")
        self._read_until(b"raw REPL; CTRL-B to exit\r\n>")

    def exec_raw(self, code: str) -> bytes:
        """Execute a MicroPython snippet on the ESP32 and check for errors."""
        if self.mock:
            self.mock_log.append(code)
            return b""
        if self._serial is None or not self._serial.is_open:
            raise RuntimeError("ESP32 serial connection is closed")

        self._serial.write(code.encode("utf-8") + b"\x04")
        # Raw REPL responds with: OK<stdout>\x04<stderr>\x04>
        status = self._read_until(b"OK")
        if not status.endswith(b"OK"):
            raise RuntimeError(f"Unexpected ESP32 REPL response: {status!r}")
        stdout = self._read_until(b"\x04")[:-1]
        stderr = self._read_until(b"\x04")[:-1]
        self._read_until(b">")
        if stderr:
            raise RuntimeError(
                f"ESP32 MicroPython error: {stderr.decode('utf-8', 'replace')}"
            )
        return stdout

    def close(self) -> None:
        """Exit raw REPL cleanly and close the serial port."""
        if self._serial is not None and self._serial.is_open:
            try:
                self._serial.write(b"\r\x02")
                time.sleep(0.05)
            except Exception:
                pass
            finally:
                self._serial.close()
        if self in _ACTIVE_SESSIONS:
            _ACTIVE_SESSIONS.remove(self)


class Pin:
    """Host proxy for MicroPython ``machine.Pin``."""

    def __init__(self, pin_id: Any) -> None:
        self.pin_id = _to_int(pin_id)

    def to_micropython(self) -> str:
        return f"Pin({self.pin_id})"

    def __repr__(self) -> str:
        return self.to_micropython()


class I2C:
    """Host proxy for MicroPython ``machine.I2C`` forwarded to an ESP32."""

    _next_id = 0

    def __init__(self,
                 bus_id: Any = 0,
                 scl: Optional[Pin] = None,
                 sda: Optional[Pin] = None,
                 freq: Any = 100000,
                 port: Optional[str] = None) -> None:
        self.bus_id = _to_int(bus_id)
        self.scl = scl if isinstance(scl, Pin) else (
            Pin(scl) if scl is not None else None)
        self.sda = sda if isinstance(sda, Pin) else (
            Pin(sda) if sda is not None else None)
        self.freq = _to_int(freq)
        self._var_name = f"_physika_i2c_{I2C._next_id}"
        I2C._next_id += 1
        self._repl = _ESPRawREPL(port=port)

        kwargs = []
        if self.scl is not None:
            kwargs.append(f"scl={self.scl.to_micropython()}")
        if self.sda is not None:
            kwargs.append(f"sda={self.sda.to_micropython()}")
        kwargs.append(f"freq={self.freq}")
        init_code = (
            "from machine import Pin, I2C\n"
            f"{self._var_name} = I2C({self.bus_id}, {', '.join(kwargs)})"
        )
        self._repl.exec_raw(init_code)

    def writeto_mem(self, addr: Any, reg: Any, buf: Any) -> None:
        """Forward ``i2c.writeto_mem(addr, reg, buf)`` to the ESP32."""
        addr_i = _to_int(addr)
        reg_i = _to_int(reg)
        data = _to_bytes_list(buf)
        self._repl.exec_raw(
            f"{self._var_name}.writeto_mem({addr_i}, {reg_i}, bytes({data}))"
        )

    def close(self) -> None:
        self._repl.close()


def sleep(seconds: Any) -> None:
    """Sleep for ``seconds`` (accepts scalars or 0-D tensors)."""
    if hasattr(seconds, "item"):
        seconds = float(seconds.item())
    time.sleep(float(seconds))


def sleep_ms(ms: Any) -> None:
    """Sleep for ``ms`` milliseconds (accepts scalars or 0-D tensors)."""
    if hasattr(ms, "item"):
        ms = float(ms.item())
    time.sleep(float(ms) / 1000.0)


def stop_servos(port: Optional[str] = None) -> None:
    """Stop PCA9685 servo channels on ESP32 (mirrors ``esp.py``)."""
    target_port = port or os.environ.get("PHYSIKA_ESP_PORT", DEFAULT_PORT)
    stopped = False
    for session in list(_ACTIVE_SESSIONS):
        try:
            if not session.mock:
                session.exec_raw(STOP_CODE)
                stopped = True
        except Exception:
            pass
        finally:
            session.close()

    if stopped or os.environ.get("PHYSIKA_ESP_MOCK", "0") == "1":
        return

    try:
        import serial  # type: ignore
        with serial.Serial(target_port, DEFAULT_BAUD, timeout=1) as s:
            s.write(b"\r\x03\x03")
            time.sleep(0.5)
            s.write(b"\r\x02")
            time.sleep(0.5)
        subprocess.run(
            ["mpremote", "connect", target_port, "exec", STOP_CODE],
            check=True,
        )
    except Exception:
        pass

import sys
import select
import termios
import tty

_terminal_settings = None


def start_keyboard():
    global _terminal_settings

    fd = sys.stdin.fileno()
    _terminal_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)


def read_key() -> str:
    ch = sys.stdin.read(1)

    if ch == "\x1b":
        if select.select([sys.stdin], [], [], 0.02)[0]:
            ch2 = sys.stdin.read(1)
            if ch2 == "[" and select.select(
                [sys.stdin], [], [], 0.02
            )[0]:
                return "\x1b[" + sys.stdin.read(1)

    return ch


def stop_keyboard():
    global _terminal_settings

    if _terminal_settings is not None:
        termios.tcsetattr(
            sys.stdin.fileno(),
            termios.TCSADRAIN,
            _terminal_settings
        )
        _terminal_settings = None




def _cleanup_sessions() -> None:
    for session in list(_ACTIVE_SESSIONS):
        try:
            if not session.mock:
                session.exec_raw(STOP_CODE)
        except Exception:
            pass
        finally:
            session.close()


atexit.register(_cleanup_sessions)
