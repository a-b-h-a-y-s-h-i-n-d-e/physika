"""Tests for ESP32 hardware bridge and RobotArm Physika class."""

from pathlib import Path
from physika.codegen import from_ast_to_torch
from physika.hardware.esp import I2C, Pin, _ESPRawREPL
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.type_checker import TypeChecker
from physika.utils.ast_utils import ast_uses_hardware, build_unified_ast

ROBOT_ARM_PHYK = (Path(__file__).parent.parent / "hardware_examples" /
                  "robot_arm.phyk")


def test_hardware_mock_i2c_commands(monkeypatch):
    """I2C host proxy emits expected MicroPython commands in mock mode."""
    monkeypatch.setenv("PHYSIKA_ESP_MOCK", "1")
    I2C._next_id = 0
    i2c = I2C(0, scl=Pin(5), sda=Pin(4), freq=100000)
    i2c.writeto_mem(0x40, 0x00, bytes([0x10]))
    i2c.writeto_mem(0x40, 0x06, [0, 0, 0x99, 0x01])
    assert i2c._repl.mock_log == [
        "from machine import Pin, I2C\n"
        "_physika_i2c_0 = I2C(0, scl=Pin(5), sda=Pin(4), freq=100000)",
        "_physika_i2c_0.writeto_mem(64, 0, bytes([16]))",
        "_physika_i2c_0.writeto_mem(64, 6, bytes([0, 0, 153, 1]))",
    ]
    i2c.close()
    assert isinstance(_ESPRawREPL(mock=True), _ESPRawREPL)


def test_robot_arm_parse_typecheck_and_run(monkeypatch):
    """Parse, type-check, codegen, and mock-execute robot_arm.phyk."""
    monkeypatch.setenv("PHYSIKA_ESP_MOCK", "1")
    src = ROBOT_ARM_PHYK.read_text(encoding="utf-8")

    symbol_table.clear()
    lexer.lexer.lineno = 1
    program_ast = parser.parse(src, lexer=lexer)
    unified = build_unified_ast(program_ast, symbol_table)

    assert ast_uses_hardware(unified)
    errors = TypeChecker(unified).run()
    assert errors == []

    code = from_ast_to_torch(unified, print_code=False)
    assert "from physika.hardware.esp import Pin, I2C, sleep, sleep_ms" in code
    assert "class RobotArm(nn.Module):" in code
    assert "def __init__(self" in code

    ns: dict = {}
    exec(code, ns)
    arm = ns["arm"]
    assert [int(x) for x in arm.angles.tolist()] == [90, 30, 90, 90]
