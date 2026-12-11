"""Keyboard CLI controller driving the Physika RobotArm class."""

import os
from pathlib import Path
import select
import sys
import termios
import tty

from physika.codegen import from_ast_to_torch
from physika.hardware.esp import stop_servos
from physika.lexer import lexer
from physika.parser import parser, symbol_table
import physika.runtime
from physika.utils.ast_utils import build_unified_ast


ARM_PHYK = Path(__file__).parent / "arm_class.phyk"
STEP = 5



def load_robot_arm():
    """Compile arm_class.phyk with Physika and return a RobotArm instance."""
    src = ARM_PHYK.read_text(encoding="utf-8")
    symbol_table.clear()
    lexer.lexer.lineno = 1
    program_ast = parser.parse(src, lexer=lexer)
    unified = build_unified_ast(program_ast, symbol_table)
    code = from_ast_to_torch(unified, print_code=False)
    ns = dict(vars(physika.runtime))
    exec(code, ns)
    return ns["RobotArm"]()



def read_key() -> str:
    """Read a single keypress (handles arrow escape sequences)."""
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        if select.select([sys.stdin], [], [], 0.02)[0]:
            ch2 = sys.stdin.read(1)
            if ch2 == "[" and select.select([sys.stdin], [], [], 0.02)[0]:
                ch3 = sys.stdin.read(1)
                return f"\x1b[{ch3}"
    return ch



def format_angles(arm) -> str:
    angles = [int(a) for a in arm.angles.tolist()]
    return (f"base={angles[0]}° shoulder={angles[1]}° "
            f"elbow={angles[2]}° claw={angles[3]}°")


def main() -> None:
    if "--mock" in sys.argv:
        os.environ["PHYSIKA_ESP_MOCK"] = "1"

    print("Connecting to ESP32 and initializing RobotArm...")
    arm = load_robot_arm()
    print("Ready! Controls: [← / a] Base Left | [→ / d] Base Right | [q] Quit")
    print(format_angles(arm))

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            key = read_key()
            if key in ("q", "Q", "\x03"):
                break
            elif key in ("a", "A"):
                arm.base(-STEP)
            elif key in ("d", "D"):
                arm.base(STEP)

            elif key in ("s", "S"):
                arm.shoulder(-STEP)
            elif key in ("w", "W"):
                arm.shoulder(STEP)

            elif key in ("r", "R"):
                arm.elbow(-STEP)
            elif key in ("e", "E"):
                arm.elbow(STEP)

            elif key in ("z", "Z"):
                arm.claw(-STEP)
            elif key in ("x", "X"):
                arm.claw(STEP)

            # elif key in ("\x1b[D", "a", "A"):  # Left
            #     arm.base(STEP)
            # elif key in ("\x1b[C", "d", "D"):  # Right
            #     arm.base(-STEP)
            else:
                continue
            print(f"\r{format_angles(arm)}   ", end="", flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        print("\nStopping servos...")
        stop_servos()


if __name__ == "__main__":
    main()
