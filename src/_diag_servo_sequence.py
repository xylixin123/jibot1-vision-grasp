"""现场顺序测试：按 1 → 2 → 3 → 4 → 5 的舵机顺序各执行一个动作。

不测试底座 000；每步动作后自动归位。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arm_serial import ArmSerialError, ArmSerialLink
from config import Config

# 相邻两步测试之间的间隔（秒）。
STEP_INTERVAL_S = 1.5

MOVES = (
    ("1 肩", "#001P1600T1000!", "#001P1500T1000!"),
    ("2 肘", "#002P1600T1000!", "#002P1500T1000!"),
    ("3 腕", "#003P1600T1000!", "#003P1500T1000!"),
    ("4 备用", "#004P1600T1000!", "#004P1500T1000!"),
    ("5 钩爪", "#005P1700T1000!", "#005P1100T0800!"),
)


def _send(link: ArmSerialLink, label: str, command: str) -> bool:
    try:
        reply = link.send_command(command)
    except ArmSerialError as exc:
        print(f"[{label}] {command} -> FAIL: {exc}", flush=True)
        return False
    print(f"[{label}] {command} -> OK echo={reply!r}", flush=True)
    return True


def main() -> int:
    config = Config()
    port = config.robot.arm_serial_port
    baudrate = config.robot.arm_serial_baudrate
    print(f"open {port} @ {baudrate}", flush=True)

    with ArmSerialLink(port, baudrate) as link:
        # 测试前归位（不含底座 000）：1/2/3 到 1500，5 号钩爪张开。
        for command in (
            "#001P1500T1000!",
            "#002P1500T1000!",
            "#003P1500T1000!",
            "#005P1100T0800!",
        ):
            _send(link, "归位", command)
            time.sleep(1.2)

        print("--- 顺序测试开始：1 -> 2 -> 3 -> 4 -> 5 ---", flush=True)
        results: list[tuple[str, str, bool]] = []
        for name, action, reset in MOVES:
            print(f"\n=== 测试 {name} ===", flush=True)
            ok = _send(link, name, action)
            results.append((name, action, ok))
            if ok:
                time.sleep(1.6)
                _send(link, f"{name} 归位", reset)
            print(f"等待 {STEP_INTERVAL_S:.1f}s 后进入下一步...", flush=True)
            time.sleep(STEP_INTERVAL_S)

        print("\n--- 结果汇总 ---", flush=True)
        for name, action, ok in results:
            print(
                f"{name}: {'PASS' if ok else 'FAIL/N/A'} ({action})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
