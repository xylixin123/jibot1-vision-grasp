"""src/main_agent.py 的离线测试：参数解析与交互循环（假 Agent）。

运行：
    .venv\\Scripts\\python.exe src\\test_main_agent.py
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from main_agent import build_parser, run_interactive_mode


class FakeAgent:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.history_cleared = 0

    def query(self, user_query: str) -> str:
        self.queries.append(user_query)
        return f"已处理：{user_query}"

    def clear_history(self) -> None:
        self.history_cleared += 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--query", "抓红色方块",
            "--provider", "deepseek",
            "--no-verbose",
        ]
    )
    assert args.query == "抓红色方块"
    assert args.provider == "deepseek"
    assert args.no_verbose is True
    print("TEST build_parser: PASS")

    fake_agent = FakeAgent()
    inputs = iter(["抓红色方块", "clear", "exit"])
    buffer = io.StringIO()
    with mock.patch("builtins.input", lambda _prompt="": next(inputs)):
        with redirect_stdout(buffer):
            run_interactive_mode(fake_agent)
    assert fake_agent.queries == ["抓红色方块"], fake_agent.queries
    assert fake_agent.history_cleared == 1
    output = buffer.getvalue()
    assert "助手> 已处理：抓红色方块" in output, output
    assert "对话历史已清空" in output, output
    print("TEST interactive_mode: PASS")

    def raise_eof(_prompt: str = "") -> str:
        raise EOFError

    with mock.patch("builtins.input", raise_eof):
        with redirect_stdout(io.StringIO()):
            run_interactive_mode(FakeAgent())
    print("TEST eof_exit: PASS")

    print("ALL MAIN_AGENT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
