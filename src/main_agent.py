"""Agent 模式入口：用自然语言指令驱动视觉检测与机械臂抓取。"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime

from agent import VisionGraspAgent
from config import Config
from tool import RobotTools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="机械臂视觉抓取 Agent")
    parser.add_argument(
        "--query", type=str, help="单条指令；不指定则进入交互模式"
    )
    parser.add_argument(
        "--provider", type=str,
        help="LLM 提供商（如 kimi / deepseek / openai）",
    )
    parser.add_argument(
        "--model", type=str,
        help="LLM 模型名称（不指定则用提供商默认模型）",
    )
    parser.add_argument("--verbose", action="store_true", help="输出详细推理轨迹")
    parser.add_argument("--no-verbose", action="store_true", help="关闭详细日志输出")
    return parser


def run_interactive_mode(agent: VisionGraspAgent) -> None:
    print("输入指令开始对话（q/exit 退出，clear 清空历史）")
    while True:
        try:
            user_query = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_query:
            continue
        if user_query.lower() in {"q", "exit", "quit"}:
            return
        if user_query.lower() == "clear":
            agent.clear_history()
            print("对话历史已清空")
            continue
        response = agent.query(user_query)
        print(f"\n助手> {response}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = Config.from_env()
    if args.provider:
        config.llm.provider = args.provider
    if args.model:
        config.llm.model = args.model
    if args.no_verbose:
        config.agent.verbose = False
    elif args.verbose:
        config.agent.verbose = True

    os.makedirs("logs", exist_ok=True)
    log_file = os.path.join(
        "logs", f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    robot_tools = RobotTools(config, preview=True)
    try:
        agent = VisionGraspAgent(config=config, robot_tools=robot_tools)
        if args.query:
            print(f"[Provider] {config.llm.provider}")
            print(f"[Model] {agent.model}")
            print("-" * 40)
            response = agent.query(args.query)
            print(response)
        else:
            run_interactive_mode(agent)
    finally:
        robot_tools.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
