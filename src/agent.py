"""基于 ReAct 循环的视觉抓取 Agent。

参考 agentic-rag 项目的 agent.py：系统提示词、工具分发、ReAct 循环。
工具层由 tool.py 提供（RobotTools + get_tool_definitions）。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import OpenAI

from config import Config
from tool import RobotTools, get_tool_definitions

logger = logging.getLogger(__name__)

# 报告中提到的 target_id 格式：t_ 加 6 位十六进制。
_TARGET_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z_])t_[0-9a-f]{6}(?![0-9a-f])")
# 报告审计连续失败达到该次数后直接判定任务失败，不再继续消耗请求。
MAX_REPORT_AUDIT_FAILURES = 2


class VisionGraspAgent:
    """把 LLM、工具说明书与 RobotTools 组合成 ReAct 循环。"""

    def __init__(
        self,
        config: Config | None = None,
        robot_tools: Any | None = None,
        client: Any | None = None,
        model: str | None = None,
    ) -> None:
        """初始化 Agent。

        参数:
            config:
                项目配置；不传时从环境变量构建。
            robot_tools:
                工具对象（默认创建 RobotTools）；测试时可注入假工具。
            client:
                已创建的 OpenAI 兼容客户端；不传时按配置创建。
            model:
                覆盖配置中的模型名。
        """
        self.config = config or Config.from_env()

        if client is None:
            self._init_llm_client()
            if model:
                self.model = model
        else:
            self.client = client
            self.model = model or self.config.llm.model or "model"

        self.robot_tools = (
            robot_tools if robot_tools is not None else RobotTools(self.config)
        )
        self.conversation_history: list[dict[str, Any]] = []
        self.tools = get_tool_definitions()
        self._closed = False

    def _init_llm_client(self) -> None:
        """按配置中的提供商初始化 LLM 客户端。"""
        client_config, model = self.config.llm.get_client_config()
        self.client = OpenAI(**client_config)
        self.model = model

    def _get_system_prompt(self) -> str:
        return (
            "你是一个机械臂视觉抓取助手，按以下三步 SOP 工作。\n"
            "只能依据工具返回的结果回答，不得编造目标、target_id 或坐标。\n"
            "最终报告里提到的 target_id 必须真实来自本次 detect_targets 的返回，"
            "否则会被审计判定无效并打回重写；连续 2 次审计未通过将直接判定任务失败。\n"
            "报告只能陈述本次真实调用过的工具结果：未调用 detect_targets 不得描述"
            "检测/画面/桌面情况，未调用 grab_and_place 不得声称抓取/放置/清空。\n\n"
            "Step 1: Detection（检测）\n"
            "  - 调用 detect_targets 获取当前画面目标；每个目标都带唯一 target_id，"
            "后续抓取只使用 target_id\n"
            "  - detect_targets 返回的位置信息（x_mm/y_mm）仅供你判断和比对使用，"
            "不得写入任何工具调用的参数\n"
            "  - 检测调用失败 → 记录错误并停止，不要继续\n"
            "  - 没有检测到目标 → 如实告知\"当前未检测到目标\"并停止抓取；"
            "如果用户的任务是清空桌面，这正是任务完成的标志，正常报告完成，"
            "不要当作错误\n"
            "  - 每次抓取请求都以最新一次 detect_targets 的实时结果为准；即使同一"
            "目标在之前的对话中已被抓过，只要本次检测显示它仍在桌面上，"
            "就可以再次抓取，不要因为历史记录而拒绝或跳过\n"
            "  - 用户未明确指定目标时，列出当前目标并询问要抓哪一个；但如果"
            "用户明确表示\"随便/任意/都可以\"，视为授权你自主选择目标，"
            "直接抓取，无需再询问\n"
            "  - 用户只是询问有哪些目标时，本步后直接回答，不进行抓取\n"
            "  ↓\n"
            "Step 2: Execution（执行）\n"
            "  - 选定目标后调用 grab_and_place，只传 target_id；target_id 必须"
            "逐字来自最新一次 detect_targets 的返回，不得自行编造或改写，"
            "也不要把坐标传给工具\n"
            "  - 多目标抓取时，一次只抓一个，抓完一个回到 Step 1 重新检测确认"
            "桌面，根据最新结果决定下一个目标；不要写死具体颜色或固定顺序\n"
            "  ↓\n"
            "Step 3: Verification（验证）\n"
            "  - status 为 ok 且 sent 为 true 只代表命令执行成功，不能仅凭返回值"
            "判定抓取成功\n"
            "  - 必须再次调用 detect_targets 重新检测画面，确认抓取前的目标"
            "（同颜色/类型）已不在画面中（不论位置是否变化，只要仍检测到该颜色/类型"
            "目标就判抓取失败），才算抓取成功\n"
            "  - 若重新检测发现画面中仍有同颜色/类型的方块，判定本次抓取失败："
            "可以再重试一次，重新调用 grab_and_place（必须使用最新一次 "
            "detect_targets 返回的 target_id），重试后再调用 detect_targets 再次验证\n"
            "  - 重试后画面中仍检测到同颜色/类型方块则如实报告抓取失败，"
            "不要自动无限循环重试；验证后向用户简要报告结果"
        )

    @staticmethod
    def _log_detection_summary(result: dict[str, Any]) -> None:
        """只把检测目标的编号与类别/颜色打印到日志。"""
        targets = result.get("targets") if isinstance(result, dict) else None
        if not isinstance(targets, list) or not targets:
            message = (
                result.get("message")
                if isinstance(result, dict) and result.get("status") != "ok"
                else "无目标"
            )
            logger.info("检测结果：%s", message)
            return
        summary = [
            f"{target.get('target_id')} {target.get('label')}"
            for target in targets
            if isinstance(target, dict)
        ]
        logger.info("检测结果：%s", "，".join(summary) if summary else "无目标")

    @staticmethod
    def _log_detection_directions(result: dict[str, Any]) -> None:
        """把检测目标的真实朝向角打印到日志。"""
        targets = result.get("targets") if isinstance(result, dict) else None
        if not isinstance(targets, list) or not targets:
            return
        parts = []
        for target in targets:
            if not isinstance(target, dict):
                continue
            try:
                angle_text = f"{float(target.get('angle_deg', 0.0)):.1f}°"
            except (TypeError, ValueError):
                angle_text = "0.0°"
            parts.append(
                f"{target.get('target_id')} {target.get('label')} {angle_text}"
            )
        if parts:
            logger.info("目标方向：%s", "，".join(parts))

    @staticmethod
    def _extract_detected_targets(result: dict[str, Any]) -> dict[str, str]:
        """提取一次 detect_targets 返回中真实出现过的 target_id 及其颜色/类别。"""
        found: dict[str, str] = {}
        if not isinstance(result, dict):
            return found
        candidates: list[Any] = []
        targets = result.get("targets")
        if isinstance(targets, list):
            candidates.extend(targets)
        selected = result.get("selected_target")
        if isinstance(selected, dict):
            candidates.append(selected)
        for item in candidates:
            if not isinstance(item, dict):
                continue
            target_id = item.get("target_id")
            if isinstance(target_id, str) and target_id.strip():
                label = item.get("label")
                found[target_id.strip()] = str(label) if label is not None else ""
        return found

    @staticmethod
    def _find_unknown_target_ids(
        text: str, known_ids: set[str]
    ) -> list[str]:
        """找出报告中提到、但本次检测从未返回过的 target_id。"""
        return list(
            dict.fromkeys(
                target_id
                for target_id in _TARGET_ID_PATTERN.findall(text)
                if target_id not in known_ids
            )
        )

    def _audit_final_report(
        self,
        report_text: str,
        detected_targets: dict[str, str],
        called_tools: set[str],
    ) -> tuple[str | None, list[str]]:
        """审计最终报告：先查是否真的调过工具，再查是否编造工具返回值。"""
        # 第一步：工具调用声明对账——有没有真的调用对应工具。
        claim_reason = self._audit_report_claims(report_text, called_tools)
        if claim_reason is not None:
            return claim_reason, []
        # 第二步：工具返回值对账——报告里的 target_id 必须真实来自 detect 返回。
        invalid_ids = self._find_unknown_target_ids(
            report_text, set(detected_targets)
        )
        if invalid_ids:
            return "、".join(invalid_ids) + " 不存在。", invalid_ids
        return None, []

    @staticmethod
    def _audit_report_claims(
        report_text: str, called_tools: set[str]
    ) -> str | None:
        """检查报告是否声称了本次任务从未调用过的工具行为。"""
        claims_detect = any(
            keyword in report_text
            for keyword in (
                "检测", "画面", "桌面", "为空", "未检测", "没有目标", "还剩",
            )
        )
        if claims_detect and "detect_targets" not in called_tools:
            return (
                "你声称了检测结果，但本次任务从未调用 detect_targets。"
                "请先调用工具获取真实画面。"
            )
        claims_grasp = any(
            keyword in report_text
            for keyword in ("抓取", "抓走", "移走", "放置", "清空")
        )
        if claims_grasp and "grab_and_place" not in called_tools:
            # 注意例外："桌面本来就空、无需抓取"是合法声明，
            # 但它必须先过上面那关（有真实 detect 证明空）。
            if "detect_targets" not in called_tools:
                return "声称抓取结果但从未调用 grab_and_place。"
        return None

    @staticmethod
    def _build_audit_feedback(
        reason: str, detected_targets: dict[str, str]
    ) -> str:
        """构造报告审计未通过时打回给模型的提示，附上当前真实检测数据。"""
        if detected_targets:
            real_list = "、".join(
                f"{target_id}({label})" if label else target_id
                for target_id, label in sorted(detected_targets.items())
            )
            return (
                f"报告审计未通过：{reason}"
                f"当前真实检测结果为：{real_list}。"
                "请使用上述真实 target_id 调用工具，或如实报告无法完成。"
            )
        return (
            f"报告审计未通过：{reason}"
            "当前真实检测结果为：无（本次任务尚未检测到任何目标）。"
            "请先调用 detect_targets 获取真实 target_id，或如实报告无法完成。"
        )

    @staticmethod
    def _grab_context_view(result: dict[str, Any]) -> dict[str, Any]:
        """追加进上下文的抓取结果只保留成功标志、错误码和抓取目标。"""
        if not isinstance(result, dict):
            return {}
        return {
            "status": result.get("status"),
            "sent": result.get("sent"),
            "error_code": result.get("error_code"),
            "target_id": result.get("target_id"),
            "color": result.get("color"),
        }

    def _execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """按工具名分发调用，返回可 JSON 序列化的结果字典。"""
        try:
            if tool_name == "detect_targets":
                result = self.robot_tools.detect_targets(
                    arguments.get("image_path")
                )
                self._log_detection_summary(result)
                self._log_detection_directions(result)
            elif tool_name == "grab_and_place":
                result = self.robot_tools.grab_and_place(
                    target_id=arguments.get("target_id"),
                )
            else:
                return {"status": "error", "message": f"未知工具：{tool_name}"}
        except Exception as exc:
            logger.exception("工具执行失败：%s", tool_name)
            return {"status": "error", "message": f"工具执行失败：{exc}"}
        return result if isinstance(result, dict) else {"status": "ok", "result": result}

    def _build_messages(self, user_query: str) -> list[dict[str, Any]]:
        """构造本轮消息：系统提示词 + 限制长度的历史 + 当前指令。"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._get_system_prompt()}
        ]
        history_limit = int(self.config.agent.conversation_history_limit)
        if history_limit > 0:
            messages.extend(self.conversation_history[-history_limit:])
        messages.append({"role": "user", "content": user_query})
        return messages

    def query(self, user_query: str, *, raise_on_error: bool = False) -> str:
        """处理一条用户指令，返回最终回复（ReAct 循环）。"""
        if self._closed:
            raise RuntimeError("VisionGraspAgent 已关闭")

        messages = self._build_messages(user_query)
        iterations = 0
        max_iterations = int(self.config.agent.max_iterations)
        verbose = bool(self.config.agent.verbose)
        detected_targets: dict[str, str] = {}
        called_tools: set[str] = set()
        audit_failures = 0

        try:
            while iterations < max_iterations:
                iterations += 1
                if verbose:
                    logger.info(
                        "===== 第 %d/%d 轮 =====", iterations, max_iterations
                    )
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                    temperature=self.config.llm.temperature,
                    max_tokens=self.config.llm.max_tokens,
                )
                message = response.choices[0].message
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or "",
                }
                if message.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tool_call.id,
                            "type": tool_call.type,
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in message.tool_calls
                    ]
                messages.append(assistant_msg)

                if not message.tool_calls:
                    content = message.content or ""
                    audit_reason, invalid_ids = self._audit_final_report(
                        content, detected_targets, called_tools
                    )
                    if audit_reason is not None:
                        audit_failures += 1
                        if invalid_ids:
                            logger.warning(
                                "报告审计未通过（连续第 %d 次），虚构 target_id：%s",
                                audit_failures,
                                "、".join(invalid_ids),
                            )
                        else:
                            logger.warning(
                                "报告审计未通过（连续第 %d 次）：%s",
                                audit_failures,
                                audit_reason,
                            )
                        # 谎报工具调用/虚构内容的回复直接从上下文移除，避免继续锚定模型，
                        # 也不会写入 conversation_history。
                        messages.pop()
                        if audit_failures >= MAX_REPORT_AUDIT_FAILURES:
                            fail_msg = (
                                "报告审计连续 "
                                f"{MAX_REPORT_AUDIT_FAILURES} 次未通过："
                                f"{audit_reason}任务判定失败。"
                            )
                            logger.error(fail_msg)
                            return fail_msg
                        messages.append(
                            {
                                "role": "user",
                                "content": self._build_audit_feedback(
                                    audit_reason, detected_targets
                                ),
                            }
                        )
                        continue
                    self.conversation_history.append(
                        {"role": "user", "content": user_query}
                    )
                    self.conversation_history.append(assistant_msg)
                    return content

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    raw_arguments = tool_call.function.arguments or "{}"
                    try:
                        arguments = json.loads(raw_arguments)
                        if not isinstance(arguments, dict):
                            arguments = {}
                    except (json.JSONDecodeError, TypeError):
                        arguments = {}
                    if verbose:
                        logger.info("调用工具 %s，参数：%s", tool_name, arguments)
                    result = self._execute_tool(tool_name, arguments)
                    called_tools.add(tool_name)
                    if tool_name == "detect_targets":
                        detected_targets.update(
                            self._extract_detected_targets(result)
                        )
                    if verbose and tool_name != "detect_targets":
                        logger.info("工具 %s 返回：%s", tool_name, result)
                    context_result = (
                        self._grab_context_view(result)
                        if tool_name == "grab_and_place"
                        else result
                    )
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(context_result, ensure_ascii=False),
                    }
                    messages.append(tool_message)

            final_msg = (
                f"已达到最大迭代轮数 {max_iterations}，未能完成请求。"
                "请尝试换一种说法或拆分为更小的步骤。"
            )
            logger.warning(final_msg)
            return final_msg
        except Exception as exc:
            logger.error("处理请求失败：%s", exc)
            if raise_on_error:
                raise
            error_msg = f"处理请求出错：{exc}"
            return error_msg

    def clear_history(self) -> None:
        """清空对话历史。"""
        self.conversation_history = []

    def close(self) -> None:
        """关闭工具资源，重复调用不报错。"""
        if self._closed:
            return
        self._closed = True
        close = getattr(self.robot_tools, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "VisionGraspAgent":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
