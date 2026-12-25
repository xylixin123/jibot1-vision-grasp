"""src/agent.py 的离线测试：用假 LLM 客户端与假工具验证 ReAct 循环。

运行：
    .venv\\Scripts\\python.exe src\\test_agent.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import VisionGraspAgent
from config import Config


class FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        snapshot = dict(kwargs)
        snapshot["messages"] = list(kwargs.get("messages", []))
        self.calls.append(snapshot)
        if not self.responses:
            raise AssertionError("没有预设的模型响应")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[object]) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


class FakeRobotTools:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.closed = False

    def detect_targets(self, image_path: str | None = None) -> dict[str, object]:
        self.calls.append(("detect_targets", image_path))
        return {
            "status": "ok",
            "targets": [
                {
                    "target_id": "t_a3f9c1",
                    "source": "color",
                    "label": "red",
                    "workspace_mm": [100.7, 202.1],
                }
            ],
            "selected_target": {
                "target_id": "t_a3f9c1",
                "source": "color",
                "label": "red",
                "workspace_mm": [100.7, 202.1],
            },
            "workspace_position_mm": [100.7, 202.1, 30.0],
        }

    def grab_and_place(
        self,
        target_id: str | None = None,
    ) -> dict[str, object]:
        self.calls.append(("grab_and_place", target_id))
        return {
            "status": "ok",
            "sent": True,
            "error_code": 0,
            "message": "成功",
            "target_id": target_id,
            "color": "red",
            "workspace_position_mm": [100.7, 202.1, 30.0],
            "base_position_cm": [-9.0, -2.0, 20.0],
            "servo_angles": [0.0, 0.0, 0.0, 0.0],
            "servo_pwms": [1500, 1500, 1500, 1500],
        }

    def close(self) -> None:
        self.closed = True


def make_response(
    content: str | None = None,
    tool_calls: list[object] | None = None,
) -> object:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_tool_call(
    call_id: str,
    name: str,
    arguments: str,
) -> object:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def main() -> int:
    config = Config()
    config.agent.verbose = False
    config.agent.max_iterations = 3

    robot_tools = FakeRobotTools()
    responses = [
        make_response(
            tool_calls=[make_tool_call("call_1", "detect_targets", "{}")]
        ),
        make_response(
            tool_calls=[
                make_tool_call(
                    "call_2", "grab_and_place", '{"target_id": "t_a3f9c1"}'
                )
            ]
        ),
        make_response(content="已抓取目标 t_a3f9c1（红色方块）并放回。"),
    ]
    client = FakeClient(responses)
    agent = VisionGraspAgent(
        config=config,
        robot_tools=robot_tools,
        client=client,
        model="test-model",
    )

    final = agent.query("抓取红色方块")
    assert final == "已抓取目标 t_a3f9c1（红色方块）并放回。", final
    assert robot_tools.calls == [
        ("detect_targets", None),
        ("grab_and_place", "t_a3f9c1"),
    ], robot_tools.calls
    completions = client.chat.completions
    assert len(completions.calls) == 3
    first_call = completions.calls[0]
    assert first_call["model"] == "test-model"
    assert first_call["tools"] is not None
    assert len(first_call["tools"]) == 2
    second_messages = completions.calls[1]["messages"]
    tool_messages = [
        message for message in second_messages if message["role"] == "tool"
    ]
    assert tool_messages, second_messages
    assert "t_a3f9c1" in tool_messages[0]["content"]
    assert "202.1" in tool_messages[0]["content"]
    assert agent.conversation_history[-1]["content"] == final
    final_call_messages = completions.calls[2]["messages"]
    grab_context = next(
        message
        for message in final_call_messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "call_2"
    )
    grab_payload = json.loads(grab_context["content"])
    assert set(grab_payload) == {
        "status", "sent", "error_code", "target_id", "color"
    }, grab_payload
    assert grab_payload["status"] == "ok"
    assert grab_payload["sent"] is True
    assert grab_payload["target_id"] == "t_a3f9c1"
    assert "100.7" not in grab_context["content"]
    assert "servo_pwms" not in grab_context["content"]
    assert "base_position_cm" not in grab_context["content"]
    print("TEST react_loop: PASS")

    # 第二轮请求应带上之前的历史
    completions.responses.append(make_response(content="好的"))
    second_final = agent.query("刚才做了什么？")
    assert second_final == "好的"
    second_call_messages = completions.calls[-1]["messages"]
    roles = [message["role"] for message in second_call_messages]
    assert roles == ["system", "user", "assistant", "user"], roles
    print("TEST history: PASS")

    # 未知工具与非法参数 JSON 不应让循环崩溃
    robot_tools2 = FakeRobotTools()
    client2 = FakeClient(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_x", "unknown_tool", "not-json")
                ]
            ),
            make_response(content="无法完成该操作。"),
        ]
    )
    agent2 = VisionGraspAgent(
        config=config,
        robot_tools=robot_tools2,
        client=client2,
        model="test-model",
    )
    result2 = agent2.query("随便做点什么")
    assert result2 == "无法完成该操作。", result2
    tool_messages = [
        message
        for message in client2.chat.completions.calls[1]["messages"]
        if message["role"] == "tool"
    ]
    assert tool_messages, "缺少工具结果消息"
    assert "未知工具" in tool_messages[0]["content"]
    print("TEST unknown_tool: PASS")

    # 报告提到从未真实出现过的 target_id 时，应打回重跑且不写入历史
    config_audit = Config()
    config_audit.agent.verbose = False
    config_audit.agent.max_iterations = 4
    robot_tools4 = FakeRobotTools()
    client4 = FakeClient(
        [
            make_response(
                tool_calls=[make_tool_call("call_1", "detect_targets", "{}")]
            ),
            make_response(content="已抓取目标 t_2b3f8e 并放回。"),
            make_response(content="已抓取目标 t_a3f9c1 并放回。"),
        ]
    )
    agent4 = VisionGraspAgent(
        config=config_audit,
        robot_tools=robot_tools4,
        client=client4,
        model="test-model",
    )
    result4 = agent4.query("抓取目标")
    assert result4 == "已抓取目标 t_a3f9c1 并放回。", result4
    assert len(client4.chat.completions.calls) == 3
    third_call_messages = client4.chat.completions.calls[2]["messages"]
    feedback = third_call_messages[-1]
    assert feedback["role"] == "user", feedback
    assert "报告审计未通过" in feedback["content"], feedback
    assert "t_2b3f8e 不存在" in feedback["content"], feedback
    assert "当前真实检测结果为：" in feedback["content"], feedback
    assert "t_a3f9c1(red)" in feedback["content"], feedback
    assert "请使用上述真实 target_id 调用工具" in feedback["content"], feedback
    # 假报告应从上下文里被删掉，只留简短作废记录
    assert all(
        "已抓取目标 t_2b3f8e 并放回。" not in str(message.get("content", ""))
        for message in third_call_messages
    ), third_call_messages
    assert all(
        message.get("role") != "assistant"
        or "已抓取目标" not in str(message.get("content", ""))
        for message in third_call_messages
    ), third_call_messages
    assert all(
        "上一轮报告因未通过审计已作废。" not in str(message.get("content", ""))
        for message in third_call_messages
    ), third_call_messages
    assert len(agent4.conversation_history) == 2
    assert agent4.conversation_history[-1]["content"] == result4
    print("TEST report_audit: PASS")

    # 从未调用过 detect 的报告：声明抓取/检测均会被打回，连续 2 次直接失败
    robot_tools5 = FakeRobotTools()
    client5 = FakeClient(
        [
            make_response(content="已抓取目标 t_a3f9c1 并放回。"),
            make_response(content="当前未检测到目标，未执行抓取。"),
        ]
    )
    agent5 = VisionGraspAgent(
        config=config_audit,
        robot_tools=robot_tools5,
        client=client5,
        model="test-model",
    )
    result5 = agent5.query("抓取红色方块")
    assert "报告审计连续 2 次未通过" in result5, result5
    assert "从未调用 detect_targets" in result5, result5
    assert len(client5.chat.completions.calls) == 2
    feedback5 = client5.chat.completions.calls[1]["messages"][-1]
    assert "报告审计未通过" in feedback5["content"], feedback5
    assert "声称抓取结果但从未调用 grab_and_place" in feedback5["content"], feedback5
    assert "t_a3f9c1 不存在" not in feedback5["content"], feedback5
    assert "当前真实检测结果为：无" in feedback5["content"], feedback5
    assert "请先调用 detect_targets" in feedback5["content"], feedback5
    assert robot_tools5.calls == [], robot_tools5.calls
    print("TEST report_audit_no_detect: PASS")

    # 声称检测结果但未调用 detect：打回后调用 detect 再报告可通过
    robot_tools7 = FakeRobotTools()
    client7 = FakeClient(
        [
            make_response(content="当前画面为空，没有目标。"),
            make_response(
                tool_calls=[make_tool_call("call_1", "detect_targets", "{}")]
            ),
            make_response(content="当前画面还有目标 t_a3f9c1（red）。"),
        ]
    )
    agent7 = VisionGraspAgent(
        config=config_audit,
        robot_tools=robot_tools7,
        client=client7,
        model="test-model",
    )
    result7 = agent7.query("看看桌面上有什么")
    assert result7 == "当前画面还有目标 t_a3f9c1（red）。", result7
    assert len(client7.chat.completions.calls) == 3
    feedback7 = client7.chat.completions.calls[1]["messages"][-1]
    assert "从未调用 detect_targets" in feedback7["content"], feedback7
    assert all(
        "当前画面为空，没有目标。" not in str(message.get("content", ""))
        for message in client7.chat.completions.calls[1]["messages"]
    ), client7.chat.completions.calls[1]["messages"]
    assert robot_tools7.calls == [
        ("detect_targets", None)
    ], robot_tools7.calls
    print("TEST report_audit_claims: PASS")

    # 连续 2 次审计失败应直接判定任务失败，不再继续消耗迭代
    config_limit = Config()
    config_limit.agent.verbose = False
    config_limit.agent.max_iterations = 20
    robot_tools6 = FakeRobotTools()
    client6 = FakeClient(
        [
            make_response(
                tool_calls=[make_tool_call("call_1", "detect_targets", "{}")]
            ),
            make_response(content="已抓取目标 t_2b3f8e 并放回。"),
            make_response(content="已抓取目标 t_6c7d0f 并放回。"),
            make_response(content="这份响应不应被调用。"),
        ]
    )
    agent6 = VisionGraspAgent(
        config=config_limit,
        robot_tools=robot_tools6,
        client=client6,
        model="test-model",
    )
    result6 = agent6.query("抓取目标")
    assert "报告审计连续 2 次未通过" in result6, result6
    assert "任务判定失败" in result6, result6
    assert len(client6.chat.completions.calls) == 3
    assert agent6.conversation_history == []
    print("TEST report_audit_retry_limit: PASS")

    # 达到最大迭代轮数后应停止并返回提示
    config_max = Config()
    config_max.agent.verbose = False
    config_max.agent.max_iterations = 1
    robot_tools3 = FakeRobotTools()
    client3 = FakeClient(
        [
            make_response(
                tool_calls=[make_tool_call("call_m", "detect_targets", "{}")]
            )
        ]
    )
    agent3 = VisionGraspAgent(
        config=config_max,
        robot_tools=robot_tools3,
        client=client3,
        model="test-model",
    )
    result3 = agent3.query("检查目标")
    assert "最大迭代轮数" in result3, result3
    assert len(client3.chat.completions.calls) == 1
    print("TEST max_iterations: PASS")

    agent.close()
    assert robot_tools.closed is True
    print("TEST close: PASS")

    print("ALL AGENT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
