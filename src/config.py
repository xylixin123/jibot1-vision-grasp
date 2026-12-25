"""项目集中配置：视觉、机械臂串口、LLM 与 Agent 参数。

配置来源为代码默认值 + 环境变量（支持项目根目录 .env）。
写法参考 agentic-rag 项目的 Config / LLMConfig。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    # 未安装 python-dotenv 时仍可用环境变量运行。
    def load_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL_PATH = str(
    PROJECT_ROOT
    / "assets"
    / "models"
    / "yolov8n-seg_openvino_model"
    / "yolov8n-seg.xml"
)

# 各 LLM 提供商的默认模型与接口地址；可用环境变量 LLM_MODEL / LLM_BASE_URL 覆盖。
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "dashscope": {
        "model": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "siliconflow": {
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "base_url": "https://api.siliconflow.cn/v1",
    },
    "doubao": {
        "model": "doubao-1-5-pro-32k-250115",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    },
    "kimi": {
        "model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
    },
    "moonshot": {
        "model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
    },
    "openrouter": {
        "model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
    "groq": {
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "together": {
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "base_url": "https://api.together.xyz/v1",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
    },
}

# 提供商 -> 读取 API Key 的环境变量名。
PROVIDER_ENV_KEYS: dict[str, str] = {
    "dashscope": "DASHSCOPE_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "bailian": "DASHSCOPE_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
    "doubao": "ARK_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


@dataclass
class LLMConfig:
    """LLM 提供商配置。"""

    provider: str = "kimi"
    model: str | None = None
    api_key: str | None = None
    temperature: float = 0.2
    max_tokens: int = 1024

    def get_client_config(self) -> tuple[dict[str, Any], str]:
        """返回 OpenAI 客户端参数和模型名。

        返回:
            (client_kwargs, model)：client_kwargs 可直接传给 OpenAI(...)。

        异常:
            缺少 API Key 或模型名时抛出 ValueError。
        """
        provider = self.provider.lower()
        provider = {"qwen": "dashscope", "bailian": "dashscope"}.get(
            provider, provider
        )
        defaults = PROVIDER_DEFAULTS.get(provider, {})
        env_key = PROVIDER_ENV_KEYS.get(provider, "")
        api_key = (
            self.api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv(env_key, "")
        )
        if not api_key:
            raise ValueError(
                f"未找到提供商 {provider} 的 API Key，请设置 "
                f"{env_key or '对应环境变量'} 或 LLM_API_KEY"
            )
        model = (
            self.model
            or os.getenv("LLM_MODEL")
            or defaults.get("model")
        )
        if not model:
            raise ValueError(
                f"未指定模型：请设置 LLM_MODEL 或 --model（提供商 {provider}）"
            )
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        base_url = os.getenv("LLM_BASE_URL") or defaults.get("base_url")
        if base_url:
            client_kwargs["base_url"] = base_url
        return client_kwargs, str(model)


@dataclass
class RobotConfig:
    """摄像头、机械臂串口与视觉参数。"""

    camera_index: int = 0
    arm_serial_port: str = "COM6"
    arm_serial_baudrate: int = 115200
    model_path: str = DEFAULT_MODEL_PATH
    confidence_threshold: float = 0.05
    block_height_mm: float = 30.0
    same_target_tolerance_mm: float = 30.0
    warmup_frames: int = 15


@dataclass
class AgentConfig:
    """Agent 运行与安全参数。"""

    max_iterations: int = 20
    conversation_history_limit: int = 20
    verbose: bool = True


@dataclass
class Config:
    """项目总配置。"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量构建配置，未设置的项保留默认值。"""

        config = cls()

        if provider := os.getenv("LLM_PROVIDER"):
            config.llm.provider = provider
        if model := os.getenv("LLM_MODEL"):
            config.llm.model = model
        if temperature := os.getenv("LLM_TEMPERATURE"):
            config.llm.temperature = float(temperature)
        if max_tokens := os.getenv("LLM_MAX_TOKENS"):
            config.llm.max_tokens = int(max_tokens)

        if camera_index := os.getenv("CAMERA_INDEX"):
            config.robot.camera_index = int(camera_index)
        if port := os.getenv("ARM_SERIAL_PORT"):
            config.robot.arm_serial_port = port
        if baudrate := os.getenv("ARM_SERIAL_BAUDRATE"):
            config.robot.arm_serial_baudrate = int(baudrate)
        if model_path := os.getenv("YOLO_MODEL_PATH"):
            config.robot.model_path = model_path
        if threshold := os.getenv("CONFIDENCE_THRESHOLD"):
            config.robot.confidence_threshold = float(threshold)

        if max_iterations := os.getenv("AGENT_MAX_ITERATIONS"):
            config.agent.max_iterations = int(max_iterations)
        if verbose := os.getenv("AGENT_VERBOSE"):
            config.agent.verbose = verbose.strip().lower() not in {
                "0", "false", "no", "off",
            }

        return config
