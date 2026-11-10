"""YOLO 分割模型的 OpenVINO GPU 加载和单图推理适配器。"""

import numpy as np
from pathlib import Path

# 兼容两种运行方式：作为 src 包导入，或直接从 src 目录运行。
if __package__:
    from .yolo_errors import (
        InvalidYoloDataError,
        YoloAdapterError,
    )
else:
    from yolo_errors import (
        InvalidYoloDataError,
        YoloAdapterError,
    )


# YoloSegmenter 统一管理模型配置、OpenVINO GPU 加载和单图推理。
class YoloSegmenter:
    """管理 YOLO 分割模型所需的基础配置。"""

    def __init__(
        self,
        model_path: str | Path,
        image_size: int = 640,
        device: str = "intel:gpu",
    ) -> None:
        """创建对象时保存并检查模型配置。"""
        # 统一转换为 Path 对象，后续可以方便地读取文件名和后缀。
        path = Path(model_path)

        # 模型路径必须指向真实存在的文件，否则后续将无法加载模型。
        if not path.is_file():
            raise YoloAdapterError(f"模型文件不存在：{path}")

        # 保存模型路径，供后续 load() 加载模型时使用。
        self.model_path = path

        # YOLO 的输入边长应当是 32 的正整数倍，例如 320、416、640。
        # bool 是 int 的子类，因此必须额外排除 True 和 False。
        if (
            isinstance(image_size, bool)
            or not isinstance(image_size, int)
            or image_size <= 0
            or image_size % 32 != 0
        ):
            raise YoloAdapterError("image_size 必须是 32 的正整数倍")

        # 保存合法的输入尺寸，供后续图片缩放和推理使用。
        self.image_size = image_size

        # 当前项目固定使用 OpenVINO 的 Intel GPU 后端。
        # 暂时只检查配置名称，后续小任务再检查电脑是否真的有可用 GPU。
        if device != "intel:gpu":
            raise YoloAdapterError("device 当前必须为 intel:gpu")

        # 延迟导入 OpenVINO，避免仅使用检测结果数据类时强制加载推理组件。
        try:
            from openvino import Core

            # 只创建一个 Core，后续加载模型时继续复用。
            core = Core()
            available_devices = core.get_available_devices()
        except ImportError as exc:
            # 缺少 OpenVINO 时说明应使用项目虚拟环境。
            raise YoloAdapterError(
                "无法导入 OpenVINO，请使用项目 .venv 环境"
            ) from exc
        except Exception as exc:
            # Core 创建或设备查询失败时保留底层原因。
            raise YoloAdapterError(
                f"无法读取 OpenVINO 设备列表：{exc}"
            ) from exc

        # OpenVINO 可能将同一张显卡报告为 GPU 或 GPU.0，因此两种名称都接受。
        if not any(
            name == "GPU" or name.startswith("GPU.")
            for name in available_devices
        ):
            # 找不到 GPU 时拒绝继续，确保后续不会静默回退到 CPU。
            raise YoloAdapterError(
                f"未检测到 OpenVINO Intel GPU，可用设备：{available_devices}"
            )

        # 保存设备配置，供后续编译 OpenVINO 模型时使用。
        self.device = device

        # 保存已经创建的 Core，load() 不再重复创建。
        self._core = core

        # 模型还没有加载，因此先保存为 None。
        # 后续 load() 成功执行后，这里会替换成已经加载的模型对象。
        self.model = None

    def load(self) -> None:
        """将 OpenVINO 模型编译到 Intel GPU，供后续推理复用。"""
        # 模型已经加载过时直接返回，避免重复编译造成不必要的等待。
        if self.model is not None:
            return

        # 当前 load() 只接受 OpenVINO IR 模型入口文件 .xml。
        if self.model_path.suffix.lower() != ".xml":
            raise YoloAdapterError("OpenVINO 模型加载必须使用 .xml 文件")

        # .xml 必须和同名 .bin 配合使用，缺少任意一个都无法加载模型。
        bin_path = self.model_path.with_suffix(".bin")
        if not bin_path.is_file():
            raise YoloAdapterError(
                f"OpenVINO 模型的 .bin 文件不存在：{bin_path}"
            )

        # 延迟导入 OpenVINO，避免只创建配置对象时加载推理运行库。
        try:
            from openvino import Layout, Type, preprocess
        except ImportError as exc:
            # 缺少 OpenVINO 时提示使用项目虚拟环境并保留原始异常。
            raise YoloAdapterError(
                "无法导入 OpenVINO，请使用项目 .venv 环境"
            ) from exc

        try:
            # 先读取原始模型，并建立 OpenVINO 预处理对象。
            model = self._core.read_model(str(self.model_path))
            processor = preprocess.PrePostProcessor(model)
            input_info = processor.input(0)

            # 外部图片使用 0–255 的 uint8 像素，后续由 OpenVINO 转换为模型需要的类型。
            input_info.tensor().set_element_type(Type.u8)

            # 告诉 OpenVINO：输入图片来自 OpenCV，颜色顺序是 BGR。
            input_info.tensor().set_color_format(preprocess.ColorFormat.BGR)

            # 外部图片采用 NHWC 布局，即批次×高×宽×颜色通道。
            input_info.tensor().set_layout(Layout("NHWC"))

            # 模型内部使用 NCHW 布局，即批次×颜色通道×高×宽。
            input_info.model().set_layout(Layout("NCHW"))

            # 高和宽允许变化，不再固定为某一张图片的尺寸。
            input_info.tensor().set_spatial_dynamic_shape()

            # 将 BGR 的蓝色和红色通道交换，转换为模型需要的 RGB。
            input_info.preprocess().reverse_channels()

            # 明确告诉 OpenVINO 目标尺寸是 640×640。
            # 不再让它自行推断高度和宽度，避免生成错误的 640×3 形状。
            input_info.preprocess().resize(
                preprocess.ResizeAlgorithm.RESIZE_LINEAR,
                self.image_size,
                self.image_size,
            )

            # 将 uint8 像素转换为 float32，并把像素值除以 255。
            # 归一化后，黑色为 0.0，白色为 1.0。
            input_info.preprocess().convert_element_type(Type.f32)
            input_info.preprocess().scale(255.0)

            # 所有图片预处理均已加入模型，现编译到 Intel GPU。
            self.model = self._core.compile_model(processor.build(), "GPU")
        except Exception as exc:
            # 编译失败时保留底层原因，便于排查驱动、模型或设备问题。
            raise YoloAdapterError(f"OpenVINO GPU 模型加载失败：{exc}") from exc

    def infer(self, image: np.ndarray) -> list[np.ndarray]:
        """用已加载的 GPU 模型处理一张 BGR 图片并返回原始输出。"""
        # 必须先加载模型，否则没有可以执行推理的对象。
        if self.model is None:
            raise YoloAdapterError("模型尚未加载，请先调用 load()")

        # 当前接口接收 OpenCV 常见的 H×W×3 uint8 彩色图片。
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise InvalidYoloDataError("image 必须是 H×W×3 的 uint8 图片")

        # GPU 预处理要求输入包含批次维度，因此变为 1×H×W×3。
        model_input = np.ascontiguousarray(image[None])

        # 执行一次 GPU 推理。
        raw_outputs = self.model(model_input)

        # 按模型输出顺序一次性取出检测结果和掩码原型。
        return [
            np.array(raw_outputs[output_port])
            for output_port in self.model.outputs
        ]


