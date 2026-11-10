"""YOLO 适配器使用的异常类型。"""


class YoloAdapterError(RuntimeError):
    """YOLO 适配器错误的基类。"""


class InvalidYoloDataError(YoloAdapterError):
    """检测结果或调用参数中的字段不合法。"""
