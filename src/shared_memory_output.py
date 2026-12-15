"""使用固定 88 字节记录，向 C++ 发布最新视觉结果。"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from multiprocessing import shared_memory

from vision_pipeline import VisionFrameResult


__all__ = [
    "COLOR_CODES",
    "RECORD_SIZE",
    "SharedMemoryPublisher",
    "VisionSharedRecord",
    "read_shared_record",
]


@dataclass(frozen=True, slots=True)
class VisionSharedRecord:
    """从共享内存读取到的一条视觉记录。

    属性:
        sequence:
            偶数写入序号；序号变化表示出现了新记录。
        timestamp_ns:
            视觉结果产生的 Unix 纳秒时间。
        frame_id:
            视觉流水线的画面编号。
        valid:
            当前是否存在可抓取的颜色目标。
        color_code:
            1–4 分别表示红、蓝、绿、黄；0 表示无目标。
        x_mm / y_mm / z_mm:
            机械臂后续使用的工作平面坐标。
        pixel_u / pixel_v:
            原图中的目标颜色中心。
        source_code:
            1 表示颜色识别，2 表示 YOLO。
    """

    sequence: int
    timestamp_ns: int
    frame_id: int
    valid: bool
    color_code: int
    x_mm: float
    y_mm: float
    z_mm: float
    pixel_u: float
    pixel_v: float
    source_code: int


def read_shared_record(
    memory_name: str | None = None,
    max_attempts: int = 5,
) -> VisionSharedRecord:
    """读取最新一条完整视觉记录。

    参数:
        memory_name:
            共享内存名称；None 表示使用默认名称。
        max_attempts:
            写入期间检测到序号变化时允许的最大重试次数。

    返回:
        一段序号稳定的完整记录。

    异常:
        max_attempts 不合法、记录头错误或持续无法读取时抛出异常。
    """

    if max_attempts <= 0:
        raise ValueError("max_attempts 必须大于零")
    if memory_name is None:
        memory_name = DEFAULT_MEMORY_NAME

    memory = shared_memory.SharedMemory(name=memory_name, create=False)
    try:
        if memory.size < RECORD_SIZE:
            raise ValueError(
                f"共享内存过小：需要 {RECORD_SIZE}，实际 {memory.size}"
            )

        buffer = memory.buf
        for _ in range(max_attempts):
            before = SEQUENCE_STRUCT.unpack_from(
                buffer,
                SEQUENCE_OFFSET,
            )[0]
            if before % 2 != 0:
                continue

            snapshot = bytes(buffer[:RECORD_SIZE])
            after = SEQUENCE_STRUCT.unpack_from(
                snapshot,
                SEQUENCE_OFFSET,
            )[0]
            if before != after or after % 2 != 0:
                continue
            return _unpack_record(snapshot)
    finally:
        memory.close()

    raise RuntimeError("共享内存持续处于写入状态，读取失败")


class SharedMemoryPublisher:
    """创建共享内存，并持续覆盖写入最新视觉结果。"""

    def __init__(self, memory_name: str | None = None) -> None:
        """创建或连接命名共享内存。

        参数:
            memory_name:
                共享内存名称；None 表示使用默认名称。

        异常:
            名称为空、共享内存尺寸不兼容或系统创建失败时抛出异常。
        """

        if memory_name is None:
            memory_name = DEFAULT_MEMORY_NAME
        if not memory_name:
            raise ValueError("memory_name 不能为空")

        self.memory_name = memory_name
        self._memory = _open_shared_memory(memory_name)
        self._buffer = self._memory.buf
        self._closed = False
        self._next_sequence = 1

        # 启动时先发布无目标，避免 C++ 使用旧进程留下的坐标。
        self._write_record(
            _RecordPayload(
                timestamp_ns=0,
                frame_id=0,
                valid=False,
                color_code=0,
                source_code=0,
                position_mm=(0.0, 0.0, 0.0),
                pixel_center=(0.0, 0.0),
            )
        )

    def publish(self, result: VisionFrameResult) -> int:
        """发布一帧视觉结果。

        参数:
            result:
                视觉流水线返回的完整单帧结果。

        返回:
            写入完成后的偶数序号。

        异常:
            发布器已关闭、帧号或时间非法、目标字段不一致时抛出异常。
        """

        if self._closed:
            raise RuntimeError("SharedMemoryPublisher 已关闭")
        if result.frame_id < 0 or result.timestamp_ns < 0:
            raise ValueError("frame_id 和 timestamp_ns 不能为负数")

        payload = self._build_payload(result)
        return self._write_record(payload)

    def close(self, unlink: bool = False) -> None:
        """释放共享内存资源。

        参数:
            unlink:
                True 时同时删除命名共享内存；默认只关闭当前句柄。
        """

        if self._closed:
            return
        self._closed = True
        self._buffer.release()
        self._memory.close()
        if unlink:
            try:
                self._memory.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> SharedMemoryPublisher:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _build_payload(
        self,
        result: VisionFrameResult,
    ) -> _RecordPayload:
        """校验单帧结果，并转换成固定记录字段。"""

        target = result.selected_target
        position = result.workspace_position_mm
        if (target is None) != (position is None):
            raise ValueError("目标和工作平面坐标必须同时存在或同时为空")
        if target is None:
            return _RecordPayload(
                timestamp_ns=result.timestamp_ns,
                frame_id=result.frame_id,
                valid=False,
                color_code=0,
                source_code=0,
                position_mm=(0.0, 0.0, 0.0),
                pixel_center=(0.0, 0.0),
            )

        if target.label not in COLOR_CODES:
            raise ValueError(f"共享内存只接受颜色目标：{target.label}")
        if target.source != "color":
            raise ValueError("共享内存有效目标必须来自颜色识别")
        if target.frame_id != result.frame_id:
            raise ValueError("目标 frame_id 与整帧结果不一致")
        if target.timestamp_ns != result.timestamp_ns:
            raise ValueError("目标 timestamp_ns 与整帧结果不一致")
        if len(position) != 3:
            raise ValueError("workspace_position_mm 必须包含 X、Y、Z")

        return _RecordPayload(
            timestamp_ns=result.timestamp_ns,
            frame_id=result.frame_id,
            valid=True,
            color_code=COLOR_CODES[target.label],
            source_code=SOURCE_CODES[target.source],
            position_mm=tuple(float(value) for value in position),
            pixel_center=target.pixel_center,
        )

    def _write_record(self, payload: _RecordPayload) -> int:
        """使用奇偶序号保护，覆盖写入一条完整记录。"""

        odd_sequence = self._next_sequence
        even_sequence = odd_sequence + 1
        self._next_sequence = even_sequence + 1

        # 奇数表示正在写入，C++ 此时不会接受该记录。
        _write_u64(self._buffer, SEQUENCE_OFFSET, odd_sequence)
        record = _pack_record(0, payload)

        # sequence 单独保持为奇数，因此写入其余字段时跳过这 8 字节。
        self._buffer[:SEQUENCE_OFFSET] = record[:SEQUENCE_OFFSET]
        self._buffer[SEQUENCE_OFFSET + SEQUENCE_STRUCT.size:RECORD_SIZE] = (
            record[SEQUENCE_OFFSET + SEQUENCE_STRUCT.size:]
        )

        # 偶数表示整条记录已经写完。
        _write_u64(self._buffer, SEQUENCE_OFFSET, even_sequence)
        return even_sequence


# ---------------------------------------------------------------------------
# 以下为内部实现和固定协议配置。
# ---------------------------------------------------------------------------

MAGIC = 0x56534931
VERSION = 1
DEFAULT_MEMORY_NAME = "Local\\RobotVisionSharedMemoryV1"

COLOR_CODES = {
    "red": 1,
    "blue": 2,
    "green": 3,
    "yellow": 4,
}
SOURCE_CODES = {
    "color": 1,
    "yolo": 2,
}

# Python 与 C++ 共用的固定布局，小端、无填充。
RECORD_STRUCT = struct.Struct("<IHHQQQIIdddddII")
RECORD_SIZE = RECORD_STRUCT.size
SEQUENCE_OFFSET = 8
SEQUENCE_STRUCT = struct.Struct("<Q")


@dataclass(frozen=True, slots=True)
class _RecordPayload:
    """写入前整理好的固定字段。"""

    timestamp_ns: int
    frame_id: int
    valid: bool
    color_code: int
    source_code: int
    position_mm: tuple[float, float, float]
    pixel_center: tuple[float, float]


def _write_u64(buffer: memoryview, offset: int, value: int) -> None:
    """把无符号 64 位整数写入共享内存。"""

    buffer[offset:offset + SEQUENCE_STRUCT.size] = (
        SEQUENCE_STRUCT.pack(value)
    )


def _pack_record(sequence: int, payload: _RecordPayload) -> bytes:
    """按照固定布局把记录打包为 88 字节。"""

    return RECORD_STRUCT.pack(
        MAGIC,
        VERSION,
        RECORD_SIZE,
        sequence,
        payload.timestamp_ns,
        payload.frame_id,
        int(payload.valid),
        payload.color_code,
        payload.position_mm[0],
        payload.position_mm[1],
        payload.position_mm[2],
        payload.pixel_center[0],
        payload.pixel_center[1],
        payload.source_code,
        0,
    )


def _unpack_record(snapshot: bytes) -> VisionSharedRecord:
    """校验记录头并转换字节快照。"""

    (
        magic,
        version,
        record_size,
        sequence,
        timestamp_ns,
        frame_id,
        valid,
        color_code,
        x_mm,
        y_mm,
        z_mm,
        pixel_u,
        pixel_v,
        source_code,
        _reserved,
    ) = RECORD_STRUCT.unpack(snapshot)

    if (
        magic != MAGIC
        or version != VERSION
        or record_size != RECORD_SIZE
    ):
        raise ValueError("共享内存记录头无效")

    return VisionSharedRecord(
        sequence=sequence,
        timestamp_ns=timestamp_ns,
        frame_id=frame_id,
        valid=bool(valid),
        color_code=color_code,
        x_mm=x_mm,
        y_mm=y_mm,
        z_mm=z_mm,
        pixel_u=pixel_u,
        pixel_v=pixel_v,
        source_code=source_code,
    )


def _open_shared_memory(memory_name: str) -> shared_memory.SharedMemory:
    """创建共享内存；同名区域存在时连接已有区域。"""

    try:
        return shared_memory.SharedMemory(
            name=memory_name,
            create=True,
            size=RECORD_SIZE,
        )
    except FileExistsError:
        memory = shared_memory.SharedMemory(
            name=memory_name,
            create=False,
        )
        if memory.size < RECORD_SIZE:
            actual_size = memory.size
            memory.close()
            raise ValueError(
                f"共享内存过小：需要 {RECORD_SIZE}，实际 {actual_size}"
            )
        return memory
