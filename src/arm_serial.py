"""通过串口向机械臂控制器发送总线舵机原生命令。

协议（实测 COM6 / 115200）：
- 命令格式：`#IDP位置T时间!`，每个舵机一段，4 段连在一起发送。
- 控制器会把收到的命令原样回显；回显里包含发出的命令即视为成功。
- 串口打不开、收发失败、回显超时或回显不符时抛 ArmSerialError。
"""

from __future__ import annotations

import time


__all__ = [
    "DEFAULT_BAUDRATE",
    "DEFAULT_TIMEOUT_S",
    "ArmSerialError",
    "ArmSerialLink",
]


DEFAULT_BAUDRATE = 115200
DEFAULT_TIMEOUT_S = 0.5


class ArmSerialError(RuntimeError):
    """串口打开失败、收发失败、回显超时或回显不符时抛出。"""


class ArmSerialLink:
    """按行收发文本命令的串口连接。

    可传入现成的串口对象（具备 write / readline / close）便于测试。
    """

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        serial_port: object | None = None,
    ) -> None:
        """打开串口或复用传入的串口对象。

        参数:
            port:
                串口名，例如 "COM6"。
            baudrate:
                波特率，默认 115200。
            timeout_s:
                等待回显的最长秒数。
            serial_port:
                已有的串口对象；传入时不打开新串口（测试用）。

        异常:
            参数不合法或串口打开失败时抛出 ValueError / ArmSerialError。
        """

        if not isinstance(port, str) or not port:
            raise ValueError("port 不能为空")
        if int(baudrate) <= 0:
            raise ValueError("baudrate 必须大于零")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s 必须大于零")

        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)

        if serial_port is None:
            try:
                import serial
            except ImportError as exc:
                raise ArmSerialError("缺少 pyserial，请先安装") from exc
            try:
                serial_port = serial.Serial(
                    port,
                    baudrate=self.baudrate,
                    timeout=self.timeout_s,
                    write_timeout=self.timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                raise ArmSerialError(
                    f"无法打开串口 {port}：{exc}"
                ) from exc
            # 打开串口会让控制器重启，等它启动完并清掉启动信息。
            time.sleep(0.4)
            reset = getattr(serial_port, "reset_input_buffer", None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001
                    pass

        self._serial = serial_port
        self._closed = False

    def send_command(self, command: str) -> str:
        """发送一段原生命令并等待控制器回显。

        参数:
            command:
                以 "!" 结尾的单段原生命令，例如 "#000P1500T0800!"。

        返回:
            控制器回显文本（去掉首尾空白）。

        异常:
            串口已关闭、命令非法、收发失败、回显超时或回显不符时抛出
            ArmSerialError。
        """

        if self._closed:
            raise ArmSerialError("串口已关闭")
        if (
            not isinstance(command, str)
            or not command
            or not command.endswith("!")
        ):
            raise ValueError("原生命令必须是非空且以 ! 结尾的文本")

        # 丢掉上次残留（例如控制器启动时打印的检查信息）。
        reset = getattr(self._serial, "reset_input_buffer", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001
                pass

        payload = command.encode("utf-8")
        try:
            self._serial.write(payload)
        except Exception as exc:  # noqa: BLE001
            raise ArmSerialError(f"串口收发失败：{exc}") from exc

        buffer = self._read_echo(payload)
        reply = buffer.decode("utf-8", errors="replace").strip()
        if not reply:
            raise ArmSerialError("等待控制器回显超时")
        if command not in reply:
            raise ArmSerialError(f"控制器回显不符：{reply!r}")
        return reply

    def send_commands(self, commands: tuple[str, ...] | list[str]) -> list[str]:
        """逐段发送命令，每段都等回显确认后再发下一段。

        控制器一次收到多段时可能漏回显，所以必须逐段发送。
        """

        if not commands:
            raise ValueError("命令列表不能为空")
        return [self.send_command(command) for command in commands]

    def _read_echo(self, payload: bytes) -> bytes:
        """轮询读取，直到回显包含 payload 或超时。"""

        deadline = time.monotonic() + self.timeout_s
        buffer = b""
        while time.monotonic() < deadline:
            waiting = int(getattr(self._serial, "in_waiting", 0) or 0)
            if waiting <= 0:
                time.sleep(0.005)
                continue
            try:
                chunk = self._serial.read(waiting)
            except Exception as exc:  # noqa: BLE001
                raise ArmSerialError(f"串口收发失败：{exc}") from exc
            if chunk:
                buffer += chunk
                if payload in buffer:
                    return buffer
        return buffer

    def close(self) -> None:
        """关闭串口，重复调用不报错。"""

        if self._closed:
            return
        self._closed = True
        try:
            self._serial.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> ArmSerialLink:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
