"""Hardware-free fakes shared by the test modules."""

from __future__ import annotations

from typing import Any


class FakeRobot:
    """Stands in for the SO101 follower (COM6)."""

    def __init__(self, fail_on_action: bool = False) -> None:
        self.connected = False
        self.actions: list[dict[str, Any]] = []
        self.fail_on_action = fail_on_action

    def connect(self, calibrate: bool = True) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if self.fail_on_action:
            raise RuntimeError("simulated motor failure")
        self.actions.append(action)
        return action


class FakeLeader:
    """Stands in for the SO101 leader (COM5)."""

    def __init__(self) -> None:
        self.connected = False

    def connect(self, calibrate: bool = True) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_action(self) -> dict[str, float]:
        return {"shoulder_pan.pos": 0.0}


class FakeProcess:
    """Stands in for a subprocess.Popen rollout handle."""

    def __init__(self, args: list[str], **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.pid = 4242
        self.stdout = None
        self._returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.waited = False
        self.hang_on_terminate = False

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self.hang_on_terminate:
            self._returncode = -15

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        import subprocess

        if self._returncode is None:
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=self.args, timeout=timeout)
            self._returncode = 0
        self.waited = True
        return self._returncode

    def finish(self, returncode: int = 0) -> None:
        self._returncode = returncode


class FakePolicyRunner:
    """Minimal PolicyRunnerProtocol implementation for controller tests."""

    def __init__(self) -> None:
        self._running = False
        self.start_calls: list[tuple[str, str, float]] = []
        self.stop_calls = 0
        self.fail_on_start = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, skill_name: str, task: str, duration_s: float) -> list[str]:
        if self.fail_on_start:
            raise RuntimeError("simulated rollout launch failure")
        self.start_calls.append((skill_name, task, duration_s))
        self._running = True
        return ["lerobot-rollout"]

    def stop(self, timeout_s: float = 10.0) -> None:
        self.stop_calls += 1
        self._running = False


class FakeFrame:
    """Just enough of a numpy image for the camera code (shape + truthiness)."""

    def __init__(self, width: int, height: int) -> None:
        self.shape = (height, width, 3)


class FakeVideoCapture:
    """Configurable fake for cv2.VideoCapture."""

    def __init__(
        self,
        opened: bool = True,
        actual: dict[int, float] | None = None,
        honor_requests: bool = True,
        read_ok: bool = True,
    ) -> None:
        self.opened = opened
        self.props: dict[int, float] = dict(actual or {})
        self.honor_requests = honor_requests
        self.read_ok = read_ok
        self.released = False
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:  # noqa: N802 (cv2 API name)
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.set_calls.append((prop, value))
        if self.honor_requests:
            self.props[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def read(self) -> tuple[bool, Any]:
        from camera_manager import CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH

        if not self.read_ok:
            return False, None
        width = int(self.props.get(CAP_PROP_FRAME_WIDTH, 0))
        height = int(self.props.get(CAP_PROP_FRAME_HEIGHT, 0))
        return True, FakeFrame(width, height)

    def release(self) -> None:
        self.released = True


class FakeCv2:
    """Injectable stand-in for the cv2 module."""

    def __init__(self, capture: FakeVideoCapture | None = None) -> None:
        self.capture = capture or FakeVideoCapture()
        self.captures_created: list[tuple[Any, int]] = []
        self.imwrite_calls: list[str] = []
        self.imwrite_ok = True

    def VideoCapture(self, index: Any, backend: int) -> FakeVideoCapture:  # noqa: N802
        self.captures_created.append((index, backend))
        return self.capture

    def imwrite(self, path: str, frame: Any) -> bool:  # noqa: ARG002
        self.imwrite_calls.append(path)
        return self.imwrite_ok

    def imshow(self, *_args: Any) -> None:
        pass

    def waitKey(self, _delay: int) -> int:  # noqa: N802
        return ord("q")  # close previews immediately in tests

    def destroyAllWindows(self) -> None:  # noqa: N802
        pass
