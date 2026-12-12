"""Connection lifecycle for the externally managed Micro-Manager application."""
from __future__ import annotations

from typing import Any, Callable
import time

from evomachine.config import get_logger
from evomachine.peripherals.peripheralcontrollers import PeripheralController


logger = get_logger(name=__name__)


class MMCPeripheralController(PeripheralController):
    DEFAULT_NAME = "Micro-Manager Peripheral Controller"

    def __init__(self, name: str = DEFAULT_NAME, *, core: Any = None, studio: Any = None,
                 core_factory: Callable | None = None, studio_factory: Callable | None = None,
                 port: int = 4827, timeout_ms: int = 1000):
        super().__init__(name)
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.core = core
        self.studio = studio
        self.core_factory = core_factory
        self.studio_factory = studio_factory
        self.port = port
        self.timeout_ms = timeout_ms
        self.warning: str | None = None
        self._bridges = []
        self._uses_java_bridge = False

    def _initialise(self, force: bool = False) -> bool:
        if self.core is None:
            factory = self.core_factory
            if factory is None:
                from pycromanager import Core
                from pyjavaz.bridge import Bridge
                # The SDK's constructor timeout only bounds its handshake. Bound
                # remote requests too, including health checks and cleanup.
                bridge = Bridge.create_or_get_existing_bridge(port=self.port, timeout=self.timeout_ms)
                self._bound_bridge(bridge)
                self._uses_java_bridge = True
                factory = Core
            self.core = factory(port=self.port, timeout=self.timeout_ms)
        self.warning = None
        if self.studio is None:
            try:
                factory = self.studio_factory
                if factory is None:
                    from pycromanager import Studio
                    factory = Studio
                self.studio = factory(port=self.port, timeout=self.timeout_ms)
            except Exception as error:
                logger.exception("Micro-Manager Studio connection failed; continuing without Studio.")
                self.warning = f"Studio unavailable: {type(error).__name__}: {error}"
        if self._uses_java_bridge:
            self._bound_bridge(self.core._bridge)
        return self._check_is_alive()

    def _bound_bridge(self, bridge) -> None:
        """Keep the SDK adapter's remote waits finite without editing the SDK."""
        if bridge in self._bridges:
            return
        self._bridges.append(bridge)
        original = bridge.send_and_receive

        def bounded(message, timeout=None, give_up_condition=None):
            deadline = time.monotonic() + self.timeout_ms / 1000
            def done():
                return time.monotonic() >= deadline or (
                    give_up_condition is not None and give_up_condition())
            result = original(message, timeout=0.05, give_up_condition=done)
            if result is None and time.monotonic() >= deadline:
                raise TimeoutError(f"Micro-Manager did not respond within {self.timeout_ms} ms")
            return result

        bridge.send_and_receive = bounded

    def _check_is_alive(self) -> bool:
        if self.core is None:
            return False
        self.core.get_version_info()
        return True

    def _stop(self) -> None:
        # Do not stop the external application or manipulate a failed connection.
        return

    def _shutdown(self, force: bool = False) -> None:
        objects = (self.studio, self.core)
        self.studio = self.core = None
        bridges, self._bridges = self._bridges, []
        errors = []
        for obj in objects:
            if obj is None:
                continue
            try:
                # pyjavaz owns client-side bridges; closing one releases its sockets,
                # without issuing a remote Micro-Manager shutdown command.
                bridge = getattr(obj, "_bridge", None)
                if bridge is not None:
                    bridge.close()
                elif callable(getattr(obj, "close", None)):
                    obj.close()
            except Exception as error:
                errors.append(str(error))
        for bridge in bridges:
            try:
                bridge.close()
            except Exception as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError("; ".join(errors))
