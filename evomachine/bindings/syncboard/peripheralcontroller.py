from __future__ import annotations

from typing import Any
from contextlib import nullcontext

from syncboard.command import Command

from syncboard.syncboardcontroller import SyncBoardController

from evomachine.peripherals.peripheralcontrollers import SerialPeripheralController, SerialPeripheralControllerConfig
from evomachine.bindings.binding_types import BindingType
from evomachine.config import configure_binding_loggers


class SyncBoardPeripheralController(SerialPeripheralController):
    """
    Peripheral controller for a SyncBoard serial controller.

    Device bindings should receive this controller and access the shared
    SyncBoard connection through the syncboard attribute.
    """

    _backend_attribute = "syncboard"

    DEFAULT_NAME = "SyncBoard Peripheral Controller"
    DEFAULT_HWID = "16C0:0483"

    def __init__(
            self,
            syncboard: SyncBoardController,
            name: str = "",
            close_on_shutdown: bool = True,
    ):
        configure_binding_loggers()
        self.syncboard: SyncBoardController = syncboard
        super().__init__(name=name or self.DEFAULT_NAME, close_on_shutdown=close_on_shutdown)

    @classmethod
    def default_config(cls) -> SerialPeripheralControllerConfig:
        return SerialPeripheralControllerConfig(
            binding=BindingType.SYNCBOARD,
            name=cls.DEFAULT_NAME,
            hwid=cls.DEFAULT_HWID,
        )

    @classmethod
    def from_serial_port(
            cls,
            port: str,
            name: str = "",
            close_on_shutdown: bool = True,
            **syncboard_options: Any,
    ) -> "SyncBoardPeripheralController":
        syncboard = SyncBoardController.from_serial_port(port=port, **syncboard_options)
        return cls(syncboard=syncboard, name=name or cls.DEFAULT_NAME, close_on_shutdown=close_on_shutdown)

    def _get_serial_controller(self) -> SyncBoardController:
        return self.syncboard

    def _initialise(self, force: bool = False) -> bool:
        self._ensure_connection()
        if force:
            self.syncboard.disable_system()
        self.syncboard.initialise(force_init=force)
        return self.syncboard.is_initialised()

    def _check_is_alive(self) -> bool:
        if self.syncboard is None:
            return False
        connection = getattr(self.syncboard, "connection", None)
        serial_connection = getattr(connection, "connection", None)
        is_open = getattr(serial_connection, "is_open", None)
        if isinstance(is_open, bool) and not is_open:
            return False
        if connection is None:
            return False
        probe = getattr(connection, "send_command", None)
        if not callable(probe):
            return bool(is_open)
        # readDI reads an input without changing outputs or system configuration.
        # Bypass the SDK's automatic reconnect loop during a status check.
        with getattr(self.syncboard, "_lock", nullcontext()):
            responses = probe(Command.format(Command.READ_DI, 1), wait_time=0.05)
        return any(response.strip() in {"$readDI/0#%", "$readDI/1#%"}
                   for response in responses)

    def _stop(self) -> None:
        if self.syncboard is None:
            return
        self.syncboard.disable_system()

    def _before_disconnect(self, force: bool = False) -> None:
        if self.syncboard is None:
            return
        if self.syncboard.is_initialised():
            self.syncboard.finalise()
