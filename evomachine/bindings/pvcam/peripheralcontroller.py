"""PVCAM SDK and camera connection ownership."""
from __future__ import annotations

from typing import Any

from evomachine.peripherals.peripheralcontrollers import PeripheralController


class PVCAMPeripheralController(PeripheralController):
    DEFAULT_NAME = "PVCAM Peripheral Controller"

    def __init__(self, name: str = DEFAULT_NAME, *, pvc_module: Any = None,
                 camera_class: Any = None, camera: Any = None):
        super().__init__(name)
        self.pvc_module = pvc_module
        self.camera_class = camera_class
        self.camera = camera
        self._sdk_initialised = False
        self._opened = False

    def _initialise(self, force: bool = False) -> bool:
        if self.pvc_module is None:
            from pyvcam import pvc
            self.pvc_module = pvc
        if not self._sdk_initialised:
            self.pvc_module.init_pvcam()
            self._sdk_initialised = True
        if self.camera is None:
            if self.camera_class is None:
                from pyvcam.camera import Camera
                self.camera_class = Camera
            self.camera = next(self.camera_class.detect_camera(), None)
        if self.camera is None:
            raise RuntimeError("No PVCAM camera found")
        self.camera.open()
        self._opened = True
        return True

    def _check_is_alive(self) -> bool:
        if not self._opened or self.camera is None:
            return False
        # speed_table_index is backed by a PVCAM parameter read, unlike object existence.
        self.camera.speed_table_index
        return True

    def _stop(self) -> None:
        return

    def _shutdown(self, force: bool = False) -> None:
        camera, self.camera = self.camera, None
        try:
            if camera is not None:
                camera.close()
        finally:
            self._opened = False
            if self._sdk_initialised:
                self._sdk_initialised = False
                self.pvc_module.uninit_pvcam()
