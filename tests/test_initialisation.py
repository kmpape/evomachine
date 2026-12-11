"""Recovery scenarios without connecting to microscope hardware."""
from dataclasses import asdict
from threading import Event
from types import SimpleNamespace

import pytest
import numpy as np

from evomachine.bindings.binding_types import BindingType
from evomachine.bindings.mmc.peripheralcontroller import MMCPeripheralController
from evomachine.bindings.pvcam.peripheralcontroller import PVCAMPeripheralController
from evomachine.gui.facade import AutomatonGuiFacade
from evomachine.gui.protocol import GuiCommandType, GuiRequest
from evomachine.initialisation import initialise_devices, lifecycle_devices
from evomachine.peripherals.camera import CameraConfig, CameraFactory, ImageConfigType
from evomachine.peripherals.peripheralcontrollers import PeripheralController


class Controller(PeripheralController):
    def __init__(self, name="Test Controller", responding=True):
        super().__init__(name)
        self.responding = responding
        self.attempts = 0
        self.cleanup_fails = False

    def _initialise(self, force=False):
        self.attempts += 1
        return True

    def _check_is_alive(self):
        return self.responding

    def _stop(self):
        return

    def _shutdown(self, force=False):
        if self.cleanup_fails:
            raise RuntimeError("device unplugged during cleanup")


class Device:
    def __init__(self, name, controller):
        self.name = name
        self.peripheral_ctrl = controller
        self._is_initialised = False
        self.attempts = 0
        self.fail = False

    def initialise(self, force=False):
        self.attempts += 1
        if self.fail:
            raise RuntimeError("device setup failed")
        self._is_initialised = True

    def is_initialised(self):
        return self._is_initialised

    def is_alive(self):
        return self.peripheral_ctrl.is_alive()

    def finalise(self):
        self._is_initialised = False


class Graph:
    def __init__(self, devices):
        self.devices = devices
        self.acq_mngr = SimpleNamespace(camera=devices[0], led_manager=None,
                                       filter_wheel=None, dmd=None)
        self.focus_nav = SimpleNamespace(stage=devices[1], autofocus=None, software_focus=None)

    def _iter_peripherals(self):
        return self.devices

    def initialise_devices(self, cancelled=lambda: False, progress=lambda *_: None):
        return initialise_devices(self.devices, cancelled, progress)

    def devices_is_initialised(self):
        return all(device.is_initialised() for device in self.devices)

    def strategy_has_started(self):
        return False

    strategy_has_stopped = stopped = has_shutdown = strategy_has_started


def attempt(facade):
    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES))
    assert response.ok, response.error
    assert facade.gui_operations.wait_for_completion("initialisation", 3)
    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISATION_STATUS))
    assert response.ok, response.error
    assert response.payload["operation"]["state"] == "completed", response.payload
    return response.payload


def test_failed_health_check_clears_initialisation_and_retry_recovers():
    controller = Controller(responding=False)
    with pytest.raises(RuntimeError, match="not alive"):
        controller.initialise()
    assert not controller.is_initialised()
    assert controller.last_error
    controller.responding = True
    controller.reinitialise()
    assert controller.is_initialised() and controller.is_alive()
    assert controller.last_error is None


def test_reinitialise_attempts_connection_after_cleanup_error():
    controller = Controller()
    controller.cleanup_fails = True
    controller.reinitialise()
    assert controller.is_initialised()
    assert "unplugged" in controller.cleanup_error


def test_partial_initialisation_preserves_independent_device_and_recovers():
    bad, good = Controller("Camera Controller", False), Controller("Stage Controller")
    camera, stage = Device("Camera", bad), Device("Stage", good)
    facade = AutomatonGuiFacade(Graph([camera, stage]))
    result = attempt(facade)
    assert result["initialisation_message"] == "Initialization incomplete"
    assert result["device_readiness"]["stage"]
    assert not result["device_readiness"]["camera"]
    assert camera.attempts == 0 and stage.attempts == 1
    assert {row["name"]: row["state"] for row in result["initialisation_results"]} == {
        "Camera Controller": "failed", "Stage Controller": "ready",
        "Camera": "blocked", "Stage": "ready"}
    bad.responding = True
    result = attempt(facade)
    assert result["devices_initialised"]
    assert bad.attempts == 2 and good.attempts == 1
    assert camera.attempts == 1 and stage.attempts == 1


def test_stale_initialised_controller_reconnect_invalidates_dependents():
    first, second = Controller("First"), Controller("Second")
    camera, stage = Device("Camera", first), Device("Stage", second)
    facade = AutomatonGuiFacade(Graph([camera, stage]))
    attempt(facade)
    # Simulate a disconnected initialized controller whose replacement will respond.
    original = first._check_is_alive
    first._check_is_alive = lambda: False
    original_initialise = first._initialise

    def reconnect(force=False):
        first._check_is_alive = original
        return original_initialise(force)

    first._initialise = reconnect
    attempt(facade)
    assert camera.attempts == 2
    assert stage.attempts == 1


def test_failed_device_retries_without_reopening_healthy_controller():
    controller = Controller()
    controller.initialise()
    device = Device("Camera", controller)
    device.fail = True
    assert initialise_devices([device])[0].state == "failed"
    device.fail = False
    assert initialise_devices([device])[0].state == "ready"
    assert controller.attempts == 1


def test_led_sources_are_independent_and_shared_devices_deduplicated():
    bad, good = Controller("Bad", False), Controller("Good")
    good.initialise()
    first, second = Device("Bad LED", bad), Device("Good LED", good)
    manager = SimpleNamespace(led_sources=[first, second])
    assert lifecycle_devices([manager, second]) == [first, second]
    assert [asdict(item)["state"] for item in initialise_devices([manager, second])] == ["blocked", "ready"]
    assert second.attempts == 1


def test_initialisation_rpc_stays_responsive_and_blocks_conflicting_commands():
    entered, release = Event(), Event()
    first, second = Controller("First"), Controller("Second")
    original = first._initialise

    def slow_initialise(force=False):
        entered.set()
        assert release.wait(3)
        return original(force)

    first._initialise = slow_initialise
    facade = AutomatonGuiFacade(Graph([Device("Camera", first), Device("Stage", second)]))
    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES))
    assert response.ok and entered.wait(1)
    try:
        assert facade.handle(GuiRequest(command=GuiCommandType.PING)).ok
        assert facade.handle(GuiRequest(command=GuiCommandType.INITIALISATION_STATUS)).ok
        assert not facade.handle(GuiRequest(command=GuiCommandType.CAMERA_SET_EXPOSURE,
                                           payload={"exposure": 20})).ok
        assert not facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES)).ok
    finally:
        release.set()
        assert facade.gui_operations.wait_for_completion("initialisation", 3)


def test_mmc_controller_recreates_connections_and_camera_reapplies_settings():
    class Core:
        def __init__(self, **kwargs):
            self.exposure = None
            self.closed = False

        def get_version_info(self):
            if self.closed:
                raise ConnectionError("closed")
            return "test"

        def set_exposure(self, value):
            self.exposure = value

        def close(self):
            self.closed = True

    def no_studio(**kwargs):
        raise ConnectionError("Studio unavailable")

    controller = MMCPeripheralController(core_factory=Core, studio_factory=no_studio)
    controller.initialise()
    camera = CameraFactory.create(CameraConfig(binding=BindingType.MMC,
                                image=ImageConfigType(pxl_horiz=4, pxl_vert=4, pxl_dtype=np.dtype("uint16")), default_exposure_time=42),
                                peripheral_controllers=controller)
    camera.initialise()
    first_core = controller.core
    assert first_core.exposure == 42
    controller.reinitialise()
    camera.invalidate()
    camera.initialise()
    assert first_core.closed
    assert camera.core is controller.core and camera.core is not first_core
    assert camera.core.exposure == 42
    assert controller.warning.startswith("Studio unavailable")
    camera.finalise()
    assert not controller.core.closed
    controller.shutdown()
    assert controller.core is None


def test_pvcam_cleanup_after_failed_discovery_and_retry():
    class SDK:
        opens = closes = 0
        def init_pvcam(self):
            self.opens += 1
        def uninit_pvcam(self):
            self.closes += 1

    class Camera:
        available = False
        speed_table_index = 0
        @classmethod
        def detect_camera(cls):
            return iter([cls()] if cls.available else [])
        def open(self):
            pass
        def close(self):
            pass

    sdk = SDK()
    controller = PVCAMPeripheralController(pvc_module=sdk, camera_class=Camera)
    with pytest.raises(RuntimeError, match="No PVCAM camera"):
        controller.initialise()
    Camera.available = True
    controller.reinitialise()
    assert sdk.opens == 2 and sdk.closes == 1
    assert controller.is_alive()
    controller.shutdown()
    controller.shutdown()
    assert sdk.closes == 2


def test_shared_controller_timeout_logs_changes_and_recovery_once(caplog, monkeypatch):
    import logging
    controller = Controller("Other device")
    logger = logging.getLogger("evomachine.peripherals.peripheralcontrollers")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    failure = ["No response on /dev/ttyOther within 1 second"]

    def check():
        if failure[0] is not None:
            raise TimeoutError(failure[0])
        return True

    monkeypatch.setattr(controller, "_check_is_alive", check)
    with caplog.at_level(logging.INFO, logger=logger.name):
        for _ in range(3):
            assert controller.is_alive() is False
        first = controller.last_error
        failure[0] = "No response to a different command"
        assert controller.is_alive() is False
        assert controller.last_error != first
        failure[0] = None
        assert controller.is_alive() is True
        assert controller.is_alive() is True
        assert controller.last_error is None
        assert not controller.is_initialised()
        failure[0] = "No response on /dev/ttyOther within 1 second"
        assert controller.is_alive() is False
    records = [record for record in caplog.records if record.name == logger.name]
    assert sum(record.levelno == logging.WARNING for record in records) == 3
    assert sum("responding again" in record.getMessage() for record in records) == 1
    assert all(record.exc_info is None for record in records)


def test_shared_unexpected_health_exception_preserves_traceback(caplog, monkeypatch):
    import logging
    controller = Controller("Other device")
    logger = logging.getLogger("evomachine.peripherals.peripheralcontrollers")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)

    def invalid_reply():
        raise ValueError("malformed device response")

    monkeypatch.setattr(controller, "_check_is_alive", invalid_reply)
    with caplog.at_level(logging.ERROR, logger=logger.name), pytest.raises(ValueError):
        controller.is_alive()
    assert controller.last_error == "ValueError: malformed device response"
    assert any(record.exc_info and record.exc_info[0] is ValueError for record in caplog.records)


def test_timeout_at_startup_keeps_independent_devices_ready_and_polling_quiet(caplog, monkeypatch):
    import logging
    controller, independent = Controller("Tiger"), Controller("Independent")
    camera, stage = Device("Camera", independent), Device("Stage", controller)
    responding = [False]

    def check():
        if not responding[0]:
            raise TimeoutError("No ASI response on /dev/ttyUSB0 within 1 seconds (command='/')")
        return True

    monkeypatch.setattr(controller, "_check_is_alive", check)
    facade = AutomatonGuiFacade(Graph([camera, stage]))
    monkeypatch.setattr(facade, "gui_camera_status_payload", lambda: {})
    monkeypatch.setattr(facade, "gui_stage_coordinates_payload", lambda **kwargs: {})
    names = ["evomachine.peripherals.peripheralcontrollers", "evomachine.gui.facade",
             "evomachine.gui.operations", "evomachine.initialisation"]
    for name in names:
        monkeypatch.setattr(logging.getLogger(name), "handlers", [caplog.handler])
        monkeypatch.setattr(logging.getLogger(name), "propagate", False)
    with caplog.at_level(logging.INFO):
        result = attempt(facade)
        assert result["initialisation_message"] == "Initialization incomplete"
        assert camera.is_initialised() and not stage.is_initialised()
        assert stage.attempts == 0
        tiger = next(entry for entry in result["controllers"] if entry["name"] == "Tiger")
        assert not tiger["connected"] and "TimeoutError:" in tiger["error"]
        assert "/dev/ttyUSB0" in tiger["error"]
        warnings_before = len([record for record in caplog.records if record.levelno >= logging.WARNING])
        for _ in range(3):
            status = facade.handle(GuiRequest(command=GuiCommandType.PING))
            assert status.ok
            entry = next(row for row in status.payload["controllers"] if row["name"] == "Tiger")
            assert entry["error"] == tiger["error"] and not entry["connected"]
        assert len([record for record in caplog.records if record.levelno >= logging.WARNING]) == warnings_before
        assert not any(record.exc_info for record in caplog.records)
        responding[0] = True
        status = facade.handle(GuiRequest(command=GuiCommandType.PING))
        assert status.ok
        assert not controller.is_initialised() and not stage.is_initialised()
        recovered = next(row for row in status.payload["controllers"] if row["name"] == "Tiger")
        assert recovered["is_alive"] and recovered["error"] is None
        assert attempt(facade)["devices_initialised"]
    assert stage.attempts == 1 and camera.attempts == 1
