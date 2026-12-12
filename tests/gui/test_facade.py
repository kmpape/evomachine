from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from evomachine.bindings.binding_types import BindingType
from evomachine.bindings.virtual.peripheralcontroller import VirtualPeripheralController
from evomachine.bindings.software_focus.software_focus_algorithms import (
    create_focus_scorer,
)
from evomachine.coordinates import Coordinate, CoordinateBounds
from evomachine.filemanager import FileManager, FileNameConfig, FileNameField
from evomachine.frame import Frame
from evomachine.image_processing_config import ImageProcessorConfigFactory
from evomachine.peripherals.camera import CameraConfig, CameraFactory, ImageConfigType, ObjectiveConfigType
from evomachine.types import (
    AutoFocusStatusType,
    FilterWheelType,
    FocusScoringType,
    FocusSelectionType,
    FocusCurveType,
    FocusStatusType,
    FovDirectionType,
    LEDType,
)
from evomachine.peripherals.autofocus import AutofocusCalibrationResult
from evomachine.gui.facade import AutomatonGuiFacade
from evomachine.config import get_logger, gui_log_handler
from evomachine.gui.image_payloads import IMAGE_TRANSPORT_DIR_ENV, IMAGE_TRANSPORT_RAW, array_from_preview_payload
from evomachine.gui.protocol import GuiCommandType, GuiRequest
from evomachine.gui.request_map import gui_z_coordinates_from_payload
from evomachine.softwarefocus import (
    BandpassFFTScoringConfig,
    MaximumFocusSelectionConfig,
    SoftwareFocusConfigFactory,
)


@dataclass
class FakeLedState:
    led_type: LEDType
    brightness: float = 0.0
    is_on: bool = False
    stop_time: float | None = None


class FakePeripheralController:
    def __init__(self, name="Fake Controller", initialised=True, alive=True):
        self.name = name
        self.initialised = initialised
        self.alive = alive
        self.initialise_count = 0
        self.shutdown_count = 0

    def initialise(self, force=False):
        self.initialise_count += 1
        self.initialised = True
        self.alive = True

    def reinitialise(self, force=False):
        self.shutdown()
        self.initialise()

    def shutdown(self):
        self.shutdown_count += 1
        self.initialised = False
        self.alive = False

    def is_initialised(self):
        return self.initialised

    def is_alive(self):
        return self.alive


class FakeStage:
    def __init__(self):
        self.coordinate = Coordinate(1, 2, 3)
        self.stop_count = 0
        self.bounds = CoordinateBounds(
            low=Coordinate(-10, -20, -30),
            high=Coordinate(10, 20, 30),
        )

    def is_initialised(self):
        return True

    def is_alive(self):
        return True

    def get_fov_id(self):
        return 0

    def get_fov_step_size(self):
        return 100.0

    def get_coordinates(self, query_hardware=True):
        return self.coordinate.copy()

    def get_coordinate_bounds(self):
        return self.bounds.copy()

    def move(self, target, block=True):
        if isinstance(target, tuple):
            direction, multiplier = target
            step = self.get_fov_step_size() * float(multiplier)
            deltas = {
                FovDirectionType.UP: (0.0, -step),
                FovDirectionType.DOWN: (0.0, step),
                FovDirectionType.LEFT: (-step, 0.0),
                FovDirectionType.RIGHT: (step, 0.0),
            }
            dx, dy = deltas[direction]
            self.coordinate = Coordinate(self.coordinate.x + dx, self.coordinate.y + dy, self.coordinate.z)
            return
        self.coordinate = self.coordinate.merge(target)

    def stop(self):
        self.stop_count += 1

    def zero_coordinates(self):
        self.coordinate = Coordinate(0, 0, 0)

class FakeLedManager:
    def __init__(self):
        self.states = {LEDType.LED_450_NM: FakeLedState(LEDType.LED_450_NM)}
        self.disable_all_count = 0

    def get_available_leds(self):
        return list(self.states)

    def set_led(self, led_type, brightness=100.0, duration=None):
        self.states[led_type] = FakeLedState(led_type=led_type, brightness=brightness, is_on=brightness > 0, stop_time=duration)

    def disable_led(self, led_type=None):
        if led_type is None:
            self.disable_all_count += 1
            for led in list(self.states):
                self.states[led] = FakeLedState(led)
            return
        self.states[led_type] = FakeLedState(led_type)

    def get_led_state(self, led_type):
        return self.states[led_type]


class FakeCamera:
    def __init__(self):
        self.name = "Fake Camera"
        self.image = SimpleNamespace(shape=(48, 64), pxl_dtype="uint16")
        self.config = CameraConfig(
            binding=BindingType.VIRTUAL,
            image=ImageConfigType(pxl_horiz=64, pxl_vert=48, pxl_dtype=np.dtype("uint16")),
            objective_config=ObjectiveConfigType(na=0.95, mag=40),
        )
        self.default_exposure_time = 200
        self.readout_mode = None
        self.exposure = 200
        self.stop_count = 0

    def is_initialised(self):
        return True

    def is_alive(self):
        return True

    def get_exposure(self):
        return self.exposure

    def fov_size(self):
        return 7.8

    def set_exposure(self, exposure_time):
        self.exposure = exposure_time

    def stop(self):
        self.stop_count += 1


class FakeDmd:
    def __init__(self):
        self.name = "Fake DMD"
        self.width_height_DMD = (20, 10)
        self.width_height_CAM = (30, 30)
        self.calls = []
        self.full_display = False
        self.calibrated = False
        self.calibration_filename = Path("loaded_calibration.pkl")
        self._calib_data = SimpleNamespace(
            dmd_points=[(1, 2), (3, 4)],
            cam_points=[(5, 6), (7, 8)],
            path=self.calibration_filename,
        )
        self.image = None
        self.pattern_warps = []
        self.loaded_image_info = None
        self.synchronise_display_state_count = 0

    def is_initialised(self):
        return True

    def is_alive(self):
        return True

    def is_full_display(self):
        return self.full_display

    def is_calibrated(self):
        return self.calibrated

    def synchronise_display_state(self):
        self.synchronise_display_state_count += 1

    def get_calibration_filename(self):
        return self.calibration_filename

    def calibrate_from_path(self, path):
        self.calibrated = True
        self.calibration_filename = path

    def get_zero_array(self):
        return np.zeros(self.width_height_DMD, dtype=np.uint8)

    def get_one_array(self):
        return np.ones(self.width_height_DMD, dtype=np.uint8) * 255

    def get_checkerboard(self):
        image = self.get_zero_array()
        image[::2, ::2] = 255
        image[1::2, 1::2] = 255
        return image

    def get_calibration_image(self):
        image = self.get_zero_array()
        image[:, image.shape[1] // 2] = 255
        image[image.shape[0] // 2, :] = 255
        return image

    def get_pattern(self, pattern, config=None, warp=True):
        self.pattern_warps.append(warp)
        if pattern in {"empty", "clear"}:
            return self.get_zero_array()
        if pattern == "full":
            return self.get_one_array()
        if pattern == "checkerboard":
            return self.get_checkerboard()
        image = self.get_zero_array()
        image[image.shape[0] // 2, image.shape[1] // 2] = 255
        return image

    def display_image(self, image, _is_full_display=False):
        self.calls.append("display_image")
        self.image = image
        self.full_display = _is_full_display

    def load_image(self, filename, display_image=True):
        self.calls.append(("load_image", filename, display_image))
        self.image = self.get_checkerboard()
        self.loaded_image_info = SimpleNamespace(
            filename=Path(filename),
            source_shape=self.width_height_CAM,
            coordinate_space="camera",
        )
        return self.image

    def get_loaded_image_info(self):
        return self.loaded_image_info

    def display_loaded_image(self):
        if self.loaded_image_info is None:
            raise RuntimeError("No image loaded.")
        self.calls.append("display_loaded_image")


class FakeFilterWheel:
    def __init__(self):
        self.name = "Fake Filter Wheel"
        self.current_filter = FilterWheelType.NO_FILTER
        self.available_filters = [
            FilterWheelType.FILTER_465nm,
            FilterWheelType.FILTER_527nm,
            FilterWheelType.NO_FILTER,
            FilterWheelType.BLOCKING,
        ]
        self.calls = []

    def is_initialised(self):
        return True

    def is_alive(self):
        return True

    def get_filter_wheel(self):
        return self.current_filter

    def get_available_filters(self):
        return list(self.available_filters)

    def set_filter_wheel(self, filter_type):
        self.calls.append(filter_type)
        self.current_filter = filter_type


class FakeAutofocus:
    def __init__(self):
        self.name = "Fake Autofocus"
        self.status = AutoFocusStatusType.IDLE
        self.locked = False
        self.calls = []
        self.last_calibration_result = None
        self.live_error = 25.0
        self.calibration_prepared = False
        self.calibration_cancelled_marked = False

    def is_initialised(self):
        self.last_calibration_result = AutofocusCalibrationResult(
            success=True,
            measurements={"snr": 10.0, "error": 200.0},
        )
        return self.last_calibration_result

    def is_alive(self):
        return True

    def get_status(self):
        return self.status

    def is_locked(self):
        return self.locked

    def get_error(self):
        return self.live_error

    def apply_config(self, config=None):
        self.calls.append(("apply_config", config))
        return True

    def configure(self, config=None):
        return self.apply_config(config=config)

    def run_calibration(
            self,
            config=None,
            lock_after_calibration=False,
            stop_event=None,
            progress_callback=None,
    ):
        if progress_callback is not None:
            progress_callback(0.5, "calibrating")
        self.calls.append(("run_calibration", config, lock_after_calibration))
        self.status = AutoFocusStatusType.READY
        self.last_calibration_result = AutofocusCalibrationResult(
            success=True,
            measurements={"snr": 10.0, "error": 200.0},
        )
        if lock_after_calibration:
            self.lock()
        return self.last_calibration_result

    def prepare_calibration(self):
        self.calibration_prepared = True
        self.last_calibration_result = None

    def mark_calibration_cancelled(self):
        self.calibration_cancelled_marked = True
        self.last_calibration_result = AutofocusCalibrationResult(
            success=False,
            failure_reason="Calibration cancelled.",
            cancelled=True,
        )

    def initialise_autofocus(self, config=None, lock_after_initialise=False):
        return self.run_calibration(config=config, lock_after_calibration=lock_after_initialise)

    def lock(self):
        self.calls.append("lock")
        self.locked = True
        self.status = AutoFocusStatusType.IN_FOCUS

    def unlock(self):
        self.calls.append("unlock")
        self.locked = False
        self.status = AutoFocusStatusType.READY

    def reset_offset(self):
        self.calls.append("reset_offset")
        self.live_error = 0.0
        return ":A"

    def disable(self):
        self.calls.append("disable")
        self.locked = False
        self.status = AutoFocusStatusType.IDLE


class FakeSoftwareFocus:
    def __init__(self):
        config = SoftwareFocusConfigFactory.default_config()
        self.default_config = replace(
            config,
            selection=(
                FocusSelectionType.MAXIMUM,
                MaximumFocusSelectionConfig(rel_range=15, step_size=5),
            ),
        )
        self.calls = []
        self.last_result = None

    @property
    def config(self):
        """Return the active fake configuration."""
        return self.default_config

    def update_config(self, config, fov_id=None):
        self.calls.append(("update_config", fov_id, config))
        if fov_id is None:
            self.default_config = config

    def run(self, fov_id=None, stop_event=None, apply=True):
        """Record one fake focus run and return a representative result."""
        del stop_event, apply
        self.calls.append(("run", fov_id))
        result = SimpleNamespace(
            focus_status=FocusStatusType.IN_FOCUS,
            curve_status=FocusCurveType.HAS_GLOBAL_MAXIMUM,
            best_coordinate=Coordinate(1, 2, 4),
            previous_coordinate=Coordinate(1, 2, 3),
            scans=(SimpleNamespace(
                z_coordinates=np.asarray([-5, 0, 5]),
                focus_scores=np.asarray([1.0, 3.0, 1.0]), selected_z=0.0,
                display_stack=np.zeros((3, 4, 5), dtype=np.uint16),
            ),),
        )
        self.last_result = result
        return result


class FakeAcquisitionManager:
    def __init__(self, led_manager, camera, filter_wheel, dmd, file_manager=None):
        self.led_manager = led_manager
        self.camera = camera
        self.filter_wheel = filter_wheel
        self.dmd = dmd
        self.file_manager = file_manager
        self.calls = []

    def take_frame(self, frame_metadata, settings=None):
        self.calls.append((frame_metadata, settings))
        image = np.arange(12, dtype=np.uint16).reshape(3, 4)
        saved_paths = [Path("frame_0.tiff")] if getattr(settings, "save", False) else [None]
        return Frame(frame_metadata=[frame_metadata], array=np.stack([image]), saved_paths=saved_paths)

    def take_z_stack(self, frame_metadata, z_coordinates, settings=None, stop_event=None):
        del stop_event
        self.calls.append((frame_metadata, z_coordinates, settings))
        images = [
            np.full((3, 4), index, dtype=np.uint16)
            for index, _coordinate in enumerate(z_coordinates)
        ]
        saved_paths = [
            Path(f"z_stack_{index}.tiff") if getattr(settings, "save", False) else None
            for index, _coordinate in enumerate(z_coordinates)
        ]
        return Frame(
            frame_metadata=[frame_metadata for _coordinate in z_coordinates],
            array=np.stack(images),
            saved_paths=saved_paths,
        )


class FakeAutomaton:
    def __init__(
            self,
            with_stage: bool = True,
            with_led_manager: bool = True,
            with_camera: bool = True,
            with_filter_wheel: bool = True,
            with_dmd: bool = True,
            with_autofocus: bool = True,
            with_software_focus: bool = True,
            devices_initialised: bool = True,
            file_manager=None,
    ):
        stage = FakeStage()
        led_manager = FakeLedManager()
        camera = FakeCamera()
        filter_wheel = FakeFilterWheel()
        dmd = FakeDmd()
        autofocus = FakeAutofocus()
        software_focus = FakeSoftwareFocus()
        shared_controller = FakePeripheralController("Shared Controller")
        dmd_controller = FakePeripheralController("DMD Controller")
        for device in (stage, led_manager, camera, filter_wheel, autofocus):
            device.peripheral_ctrl = shared_controller
        dmd.peripheral_ctrl = dmd_controller
        acq_mngr_attrs = {}
        if with_led_manager:
            acq_mngr_attrs["led_manager"] = led_manager
        if with_camera:
            acq_mngr_attrs["camera"] = camera
        if with_filter_wheel:
            acq_mngr_attrs["filter_wheel"] = filter_wheel
        if with_dmd:
            acq_mngr_attrs["dmd"] = dmd
        focus_nav_attrs = {}
        if with_stage:
            focus_nav_attrs["stage"] = stage
        if with_autofocus:
            focus_nav_attrs["autofocus"] = autofocus
        if with_software_focus:
            focus_nav_attrs["software_focus"] = software_focus
        self.focus_nav = SimpleNamespace(**focus_nav_attrs)
        self.acq_mngr = FakeAcquisitionManager(
            led_manager=acq_mngr_attrs.get("led_manager"),
            camera=acq_mngr_attrs.get("camera"),
            filter_wheel=acq_mngr_attrs.get("filter_wheel"),
            dmd=acq_mngr_attrs.get("dmd"),
            file_manager=file_manager,
        )
        software_focus.acquisition_manager = self.acq_mngr
        for name in ("led_manager", "camera", "filter_wheel", "dmd"):
            if name not in acq_mngr_attrs:
                delattr(self.acq_mngr, name)
        self.shutdown_count = 0
        self.devices_initialised = devices_initialised
        self.dmd_calibration_calls = []
        self.proj_mngr = SimpleNamespace(stop_requested=None)
        self._cfg = ImageProcessorConfigFactory.default_config(channels=[LEDType.LED_450_NM], channels_seg=[LEDType.LED_450_NM])
        self._strategy = None
        self._strategy_is_initialised = False
        self._fov_list_is_initialised = False
        self._fovs = {}
        self.next_commands = []
        self.last_commands = []
        self.strategy_started = False
        self.strategy_stopped = False
        self.automaton_stopped = False
        self.initialise_focus_config = None
        self.initialise_fov_configs = None

    def strategy_has_started(self):
        return self.strategy_started

    def strategy_has_stopped(self):
        return self.strategy_stopped

    def has_shutdown(self):
        return self.shutdown_count > 0

    def shutdown(self):
        self.shutdown_count += 1

    def stop(self):
        self.automaton_stopped = True

    def stopped(self):
        return self.automaton_stopped

    def initialise_devices(self):
        self.devices_initialised = True
        return None

    def initialise(
            self, fovs, cropping_boxes=None, use_autofocus=False,
            focus_config=None, fov_configs=None,
    ):
        self.initialise_devices()
        self._fovs = {fov_id: coordinate.copy() for fov_id, coordinate in fovs.items()}
        self.initialise_focus_config = focus_config
        self.initialise_fov_configs = fov_configs
        self._fov_list_is_initialised = True
        if self._strategy is not None:
            self._strategy_is_initialised = True

    def devices_is_initialised(self):
        return self.devices_initialised

    def set_strategy(self, strategy):
        self._strategy = strategy
        self._strategy_is_initialised = self._fov_list_is_initialised
        self.next_commands = []
        self.last_commands = []

    def start_strategy(self):
        if self._strategy is None:
            raise RuntimeError("Automaton.start_strategy: strategy is required.")
        if not self._strategy_is_initialised:
            raise RuntimeError("Automaton.start_strategy: strategy is not initialised.")
        self.strategy_started = True
        self.strategy_stopped = False

    def stop_strategy(self):
        self.strategy_stopped = True

    def dmd_calibrate(self, cfg, filename=None, progress_callback=None):
        if progress_callback is not None:
            progress_callback(1.0, "calibrated")
        self.dmd_calibration_calls.append((cfg, filename))
        self.acq_mngr.dmd.calibrated = True


def wait_for_operation(
    facade: AutomatonGuiFacade,
    kind: str,
    timeout: float = 1.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = facade.gui_operations.status(kind)
        if status is not None and status["state"] != "running":
            return status
        time.sleep(0.001)
    raise AssertionError(f"Operation {kind} did not finish within {timeout} seconds.")


def test_long_dmd_operation_can_be_polled_cancelled_and_followed_by_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_calibration(cfg, filename=None, progress_callback=None):
        started.set()
        if progress_callback is not None:
            progress_callback(0.5, "Scanning.")
        while not automaton.proj_mngr.stop_requested():
            time.sleep(0.001)

    automaton.dmd_calibrate = blocking_calibration

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_CALIBRATE))
    assert response.ok
    assert started.wait(timeout=1)

    status = facade.handle(GuiRequest(command=GuiCommandType.DMD_CALIBRATION_STATUS))
    assert status.ok
    assert status.payload["operation"]["state"] == "running"
    assert status.payload["operation"]["progress"] == 0.5
    assert facade.handle(GuiRequest(command=GuiCommandType.PING)).ok
    assert facade.handle(GuiRequest(command=GuiCommandType.DMD_STATUS)).ok
    assert not facade.handle(
        GuiRequest(command=GuiCommandType.AUTOFOCUS_INITIALISE)
    ).ok

    cancelled = facade.handle(GuiRequest(command=GuiCommandType.DMD_CANCEL_CALIBRATION))
    assert cancelled.ok
    assert wait_for_operation(facade, "dmd_calibration")["state"] == "cancelled"
    assert facade.handle(GuiRequest(command=GuiCommandType.DMD_STATUS)).ok


def test_facade_returns_incremental_structured_application_logs() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton())
    gui_log_handler.clear()
    cursor = gui_log_handler.latest_sequence
    get_logger("test.gui.forwarding").warning("forward this warning")

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.LOGS_RECENT,
            payload={"after_sequence": cursor},
        )
    )

    assert response.ok
    records = response.payload["logs"]["records"]
    assert len(records) == 1
    assert records[0]["level"] == "WARNING"
    assert records[0]["logger"] == "test.gui.forwarding"
    assert records[0]["message"] == "forward this warning"


def test_facade_logs_user_hardware_command_lifecycle() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton())
    gui_log_handler.clear()
    cursor = gui_log_handler.latest_sequence

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.STAGE_MOVE_RELATIVE,
            payload={"dx": 4, "dy": 5, "dz": 6, "block": False},
        )
    )
    logs = facade.handle(
        GuiRequest(
            command=GuiCommandType.LOGS_RECENT,
            payload={"after_sequence": cursor},
        )
    )

    assert response.ok
    messages = [record["message"] for record in logs.payload["logs"]["records"]]
    assert messages[0] == "GUI command started: stage.move_relative."
    assert messages[1].startswith("GUI command completed: stage.move_relative (")


def test_failed_background_operation_reports_error_and_releases_facade() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    def failing_calibration(*_args, **_kwargs):
        raise RuntimeError("DMD calibration failed")

    automaton.dmd_calibrate = failing_calibration

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_CALIBRATE))
    assert response.ok
    operation = wait_for_operation(facade, "dmd_calibration")
    assert operation["state"] == "failed"
    assert "DMD calibration failed" in operation["error"]
    assert facade.handle(GuiRequest(command=GuiCommandType.DMD_STATUS)).ok


def test_facade_handles_stage_and_led_requests() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton())

    response = facade.handle(GuiRequest(command=GuiCommandType.PING))
    assert response.ok
    assert response.payload["devices_initialised"] is True
    assert response.payload["controllers"][0]["name"] == "Shared Controller"

    response = facade.handle(
        GuiRequest(command=GuiCommandType.STAGE_MOVE_RELATIVE, payload={"dx": 4, "dy": 4, "dz": 4})
    )
    assert response.ok
    operation = wait_for_operation(facade, "stage_movement")
    assert operation["result"]["coordinate"] == {"x": 5, "y": 6, "z": 7, "channel_id": 0}

    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_MOVE_FOV, payload={"direction": "RIGHT"}))
    assert response.ok
    operation = wait_for_operation(facade, "stage_movement")
    assert operation["result"]["coordinate"] == {"x": -2.8, "y": 6.0, "z": 7, "channel_id": 0}
    assert operation["result"]["stage"]["fov_step_size"] == 100.0
    assert operation["result"]["stage"]["camera_fov_step_size"] == pytest.approx(7.8)

    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_MOVE_FOV, payload={"direction": "LEFT"}))
    assert response.ok
    operation = wait_for_operation(facade, "stage_movement")
    assert operation["result"]["coordinate"] == {"x": 5.0, "y": 6.0, "z": 7, "channel_id": 0}

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.STAGE_MOVE_ABSOLUTE,
            payload={"x": 10, "y": 20, "z": 30},
        )
    )
    assert response.ok
    operation = wait_for_operation(facade, "stage_movement")
    assert operation["result"]["coordinate"] == {"x": 10, "y": 20, "z": 30, "channel_id": 0}

    response = facade.handle(GuiRequest(command=GuiCommandType.LED_SET, payload={"led": "LED_450_NM", "brightness": 22}))
    assert response.ok
    assert response.payload["state"]["brightness"] == 22

    response = facade.handle(GuiRequest(command=GuiCommandType.CAMERA_SET_EXPOSURE, payload={"exposure": 150}))
    assert response.ok
    assert response.payload["camera"]["exposure"] == 150

    response = facade.handle(GuiRequest(command=GuiCommandType.FILTER_WHEEL_SET, payload={"filter_wheel": "FILTER_527nm"}))
    assert response.ok
    assert response.payload["filter_wheel"]["current_filter"]["name"] == "FILTER_527nm"


def test_facade_handles_image_transport_probe(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(IMAGE_TRANSPORT_DIR_ENV, str(tmp_path))
    facade = AutomatonGuiFacade(FakeAutomaton())

    response = facade.handle(GuiRequest(command=GuiCommandType.IMAGE_TRANSPORT_PROBE))

    assert response.ok
    probe = response.payload["image_transport_probe"]
    assert Path(probe["path"]).read_text(encoding="ascii") == probe["token"]


def test_facade_handles_dmd_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_STATUS))
    assert response.ok
    assert response.payload["dmd"]["name"] == "Fake DMD"
    assert response.payload["dmd"]["width_height"] == [20, 10]
    assert response.payload["dmd"]["camera_width_height"] == [30, 30]

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_DISPLAY_PATTERN, payload={"pattern": "checkerboard"}))
    assert response.ok
    assert automaton.acq_mngr.dmd.calls == ["display_image"]
    assert automaton.acq_mngr.dmd.pattern_warps == [True]
    assert response.payload["dmd"]["last_pattern"] == "checkerboard"
    assert response.payload["dmd"]["preview"]["shape"] == [10, 20]

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.DMD_LOAD_PATTERN,
            payload={"filename": "/tmp/custom.png"},
        )
    )
    assert response.ok
    assert automaton.acq_mngr.dmd.calls[-1] == (
        "load_image",
        "/tmp/custom.png",
        False,
    )
    assert response.payload["dmd"]["custom_pattern"] == {
        "filename": "/tmp/custom.png",
        "source_shape": [30, 30],
        "coordinate_space": "camera",
    }

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_DISPLAY_LOADED_PATTERN))
    assert response.ok
    assert automaton.acq_mngr.dmd.calls[-1] == "display_loaded_image"
    assert response.payload["dmd"]["last_pattern"] == "custom"

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.DMD_DISPLAY_PATTERN,
            payload={"pattern": "full", "warp": False},
        )
    )
    assert response.ok
    assert automaton.acq_mngr.dmd.pattern_warps[-1] is False
    assert response.payload["dmd"]["is_full_display"] is True
    assert response.payload["dmd"]["last_pattern"] == "full_dmd"

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_CALIBRATE))
    assert response.ok
    assert response.payload["operation"]["state"] == "running"
    assert wait_for_operation(facade, "dmd_calibration")["state"] == "completed"
    assert automaton.dmd_calibration_calls

    response = facade.handle(
        GuiRequest(command=GuiCommandType.DMD_LOAD_CALIBRATION, payload={"filename": "selected_calibration.pkl"})
    )
    assert response.ok
    assert automaton.acq_mngr.dmd.is_calibrated()
    assert response.payload["dmd"]["calibration_file"] == "selected_calibration.pkl"

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_CALIBRATION_POINTS))
    assert response.ok
    assert response.payload["dmd_calibration_points"]["dmd_shape"] == [20, 10]
    assert response.payload["dmd_calibration_points"]["cam_shape"] == [30, 30]
    assert response.payload["dmd_calibration_points"]["dmd_points"] == [
        {"row": 1, "col": 2},
        {"row": 3, "col": 4},
    ]
    assert response.payload["dmd_calibration_points"]["cam_points"] == [
        {"row": 5, "col": 6},
        {"row": 7, "col": 8},
    ]


def test_facade_handles_manual_acquisition_request() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_TAKE_FRAME,
            payload={"settings": {"normalise": True, "save": True}, "image_transport": IMAGE_TRANSPORT_RAW},
        )
    )

    assert response.ok
    assert response.payload["frame"]["kind"] == "frame"
    assert response.payload["frame"]["planes"] == 1
    assert response.payload["frame"]["image_shape"] == [3, 4]
    assert response.payload["frame"]["stack_shape"] == [1, 3, 4]
    assert response.payload["frame"]["dtype"] == "uint16"
    assert response.payload["frame"]["preview"]["shape"] == [3, 4]
    assert "stack_preview" not in response.payload["frame"]
    assert response.payload["frame"]["saved_paths"] == ["frame_0.tiff"]
    assert automaton.acq_mngr.calls[-1][1].normalise is True
    assert automaton.acq_mngr.calls[-1][1].save is True


def test_facade_handles_explicit_manual_acquisition_peripherals() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_TAKE_FRAME,
            payload={
                "use_current_main_controls": False,
                "leds": {"LED_450_NM": 33},
                "filter_wheel": "BLOCKING",
                "dmd_pattern": "checkerboard",
                "settings": {"illuminate_dmd": True},
                "image_transport": IMAGE_TRANSPORT_RAW,
            },
        )
    )

    assert response.ok
    metadata, settings = automaton.acq_mngr.calls[-1]
    assert metadata.leds == {LEDType.LED_450_NM: 33.0}
    assert metadata.filter_wheel is FilterWheelType.BLOCKING
    assert metadata.dmd_pattern is not None
    assert settings.illuminate_dmd is True


def test_facade_lists_and_loads_saved_acquisition_tiff(tmp_path) -> None:
    image = np.arange(20, dtype=np.uint16).reshape(4, 5)
    image_path = tmp_path / "saved_frame.tiff"
    tifffile.imwrite(image_path, image)
    file_manager = FileManager(FileNameConfig(directory=tmp_path))
    facade = AutomatonGuiFacade(FakeAutomaton(file_manager=file_manager))

    response = facade.handle(GuiRequest(command=GuiCommandType.ACQUISITION_LIST_FILES))

    assert response.ok
    assert response.payload["loading_directory"] == str(tmp_path)
    assert response.payload["acquisition_files"][0]["label"] == "saved_frame.tiff"
    assert response.payload["acquisition_files"][0]["path"] == str(image_path)

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_LOAD_FRAME,
            payload={"filename": str(image_path), "image_transport": IMAGE_TRANSPORT_RAW},
        )
    )

    assert response.ok
    payload = response.payload["frame"]
    assert payload["kind"] == "loaded_frame"
    assert payload["source"] == "file"
    assert payload["image_shape"] == [4, 5]
    assert np.array_equal(array_from_preview_payload(payload["preview"]), image)


def test_facade_selects_local_output_directory(tmp_path) -> None:
    initial = tmp_path / "initial"
    selected = tmp_path / "selected"
    selected.mkdir()
    file_manager = FileManager(FileNameConfig(directory=initial))
    facade = AutomatonGuiFacade(FakeAutomaton(file_manager=file_manager))

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_SET_DIRECTORY,
            payload={"directory": str(selected)},
        )
    )

    assert response.ok
    assert response.payload["acquisition_directory"] == str(selected)
    assert response.payload["filename_pattern"] == file_manager.config.filename_pattern
    assert file_manager.config.directory == selected


def test_facade_updates_and_validates_output_filename_pattern(tmp_path) -> None:
    """
    Check the GUI facade applies valid patterns and preserves invalid updates.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory used as the FileManager output folder.

    Returns
    -------
    None
    """
    file_manager = FileManager(FileNameConfig(directory=tmp_path))
    facade = AutomatonGuiFacade(FakeAutomaton(file_manager=file_manager))
    original_pattern = file_manager.config.filename_pattern

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN,
            payload={"filename_pattern": "{channel}_{frame_id:04d}"},
        )
    )

    assert response.ok
    assert response.payload["filename_pattern"] == "{channel}_{frame_id:04d}"
    assert response.payload["filename_pattern_fields"] == [field.value for field in FileNameField]
    assert file_manager.config.filename_pattern == "{channel}_{frame_id:04d}"

    file_manager.update_config(filename_pattern=original_pattern)
    invalid = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN,
            payload={"filename_pattern": "{experiment}"},
        )
    )

    assert not invalid.ok
    assert "unsupported fields" in invalid.error
    assert file_manager.config.filename_pattern == original_pattern


def test_facade_configures_virtual_image_folder_and_reports_skips(tmp_path) -> None:
    """
    Check the facade applies a virtual TIFF folder and reports incompatible matches.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory containing virtual source TIFFs.

    Returns
    -------
    None
    """
    tifffile.imwrite(tmp_path / "P0_1.tiff", np.ones((3200, 3200), dtype=np.uint16))
    tifffile.imwrite(tmp_path / "P0_2.tiff", np.ones((4, 5), dtype=np.uint16))
    camera = CameraFactory.create(
        config=CameraConfig(
            binding=BindingType.VIRTUAL,
            image=ImageConfigType(pxl_horiz=3200, pxl_vert=3200, pxl_dtype=np.dtype("uint16")),
        ),
        peripheral_controllers=VirtualPeripheralController(),
    )
    automaton = FakeAutomaton()
    automaton.acq_mngr.camera = camera
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(
        command=GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET,
        payload={
            "mode": "folder",
            "directory": str(tmp_path),
            "filename_glob": "P0_*.tiff",
        },
    ))

    assert response.ok
    source = response.payload["virtual_image_source"]
    assert source["mode"] == "folder"
    assert source["usable_count"] == 1
    assert source["skipped_count"] == 1
    assert source["next_filename"].endswith("P0_1.tiff")
    assert source["skipped_files"][0]["filename"].endswith("P0_2.tiff")


def test_facade_reports_virtual_source_support_and_rejects_hardware_updates() -> None:
    """
    Check status is non-failing while source mutations remain virtual-only.

    Returns
    -------
    None
    """
    facade = AutomatonGuiFacade(FakeAutomaton())

    status = facade.handle(GuiRequest(command=GuiCommandType.VIRTUAL_IMAGE_SOURCE_STATUS))
    update = facade.handle(GuiRequest(
        command=GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET,
        payload={"mode": "random", "directory": None, "filename_glob": "*.tiff"},
    ))

    assert status.ok
    assert status.payload["virtual_image_source"] == {"supported": False}
    assert not update.ok
    assert "only for a virtual camera" in update.error


def test_facade_rejects_virtual_source_updates_during_strategy() -> None:
    """
    Check virtual source changes are blocked while a strategy is active.

    Returns
    -------
    None
    """
    automaton = FakeAutomaton()
    automaton.strategy_started = True
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(
        command=GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET,
        payload={"mode": "random", "directory": None, "filename_glob": "*.tiff"},
    ))

    assert not response.ok
    assert "not allowed while a strategy is running" in response.error


def test_facade_browses_images_without_changing_output_directory(tmp_path) -> None:
    output = tmp_path / "output"
    loading = tmp_path / "loading"
    loading.mkdir()
    tifffile.imwrite(loading / "stack.tiff", np.zeros((2, 3), dtype=np.uint16))
    file_manager = FileManager(FileNameConfig(directory=output))
    facade = AutomatonGuiFacade(FakeAutomaton(file_manager=file_manager))

    response = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_LIST_FILES,
        payload={"directory": str(loading)},
    ))

    assert response.ok
    assert response.payload["loading_directory"] == str(loading)
    assert response.payload["acquisition_files"][0]["label"] == "stack.tiff"
    assert file_manager.config.directory == output


def test_facade_handles_z_stack_acquisition_request() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.ACQUISITION_TAKE_Z_STACK,
            payload={
                "start_z": -1,
                "end_z": 1,
                "step_z": 1,
                "settings": {"illuminate_dmd": False},
                "image_transport": IMAGE_TRANSPORT_RAW,
            },
        )
    )

    assert response.ok
    operation = wait_for_operation(facade, "z_stack_acquisition")
    frame_payload = operation["result"]["frame"]
    assert frame_payload["kind"] == "z_stack"
    assert frame_payload["planes"] == 3
    assert frame_payload["image_shape"] == [3, 4]
    assert frame_payload["stack_shape"] == [3, 3, 4]
    assert frame_payload["stack_preview"]["is_stack"] is True
    assert frame_payload["stack_preview"]["shape"] == [3, 3, 4]
    assert frame_payload["z_positions"] == [-1.0, 0.0, 1.0]
    _metadata, z_coordinates, settings = automaton.acq_mngr.calls[-1]
    assert [coordinate.z for coordinate in z_coordinates] == [2.0, 3.0, 4.0]
    assert settings.illuminate_dmd is False


def test_facade_handles_controller_status_request() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton())

    response = facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_STATUS))

    assert response.ok
    controllers = response.payload["controllers"]
    assert [controller["name"] for controller in controllers] == ["Shared Controller", "DMD Controller"]
    shared = controllers[0]
    assert shared["connected"] is True
    assert "Fake Camera" in shared["owners"]
    assert "Fake Filter Wheel" in shared["owners"]


def test_facade_isolates_failed_controller_health_check_and_remains_usable() -> None:
    automaton = FakeAutomaton()
    shared_controller = automaton.acq_mngr.camera.peripheral_ctrl

    def fail_health_check():
        raise TimeoutError("controller did not respond")

    shared_controller.is_alive = fail_health_check
    facade = AutomatonGuiFacade(automaton)

    status = facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_STATUS))
    following_request = facade.handle(GuiRequest(command=GuiCommandType.PING))

    assert status.ok
    assert status.payload["controllers"][0]["connected"] is False
    assert status.payload["controllers"][0]["error"] == "TimeoutError: controller did not respond"
    assert status.payload["controllers"][1]["connected"] is True
    assert following_request.ok


def test_facade_returns_stage_to_origin() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    automaton.focus_nav.stage.coordinate = Coordinate(4, 5, 6)

    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_RETURN_ORIGIN))

    assert response.ok
    operation = wait_for_operation(facade, "stage_movement")
    assert operation["result"]["coordinate"] == {"x": 0, "y": 0, "z": 0, "channel_id": 0}


def test_facade_zeroes_stage_without_moving_it() -> None:
    automaton = FakeAutomaton()
    stage = automaton.focus_nav.stage
    stage.move = lambda *args, **kwargs: pytest.fail("Zero must not move the stage")
    facade = AutomatonGuiFacade(automaton)
    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_ZERO_COORDINATES))
    assert response.ok, response.error
    assert response.payload["coordinate"] == {"x": 0, "y": 0, "z": 0, "channel_id": 0}
    automaton.strategy_started = True
    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_ZERO_COORDINATES))
    assert not response.ok


@pytest.mark.parametrize("kind", ["initialisation", "stage_movement"])
def test_cached_controller_status_tracks_failure_and_recovery_during_operations(monkeypatch, kind):
    from evomachine.gui.protocol import RESPONSIVE_READ_COMMANDS

    automaton = FakeAutomaton()
    controller = VirtualPeripheralController(name="Test controller")
    controller.initialise()
    automaton.acq_mngr.camera.peripheral_ctrl = controller
    facade = AutomatonGuiFacade(automaton)
    # Establish a healthy snapshot; subsequent cached reads must see newer state.
    facade.gui_controller_status_payload()
    cancel = threading.Event()
    facade.gui_operations.start(kind, lambda *_: cancel.wait(2))
    probes = []

    def failed_probe():
        probes.append(1)
        raise TimeoutError("Device stopped responding")

    try:
        monkeypatch.setattr(controller, "_check_is_alive", failed_probe)
        assert not controller.is_alive()
        assert GuiCommandType.CONTROLLER_CACHED_STATUS in RESPONSIVE_READ_COMMANDS
        for _ in range(2):
            response = facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_CACHED_STATUS))
            assert response.ok, response.error
            entry = next(item for item in response.payload["controllers"] if item["name"] == controller.name)
            assert not entry["connected"]
            assert entry["error"] == "TimeoutError: Device stopped responding"
        assert len(probes) == 1
        monkeypatch.setattr(controller, "_check_is_alive", lambda: True)
        assert controller.is_alive()
        response = facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_CACHED_STATUS))
        entry = next(item for item in response.payload["controllers"] if item["name"] == controller.name)
        assert entry["connected"]
        assert entry["error"] is None
        controller.shutdown()
        response = facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_CACHED_STATUS))
        entry = next(item for item in response.payload["controllers"] if item["name"] == controller.name)
        assert not entry["connected"] and not entry["is_initialised"]
    finally:
        cancel.set()
        facade.gui_operations.wait_for_completion(kind, timeout=2)


def test_facade_initialise_devices_initialises_controllers_first() -> None:
    automaton = FakeAutomaton(devices_initialised=False)
    shared_controller = automaton.acq_mngr.camera.peripheral_ctrl
    dmd_controller = automaton.acq_mngr.dmd.peripheral_ctrl
    shared_controller.initialised = False
    shared_controller.alive = False
    dmd_controller.initialised = False
    dmd_controller.alive = False
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES))
    assert facade.gui_operations.wait_for_completion("initialisation", timeout=5)
    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISATION_STATUS))

    assert response.ok
    assert automaton.devices_initialised is True
    assert shared_controller.initialise_count == 1
    assert dmd_controller.initialise_count == 1
    assert automaton.acq_mngr.dmd.synchronise_display_state_count == 1
    assert response.payload["coordinate"] == {"x": 1, "y": 2, "z": 3, "channel_id": 0}
    assert response.payload["camera"]["name"] == "Fake Camera"
    assert response.payload["leds"] == ["LED_450_NM"]
    assert response.payload["led_states"] == [{
        "led": "LED_450_NM",
        "brightness": 0.0,
        "is_on": False,
        "stop_time": None,
    }]
    assert response.payload["filter_wheel"]["current_filter"]["name"] == "NO_FILTER"
    assert response.payload["dmd"]["name"] == "Fake DMD"
    assert response.payload["autofocus"]["name"] == "Fake Autofocus"
    assert response.payload["software_focus"]["available"] is True
    assert [controller["connected"] for controller in response.payload["controllers"]] == [True, True]


def test_facade_initialise_devices_keeps_optional_status_failures_as_warnings(monkeypatch) -> None:
    automaton = FakeAutomaton(devices_initialised=False)
    facade = AutomatonGuiFacade(automaton)
    monkeypatch.setattr(
        facade,
        "gui_autofocus_status_payload",
        lambda: (_ for _ in ()).throw(RuntimeError("CRISP not ready")),
    )

    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES))
    assert facade.gui_operations.wait_for_completion("initialisation", timeout=5)
    response = facade.handle(GuiRequest(command=GuiCommandType.INITIALISATION_STATUS))

    assert response.ok
    assert automaton.devices_initialised is True
    assert response.payload["initialisation_warnings"] == [
        "autofocus: RuntimeError: CRISP not ready"
    ]


def test_facade_shutdown_closes_controllers_and_reports_status() -> None:
    automaton = FakeAutomaton()
    shared_controller = automaton.acq_mngr.camera.peripheral_ctrl
    dmd_controller = automaton.acq_mngr.dmd.peripheral_ctrl
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.SHUTDOWN))

    assert response.ok
    assert automaton.shutdown_count == 1
    assert shared_controller.shutdown_count == 1
    assert dmd_controller.shutdown_count == 1
    assert [controller["connected"] for controller in response.payload["controllers"]] == [False, False]


def test_facade_shutdown_attempts_remaining_controllers_after_failure(monkeypatch) -> None:
    automaton = FakeAutomaton()
    shared_controller = automaton.acq_mngr.camera.peripheral_ctrl
    dmd_controller = automaton.acq_mngr.dmd.peripheral_ctrl
    facade = AutomatonGuiFacade(automaton)

    def fail_shutdown():
        raise RuntimeError("DMD connection did not close")

    monkeypatch.setattr(dmd_controller, "shutdown", fail_shutdown)

    response = facade.handle(GuiRequest(command=GuiCommandType.SHUTDOWN))

    assert not response.ok
    assert "DMD connection did not close" in (response.error or "")
    assert shared_controller.shutdown_count == 1
    assert automaton.has_shutdown()


def test_facade_handles_filter_wheel_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.FILTER_WHEEL_STATUS))
    assert response.ok
    assert response.payload["filter_wheel"]["current_filter"]["name"] == "NO_FILTER"

    response = facade.handle(GuiRequest(command=GuiCommandType.FILTER_WHEEL_SET, payload={"filter_wheel": "BLOCKING"}))
    assert response.ok
    assert automaton.acq_mngr.filter_wheel.calls == [FilterWheelType.BLOCKING]
    assert response.payload["filter_wheel"]["current_filter"]["name"] == "BLOCKING"


def test_facade_handles_autofocus_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_STATUS))
    assert response.ok
    assert response.payload["autofocus"]["status"]["name"] == "IDLE"
    assert response.payload["autofocus"]["live_error"] == 25.0

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_CONFIGURE, payload={"config": {"preset": "oil"}}))
    assert response.ok
    assert automaton.focus_nav.autofocus.calls[0][0] == "apply_config"
    assert response.payload["autofocus"]["configured"] is True

    response = facade.handle(
        GuiRequest(command=GuiCommandType.AUTOFOCUS_INITIALISE, payload={"lock_after_initialise": True})
    )
    assert response.ok
    assert wait_for_operation(facade, "autofocus_calibration")["state"] == "completed"
    assert automaton.focus_nav.autofocus.calls[1][0] == "run_calibration"
    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_STATUS))
    assert response.payload["autofocus"]["calibration_result"]["measurements"] == {
        "snr": 10.0,
        "error": 200.0,
    }

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_LOCK))
    assert response.ok
    assert response.payload["autofocus"]["status"]["name"] == "IN_FOCUS"

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_UNLOCK))
    assert response.ok
    assert response.payload["autofocus"]["status"]["name"] == "READY"

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_RESET_OFFSET))
    assert response.ok
    assert response.payload["autofocus"]["offset_reset"] is True
    assert response.payload["autofocus"]["offset_reset_response"] == ":A"
    assert response.payload["autofocus"]["live_error"] == 0.0
    assert automaton.focus_nav.autofocus.calls[-1] == "reset_offset"

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_DISABLE))
    assert response.ok
    assert response.payload["autofocus"]["status"]["name"] == "IDLE"


def test_facade_autofocus_cancellation_is_recorded_as_cancelled() -> None:
    automaton = FakeAutomaton()
    autofocus = automaton.focus_nav.autofocus
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_calibration(
            config=None,
            lock_after_calibration=False,
            stop_event=None,
            progress_callback=None,
    ):
        started.set()
        if progress_callback is not None:
            progress_callback(0.45, "Running CRISP log calibration.")
        assert stop_event is not None
        assert stop_event.wait(1.0)
        result = AutofocusCalibrationResult(
            success=False,
            failure_reason="Calibration cancelled.",
            cancelled=True,
        )
        autofocus.last_calibration_result = result
        return result

    autofocus.run_calibration = blocking_calibration
    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_INITIALISE))
    assert response.ok
    assert started.wait(1.0)

    response = facade.handle(
        GuiRequest(command=GuiCommandType.AUTOFOCUS_CANCEL_CALIBRATION)
    )
    assert response.ok
    assert autofocus.calibration_cancelled_marked
    assert wait_for_operation(facade, "autofocus_calibration")["state"] == "cancelled"

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_STATUS))
    result = response.payload["autofocus"]["calibration_result"]
    assert result["success"] is False
    assert result["cancelled"] is True


def test_facade_handles_software_focus_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.SOFTWARE_FOCUS_STATUS))
    assert response.ok
    assert response.payload["software_focus"]["config"]["scoring_type"] == "STEEL"
    assert response.payload["software_focus"]["last_result"] is None

    response = facade.handle(GuiRequest(command=GuiCommandType.SOFTWARE_FOCUS_RUN))
    assert response.ok
    operation = wait_for_operation(facade, "software_focus")
    assert automaton.focus_nav.software_focus.calls == [("run", None)]
    result = operation["result"]["software_focus"]["last_result"]
    assert result["focus_status"]["name"] == "IN_FOCUS"
    assert result["best_coordinate"]["z"] == 4
    assert result["z_points"] == 3


def test_facade_configures_shared_software_focus_defaults() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(
        command=GuiCommandType.SOFTWARE_FOCUS_CONFIGURE,
        payload={
            "config": {
                "selection_type": "MAXIMUM",
                "selection_config": {"rel_range": 60, "step_size": 6},
                "scoring_type": "LAPLACIAN_VAR",
                "scoring_config": {},
            },
        },
    ))

    assert response.ok
    config = automaton.focus_nav.software_focus.default_config
    assert config.selection[1].rel_range == 60
    assert config.selection[1].step_size == 6
    assert config.scoring[0].name == "LAPLACIAN_VAR"


@pytest.mark.parametrize(
    "algorithm",
    ["LAPLACIAN_VAR", "SQUARED_GRAD_AVG", "STEEL", "BANDPASS_FFT"],
)
def test_gui_software_focus_algorithm_change_removes_incompatible_kwargs(algorithm) -> None:
    automaton = FakeAutomaton()
    if algorithm == "BANDPASS_FFT":
        automaton.focus_nav.software_focus.default_config = (
            replace(
                automaton.focus_nav.software_focus.default_config,
                scoring=(FocusScoringType.BANDPASS_FFT, BandpassFFTScoringConfig()),
            )
        )
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(
        command=GuiCommandType.SOFTWARE_FOCUS_CONFIGURE,
        payload={
            "config": {
                "selection_type": "MAXIMUM",
                "selection_config": {"rel_range": 50, "step_size": 5},
                "scoring_type": algorithm,
                "scoring_config": {},
            },
        },
    ))

    assert response.ok
    config = automaton.focus_nav.software_focus.default_config
    scorer = create_focus_scorer(config.scoring[0], **config.scoring[1].kwargs())
    assert scorer is not None


def test_blocking_software_focus_keeps_ping_and_stop_responsive() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_run(fov_id=None, stop_event=None, apply=True):
        """Block until the GUI cancellation event is set."""
        del fov_id, apply
        started.set()
        assert stop_event is not None
        stop_event.wait(timeout=1)
        return SimpleNamespace(
            focus_status=FocusStatusType.UNKNOWN,
            curve_status=FocusCurveType.UNKNOWN,
            best_coordinate=None,
            previous_coordinate=Coordinate(1, 2, 3),
            scans=(),
        )

    automaton.focus_nav.software_focus.run = blocking_run
    response = facade.handle(GuiRequest(command=GuiCommandType.SOFTWARE_FOCUS_RUN))

    assert response.ok
    assert started.wait(timeout=1)
    assert facade.handle(GuiRequest(command=GuiCommandType.PING)).ok
    assert facade.handle(GuiRequest(command=GuiCommandType.STOP)).ok
    assert wait_for_operation(facade, "software_focus")["state"] == "cancelled"


def test_stop_cancels_focus_navigation_before_focus_work_continues() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_move(fov_id, manage_focus=True, stop_event=None):
        del manage_focus
        started.set()
        assert stop_event is not None
        stop_event.wait(timeout=1)
        return SimpleNamespace(
            fov_id=fov_id,
            is_locked=False,
            refocusing=False,
            software_focus_status=FocusStatusType.UNKNOWN,
            skipped=True,
            skip_reason="Focus navigation cancelled.",
        )

    automaton.focus_nav.move = blocking_move
    response = facade.handle(GuiRequest(
        command=GuiCommandType.FOV_MOVE,
        payload={"fov_id": 0},
    ))

    assert response.ok
    assert started.wait(timeout=1)
    assert facade.handle(GuiRequest(command=GuiCommandType.STAGE_STATUS)).ok
    assert facade.handle(GuiRequest(command=GuiCommandType.STOP)).ok
    assert wait_for_operation(facade, "focus_navigation")["state"] == "cancelled"


def test_stop_remains_responsive_during_long_z_stack() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_z_stack(frame_metadata, z_coordinates, settings=None, stop_event=None):
        del frame_metadata, z_coordinates, settings
        started.set()
        assert stop_event is not None
        stop_event.wait(timeout=1)
        return Frame(frame_metadata=[SimpleNamespace(fov_id=0)], array=np.zeros((1, 1, 1)), saved_paths=[None])

    automaton.acq_mngr.take_z_stack = blocking_z_stack
    response = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_TAKE_Z_STACK,
        payload={"start_z": 0, "end_z": 1, "step_z": 1, "image_transport": IMAGE_TRANSPORT_RAW},
    ))

    assert response.ok
    assert started.wait(timeout=1)
    stop_response = facade.handle(GuiRequest(command=GuiCommandType.STOP))
    assert stop_response.ok
    assert wait_for_operation(facade, "z_stack_acquisition")["state"] == "cancelled"


def test_shutdown_cancels_long_z_stack_before_closing_controllers() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()

    def blocking_z_stack(frame_metadata, z_coordinates, settings=None, stop_event=None):
        del frame_metadata, z_coordinates, settings
        started.set()
        assert stop_event is not None
        stop_event.wait(timeout=1)
        return Frame(
            frame_metadata=[SimpleNamespace(fov_id=0)],
            array=np.zeros((1, 1, 1)),
            saved_paths=[None],
        )

    automaton.acq_mngr.take_z_stack = blocking_z_stack
    response = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_TAKE_Z_STACK,
        payload={"start_z": 0, "end_z": 1, "step_z": 1, "image_transport": IMAGE_TRANSPORT_RAW},
    ))

    assert response.ok
    assert started.wait(timeout=1)
    assert facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_STATUS)).ok
    shutdown = facade.handle(GuiRequest(command=GuiCommandType.SHUTDOWN))
    assert shutdown.ok
    assert wait_for_operation(facade, "z_stack_acquisition")["state"] == "cancelled"
    assert automaton.shutdown_count == 1
    assert all(
        controller["connected"] is False
        for controller in shutdown.payload["controllers"]
    )


def test_second_stage_movement_is_rejected_until_first_stops() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)
    started = threading.Event()
    stopped = threading.Event()
    calls = []

    def blocking_move(target, block=True):
        calls.append((target, block))
        started.set()
        stopped.wait(timeout=1)

    def stop():
        stopped.set()

    automaton.focus_nav.stage.move = blocking_move
    automaton.focus_nav.stage.stop = stop
    first = facade.handle(GuiRequest(
        command=GuiCommandType.STAGE_MOVE_RELATIVE,
        payload={"dx": 1, "dy": 0, "dz": 0, "block": False},
    ))

    assert first.ok
    assert started.wait(timeout=1)
    second = facade.handle(GuiRequest(
        command=GuiCommandType.STAGE_RETURN_ORIGIN,
    ))
    assert not second.ok
    assert len(calls) == 1
    assert facade.handle(GuiRequest(command=GuiCommandType.STAGE_STOP)).ok
    assert wait_for_operation(facade, "stage_movement")["state"] == "cancelled"


@pytest.mark.parametrize(
    ("command", "payload"),
    [
        (GuiCommandType.ACQUISITION_TAKE_FRAME, {"settings": {"save": "false"}}),
        (GuiCommandType.ACQUISITION_TAKE_FRAME, {"use_current_main_controls": "false"}),
        (GuiCommandType.FOV_INITIALISE, {"fovs": [{"fov_id": 0, "x": 1, "y": 2, "z": 3}], "use_autofocus": "false"}),
        (GuiCommandType.STAGE_GET_COORDINATES, {"query_hardware": "false"}),
        (GuiCommandType.STAGE_MOVE_ABSOLUTE, {"x": 1, "y": 0, "z": 0, "block": "false"}),
        (GuiCommandType.STAGE_MOVE_RELATIVE, {"dx": 1, "dy": 0, "dz": 0, "block": "false"}),
        (GuiCommandType.AUTOFOCUS_INITIALISE, {"lock_after_initialise": "false"}),
        (GuiCommandType.DMD_DISPLAY_PATTERN, {"pattern": "full", "warp": "false"}),
    ],
)
def test_external_boolean_strings_are_rejected(command, payload) -> None:
    response = AutomatonGuiFacade(FakeAutomaton()).handle(GuiRequest(command=command, payload=payload))

    assert not response.ok
    assert "must be bool" in (response.error or "")


@pytest.mark.parametrize(("plane_count", "accepted"), [(9999, True), (10000, True), (10001, False)])
def test_z_stack_plane_limit_boundary(plane_count, accepted) -> None:
    payload = {"start_z": 0, "end_z": plane_count - 1, "step_z": 1}

    if accepted:
        assert len(gui_z_coordinates_from_payload(payload)) == plane_count
    else:
        with pytest.raises(ValueError, match="cannot exceed 10000 planes"):
            gui_z_coordinates_from_payload(payload)


def test_facade_handles_strategy_lifecycle_requests() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(command=GuiCommandType.STRATEGY_LIST))

    assert response.ok
    strategy_names = [strategy["name"] for strategy in response.payload["strategies"]]
    assert "NoStrategy" in strategy_names
    assert "SimpleImagingStrategy" in strategy_names
    assert response.payload["strategy"]["name"] is None

    response = facade.handle(GuiRequest(command=GuiCommandType.STRATEGY_SET, payload={"name": "NoStrategy"}))
    assert response.ok
    assert response.payload["strategy"]["name"] == "NoStrategy"
    assert response.payload["strategy"]["is_initialised"] is False

    response = facade.handle(
        GuiRequest(
            command=GuiCommandType.FOV_INITIALISE,
            payload={"fovs": [{"fov_id": 0, "x": 1, "y": 2, "z": 3}]},
        )
    )
    assert response.ok
    assert response.payload["fovs"] == [{"fov_id": 0, "x": 1.0, "y": 2.0, "z": 3.0, "channel_id": 0}]
    assert response.payload["strategy"]["is_initialised"] is True

    response = facade.handle(GuiRequest(command=GuiCommandType.STRATEGY_START))
    assert response.ok
    assert response.payload["strategy_active"] is True
    assert response.payload["strategy"]["running"] is True

    response = facade.handle(GuiRequest(command=GuiCommandType.STRATEGY_STOP))
    assert response.ok
    assert response.payload["strategy_active"] is False
    assert response.payload["strategy"]["stopped"] is True


def test_strategy_status_streams_new_frame_and_dmd_previews_once() -> None:
    automaton = FakeAutomaton()
    automaton._latest_frame = SimpleNamespace(
        array=np.ones((1, 3, 4), dtype=np.uint16),
        saved_paths=[None],
        fov_id=0,
    )
    automaton._latest_frame_sequence = 1
    automaton._latest_projection_pattern = np.ones((20, 10), dtype=np.uint8)
    automaton._latest_projection_sequence = 1
    facade = AutomatonGuiFacade(automaton)

    first = facade.handle(GuiRequest(
        command=GuiCommandType.STRATEGY_STATUS,
        payload={"image_transport": IMAGE_TRANSPORT_RAW},
    ))
    second = facade.handle(GuiRequest(
        command=GuiCommandType.STRATEGY_STATUS,
        payload={"image_transport": IMAGE_TRANSPORT_RAW},
    ))

    assert first.ok
    assert "preview" in first.payload["frame"]
    assert "preview" in first.payload["dmd"]
    assert "frame" not in second.payload
    assert "dmd" not in second.payload


def test_fov_initialisation_builds_global_and_per_fov_focus_policies() -> None:
    automaton = FakeAutomaton()
    facade = AutomatonGuiFacade(automaton)

    response = facade.handle(GuiRequest(
        command=GuiCommandType.FOV_INITIALISE,
        payload={
            "fovs": [
                {"fov_id": 0, "x": 1, "y": 2, "z": 3},
                {
                    "fov_id": 1, "x": 4, "y": 5, "z": 6,
                    "focus_config": {
                        "run_software_focus_on_arrival": True,
                        "software_focus": {
                            "selection_type": "MAXIMUM",
                            "selection_config": {"rel_range": 30, "step_size": 3},
                            "scoring_type": "LAPLACIAN_VAR",
                            "scoring_config": {},
                        },
                    },
                },
            ],
            "focus_config": {
                "use_autofocus": True,
                "refocus": True,
                "refocus_using_software_focus": True,
                "software_focus": {
                    "selection_type": "MAXIMUM",
                    "selection_config": {"rel_range": 40, "step_size": 4},
                    "scoring_type": "STEEL",
                    "scoring_config": {"rowshift": 25, "colshift": 0, "normalise": False},
                },
                "default_fov_config": {
                    "lock_autofocus_on_fov": True,
                },
            },
        },
    ))

    assert response.ok
    assert automaton.initialise_focus_config.use_autofocus
    assert automaton.initialise_focus_config.refocus_using_software_focus
    assert automaton.initialise_fov_configs[1].run_software_focus_on_arrival
    assert automaton.initialise_fov_configs[1].software_focus_config.selection[1].rel_range == 30
    assert automaton.focus_nav.software_focus.default_config.selection[1].rel_range == 40


def test_facade_rejects_mutating_requests_during_strategy() -> None:
    automaton = FakeAutomaton()
    automaton.strategy_has_started = lambda: True
    facade = AutomatonGuiFacade(automaton)

    rejected = facade.handle(GuiRequest(command=GuiCommandType.LED_SET, payload={"led": "LED_450_NM", "brightness": 22}))
    pattern_rejected = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN,
        payload={"filename_pattern": "{frame_id}"},
    ))
    allowed = facade.handle(GuiRequest(command=GuiCommandType.LED_DISABLE_ALL))

    assert not rejected.ok
    assert not pattern_rejected.ok
    assert "not allowed while a strategy is running" in pattern_rejected.error
    assert allowed.ok


def test_facade_stage_request_missing_stage_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_stage=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.STAGE_STATUS))

    assert not response.ok
    assert "no stage is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI stage request ignored because no stage is configured."]


def test_facade_led_request_missing_led_manager_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_led_manager=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.LED_LIST))

    assert not response.ok
    assert "no LED manager is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI LED request ignored because no LED manager is configured."]


def test_facade_camera_request_missing_camera_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_camera=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.CAMERA_STATUS))

    assert not response.ok
    assert "no camera is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI camera request ignored because no camera is configured."]


def test_facade_filter_wheel_request_missing_filter_wheel_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_filter_wheel=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.FILTER_WHEEL_STATUS))

    assert not response.ok
    assert "no filter wheel is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI filter wheel request ignored because no filter wheel is configured."]


def test_facade_dmd_request_missing_dmd_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_dmd=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_STATUS))

    assert not response.ok
    assert "no DMD is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI DMD request ignored because no DMD is configured."]


def test_facade_autofocus_request_missing_autofocus_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_autofocus=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_STATUS))

    assert not response.ok
    assert "no autofocus is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI autofocus request ignored because no autofocus is configured."]


def test_facade_software_focus_request_missing_software_focus_logs_and_returns_error(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr("evomachine.gui.facade.logger.warning", lambda message: warnings.append(message))
    facade = AutomatonGuiFacade(FakeAutomaton(with_software_focus=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.SOFTWARE_FOCUS_STATUS))

    assert not response.ok
    assert "no software focus is configured" in response.error
    assert warnings == ["AutomatonGuiFacade: GUI software focus request ignored because no software focus is configured."]


def test_facade_rejects_led_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.LED_SET, payload={"led": "LED_450_NM", "brightness": 22}))

    assert not response.ok
    assert "Initialise devices before using LED controls" in response.error


def test_facade_rejects_stage_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(
        GuiRequest(command=GuiCommandType.STAGE_MOVE_RELATIVE, payload={"dx": 1, "dy": 2, "dz": 3})
    )

    assert not response.ok
    assert "Initialise devices before using stage controls" in response.error


def test_facade_rejects_camera_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.CAMERA_SET_EXPOSURE, payload={"exposure": 150}))

    assert not response.ok
    assert "Initialise devices before using camera controls" in response.error


def test_facade_rejects_filter_wheel_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.FILTER_WHEEL_SET, payload={"filter_wheel": "BLOCKING"}))

    assert not response.ok
    assert "Initialise devices before using filter wheel controls" in response.error


def test_facade_rejects_dmd_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.DMD_DISPLAY_PATTERN, payload={"pattern": "full"}))

    assert not response.ok
    assert "Initialise devices before using DMD controls" in response.error


def test_facade_rejects_autofocus_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.AUTOFOCUS_LOCK))

    assert not response.ok
    assert "Initialise devices before using autofocus controls" in response.error


def test_facade_rejects_software_focus_request_before_devices_initialised() -> None:
    facade = AutomatonGuiFacade(FakeAutomaton(devices_initialised=False))

    response = facade.handle(GuiRequest(command=GuiCommandType.SOFTWARE_FOCUS_RUN))

    assert not response.ok
    assert "Initialise devices before using software focus controls" in response.error


def test_gui_request_timeout_keeps_failure_details_without_traceback(caplog, monkeypatch):
    import logging
    facade = AutomatonGuiFacade(FakeAutomaton())
    logger = logging.getLogger("evomachine.gui.facade")
    monkeypatch.setattr(logger, "propagate", True)

    def timeout(command, payload):
        raise TimeoutError("ASI command '/' timed out: no response on /dev/ttyUSB0 within 1 seconds.")

    monkeypatch.setattr(facade, "gui_handle_payload", timeout)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        response = facade.handle(GuiRequest(command=GuiCommandType.CAMERA_SET_EXPOSURE))
    assert not response.ok
    assert "TimeoutError:" in response.error and "/dev/ttyUSB0" in response.error
    record = next(record for record in caplog.records if record.name == logger.name)
    assert record.levelno == logging.WARNING and record.exc_info is None
    assert GuiCommandType.CAMERA_SET_EXPOSURE.value in record.getMessage()


def test_gui_z_stack_with_save_writes_one_file_on_virtual_microscope(tmp_path) -> None:
    """GUI 'Acquire Z Stack' with Save on writes one stack file (issue #96)."""
    import re

    from evomachine.gui.runtime import build_virtual_automaton

    automaton = build_virtual_automaton()
    facade = AutomatonGuiFacade(automaton)
    assert facade.handle(GuiRequest(command=GuiCommandType.INITIALISE_DEVICES)).ok
    initialisation = wait_for_operation(facade, "initialisation", timeout=5.0)
    assert initialisation["state"] == "completed", initialisation
    assert initialisation["result"]["devices_initialised"], initialisation
    assert facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_SET_DIRECTORY, payload={"directory": str(tmp_path)},
    )).ok
    assert facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN,
        payload={"filename_pattern": "{file_id}_{light}_FOV{fov_id}_Z{z_range}_{datetime}"},
    )).ok

    response = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_TAKE_Z_STACK,
        payload={
            "start_z": -1, "end_z": 1, "step_z": 0.5,
            "leds": {"LED_450_NM": 10},
            "settings": {"save": True, "illuminate_dmd": False},
            "image_transport": IMAGE_TRANSPORT_RAW,
        },
    ))
    assert response.ok, response
    operation = wait_for_operation(facade, "z_stack_acquisition", timeout=30.0)
    assert operation["state"] == "completed", operation

    (path,) = tmp_path.glob("*.tiff")
    assert re.fullmatch(r"000001_450NM_FOV\d*_Z-1,0.5,1_\d{6}_\d{6}\.tiff", path.name), path.name
    payload = operation["result"]["frame"]
    assert payload["planes"] == 5
    assert set(payload["saved_paths"]) == {str(path)}
    image, metadata = FileManager.load_frame(path)
    assert image.shape[0] == 5 and len(metadata["FrameMetaData"]) == 5

    listed = facade.handle(GuiRequest(command=GuiCommandType.ACQUISITION_LIST_FILES))
    assert [item["label"] for item in listed.payload["acquisition_files"]] == [path.name]
    loaded = facade.handle(GuiRequest(
        command=GuiCommandType.ACQUISITION_LOAD_FRAME,
        payload={"filename": str(path), "image_transport": IMAGE_TRANSPORT_RAW},
    ))
    assert loaded.ok and loaded.payload["frame"]["kind"] == "loaded_z_stack"
    assert loaded.payload["frame"]["planes"] == 5
