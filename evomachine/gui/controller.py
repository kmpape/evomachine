from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QTimer, QObject, QThread, pyqtSignal, pyqtSlot

from evomachine.config import get_logger
from evomachine.gui.image_payloads import (
    IMAGE_TRANSPORT_AUTO,
    IMAGE_TRANSPORT_ENV,
    IMAGE_TRANSPORT_SOCKET_TIFF,
    IMAGE_TRANSPORT_TEMP_TIFF,
    normalise_image_transport,
)
from evomachine.gui.protocol import GUI_HOST_ENV as HOST_ENV
from evomachine.gui.protocol import GUI_PORT_ENV as PORT_ENV
from evomachine.gui.protocol import GuiCommandType, GuiRequest, GuiResponse
from evomachine.gui.socket_transport import GuiSocketClient


logger = get_logger(name=__name__)


class RpcClientWorker(QObject):
    """Qt worker that performs blocking socket requests off the GUI thread."""

    response_ready = pyqtSignal(object)
    request_failed = pyqtSignal(object, str)

    def __init__(self, client: GuiSocketClient):
        super().__init__()
        self.client = client

    @pyqtSlot(object)
    def send_request(self, request: GuiRequest) -> None:
        try:
            self.response_ready.emit(self.client.request_object(request))
        except Exception as error:
            if isinstance(error, (TimeoutError, ConnectionError, OSError)):
                logger.warning("GUI transport failed for %s: %s", request.command.value, error)
            else:
                logger.exception("GUI transport failed for %s.", request.command.value)
            self.request_failed.emit(request, f"{type(error).__name__}: {error}")

    @pyqtSlot()
    def close(self) -> None:
        self.client.close()


class EvoMachineGuiController(QObject):
    """Qt-facing controller used by the Napari panels."""

    request_ready = pyqtSignal(object)
    response_error = pyqtSignal(str)
    request_error = pyqtSignal(object, str)
    controller_status_received = pyqtSignal(dict)
    logs_received = pyqtSignal(dict)
    fovs_received = pyqtSignal(list)
    stage_status_received = pyqtSignal(dict)
    stage_coordinates_received = pyqtSignal(dict)
    camera_status_received = pyqtSignal(dict)
    virtual_image_source_received = pyqtSignal(dict)
    acquisition_files_received = pyqtSignal(list)
    acquisition_directory_received = pyqtSignal(dict)
    output_configuration_received = pyqtSignal(dict)
    acquisition_loading_directory_received = pyqtSignal(str)
    frame_received = pyqtSignal(dict)
    filter_wheel_status_received = pyqtSignal(dict)
    led_list_received = pyqtSignal(list)
    led_state_received = pyqtSignal(dict)
    dmd_status_received = pyqtSignal(dict)
    dmd_calibration_points_received = pyqtSignal(dict)
    autofocus_status_received = pyqtSignal(dict)
    software_focus_status_received = pyqtSignal(dict)
    focus_defaults_received = pyqtSignal(dict)
    strategy_focus_received = pyqtSignal(dict)
    operation_status_received = pyqtSignal(dict)
    strategies_received = pyqtSignal(list)
    strategy_status_received = pyqtSignal(dict)
    strategy_generation_received = pyqtSignal(dict)
    autostrat_strategies_received = pyqtSignal(list)
    autostrat_strategy_received = pyqtSignal(dict)
    autostrat_validation_received = pyqtSignal(dict)
    autostrat_configuration_received = pyqtSignal(dict)
    lifecycle_status_received = pyqtSignal(dict)

    def __init__(
            self,
            host: str | None = None,
            port: int | None = None,
            client: GuiSocketClient | None = None,
            start_worker: bool = True,
    ):
        super().__init__()
        resolved_host = host or os.environ.get(HOST_ENV, "127.0.0.1")
        resolved_port = port if port is not None else int(os.environ.get(PORT_ENV, "0"))
        self.client = client if client is not None else GuiSocketClient(host=resolved_host, port=resolved_port)
        self._requested_image_transport = normalise_image_transport(os.environ.get(IMAGE_TRANSPORT_ENV))
        self._image_transport = (
            IMAGE_TRANSPORT_SOCKET_TIFF
            if self._requested_image_transport == IMAGE_TRANSPORT_AUTO
            else self._requested_image_transport
        )
        self._thread: QThread | None = None
        self._worker: RpcClientWorker | None = None
        self._closed = False
        self._request_commands: dict[str, GuiCommandType] = {}
        self._completed_operation_ids: dict[str, str] = {}
        self._last_device_states: dict[str, Any] = {}
        self._completed_initialisation_id = None
        self._initialisation_timer = QTimer(self)
        self._initialisation_timer.setInterval(250)
        self._initialisation_timer.timeout.connect(self._poll_initialisation)
        if start_worker:
            self._thread = QThread()
            self._worker = RpcClientWorker(client=self.client)
            self._worker.moveToThread(self._thread)
            self.request_ready.connect(self._worker.send_request)
            self._worker.response_ready.connect(self._handle_response)
            self._worker.request_failed.connect(self._handle_request_failure)
            self._thread.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._initialisation_timer.stop()
        self._request_shutdown_before_close()
        if self._worker is not None:
            self._worker.close()
        else:
            self.client.close()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(1000)

    def _request_shutdown_before_close(self) -> None:
        """Best-effort terminal shutdown request before disconnecting the GUI."""
        request = GuiRequest(command=GuiCommandType.SHUTDOWN)
        shutdown_client = self.client
        owns_client = False
        if isinstance(self.client, GuiSocketClient):
            shutdown_client = GuiSocketClient(
                host=self.client.host,
                port=self.client.port,
                timeout=min(self.client.timeout, 2.0),
            )
            owns_client = True
        try:
            response = shutdown_client.request_object(request)
            if not response.ok:
                error = response.error or "Unknown automaton shutdown error."
                logger.error("EvoMachine GUI shutdown failed: %s", error)
                self.response_error.emit(error)
        except Exception as error:
            logger.error("EvoMachine GUI could not request shutdown: %s: %s", type(error).__name__, error)
            self.response_error.emit(f"{type(error).__name__}: {error}")
        finally:
            if owns_client:
                shutdown_client.close()

    def ping(self) -> None:
        self._send(GuiCommandType.PING)

    def _poll_initialisation(self) -> None:
        if GuiCommandType.INITIALISATION_STATUS not in self._request_commands.values():
            self._send(GuiCommandType.INITIALISATION_STATUS)

    def initialise_devices(self) -> None:
        self._send(GuiCommandType.INITIALISE_DEVICES)

    def stop(self) -> None:
        self._send(GuiCommandType.STOP)

    def shutdown_automaton(self) -> None:
        self._send(GuiCommandType.SHUTDOWN)

    def refresh_controller_status(self) -> None:
        self._send(GuiCommandType.CONTROLLER_STATUS)

    def refresh_cached_controller_status(self) -> None:
        """Read recorded controller health without adding hardware probes."""
        if GuiCommandType.CONTROLLER_CACHED_STATUS not in self._request_commands.values():
            self._send(GuiCommandType.CONTROLLER_CACHED_STATUS)

    def refresh_logs(self, after_sequence: int = 0) -> None:
        self._send(GuiCommandType.LOGS_RECENT, {"after_sequence": after_sequence})

    def initialise_fovs(
            self,
            fovs: list[dict[str, Any]],
            use_autofocus: bool = False,
            focus_config: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"fovs": fovs, "use_autofocus": use_autofocus}
        if focus_config is not None:
            payload["focus_config"] = focus_config
        self._send(GuiCommandType.FOV_INITIALISE, payload)

    def move_to_fov(self, fov_id: int) -> None:
        self._send(GuiCommandType.FOV_MOVE, {"fov_id": fov_id})

    def refresh_fov_movement_operation(self) -> None:
        self._send(GuiCommandType.FOV_MOVEMENT_STATUS)

    def refresh_stage(self) -> None:
        self._send(GuiCommandType.STAGE_GET_COORDINATES)

    def move_stage_absolute(
            self,
            x: float | None,
            y: float | None,
            z: float | None,
    ) -> None:
        self._send(
            GuiCommandType.STAGE_MOVE_ABSOLUTE,
            {"x": x, "y": y, "z": z, "block": False},
        )

    def move_stage_relative(self, dx: float | None, dy: float | None, dz: float | None) -> None:
        self._send(GuiCommandType.STAGE_MOVE_RELATIVE, {"dx": dx, "dy": dy, "dz": dz, "block": False})

    def move_stage_fov(self, direction: str, multiplier: float = 1.0) -> None:
        self._send(
            GuiCommandType.STAGE_MOVE_FOV,
            {"direction": direction, "multiplier": multiplier, "block": False},
        )

    def stop_stage(self) -> None:
        self._send(GuiCommandType.STAGE_STOP)

    def refresh_stage_movement_operation(self) -> None:
        self._send(GuiCommandType.STAGE_MOVEMENT_STATUS)

    def return_stage_to_origin(self) -> None:
        self._send(GuiCommandType.STAGE_RETURN_ORIGIN)

    def zero_stage_coordinates(self) -> None:
        self._send(GuiCommandType.STAGE_ZERO_COORDINATES)

    def refresh_camera(self) -> None:
        self._send(GuiCommandType.CAMERA_STATUS)

    def probe_image_transport(self) -> None:
        if self._requested_image_transport == IMAGE_TRANSPORT_AUTO:
            self._send(GuiCommandType.IMAGE_TRANSPORT_PROBE)

    def set_camera_exposure(self, exposure: float) -> None:
        self._send(GuiCommandType.CAMERA_SET_EXPOSURE, {"exposure": exposure})

    def refresh_virtual_image_source(self) -> None:
        """
        Request the active virtual-camera image-source configuration.

        Returns
        -------
        None
        """
        self._send(GuiCommandType.VIRTUAL_IMAGE_SOURCE_STATUS)

    def set_virtual_image_source(
            self,
            mode: str,
            directory: str | None,
            filename_glob: str,
    ) -> None:
        """
        Request a new virtual-camera image source.

        Parameters
        ----------
        mode
            Source mode value, either ``random`` or ``folder``.
        directory
            Folder containing source TIFFs, or None for random mode.
        filename_glob
            Relative glob used to select source TIFFs.

        Returns
        -------
        None
        """
        self._send(
            GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET,
            {"mode": mode, "directory": directory, "filename_glob": filename_glob},
        )

    def refresh_acquisition_files(self, directory: str | None = None) -> None:
        payload = {} if directory is None else {"directory": directory}
        self._send(GuiCommandType.ACQUISITION_LIST_FILES, payload)

    def set_acquisition_directory(self, directory: str) -> None:
        self._send(GuiCommandType.ACQUISITION_SET_DIRECTORY, {"directory": directory})

    def set_acquisition_filename_pattern(self, filename_pattern: str) -> None:
        """
        Request a new filename pattern for subsequent saved acquisitions.

        Parameters
        ----------
        filename_pattern
            Valid Python format pattern using supported FileNameField names.

        Returns
        -------
        None
        """
        self._send(
            GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN,
            {"filename_pattern": filename_pattern},
        )

    def load_acquisition_frame(self, filename: str, image_transport: str | None = None) -> None:
        payload: dict[str, Any] = {"filename": filename}
        if image_transport is not None:
            payload["image_transport"] = normalise_image_transport(image_transport)
        self._send(GuiCommandType.ACQUISITION_LOAD_FRAME, self._with_image_transport(payload))

    def acquire_frame(self, payload: dict[str, Any] | None = None) -> None:
        self._send(GuiCommandType.ACQUISITION_TAKE_FRAME, self._with_image_transport(payload))

    def acquire_z_stack(self, payload: dict[str, Any] | None = None) -> None:
        self._send(GuiCommandType.ACQUISITION_TAKE_Z_STACK, self._with_image_transport(payload))

    def refresh_z_stack_operation(self) -> None:
        if GuiCommandType.ACQUISITION_Z_STACK_STATUS not in self._request_commands.values():
            self._send(GuiCommandType.ACQUISITION_Z_STACK_STATUS)

    def refresh_filter_wheel(self) -> None:
        self._send(GuiCommandType.FILTER_WHEEL_STATUS)

    def set_filter_wheel(self, filter_wheel: str) -> None:
        self._send(GuiCommandType.FILTER_WHEEL_SET, {"filter_wheel": filter_wheel})

    def refresh_leds(self) -> None:
        self._send(GuiCommandType.LED_LIST)

    def refresh_led_state(self, led: str) -> None:
        self._send(GuiCommandType.LED_GET_STATE, {"led": led})

    def set_led(self, led: str, brightness: float, duration: float | None = None) -> None:
        self._send(GuiCommandType.LED_SET, {"led": led, "brightness": brightness, "duration": duration})

    def disable_led(self, led: str) -> None:
        self._send(GuiCommandType.LED_DISABLE, {"led": led})

    def disable_all_leds(self) -> None:
        self._send(GuiCommandType.LED_DISABLE_ALL)

    def refresh_dmd(self) -> None:
        self._send(GuiCommandType.DMD_STATUS)

    def display_dmd_pattern(
            self,
            pattern: str,
            config: dict[str, Any] | None = None,
            warp: bool = True,
    ) -> None:
        payload: dict[str, Any] = {"pattern": pattern, "warp": warp}
        if config is not None:
            payload["config"] = config
        self._send(GuiCommandType.DMD_DISPLAY_PATTERN, payload)

    def load_dmd_pattern(self, filename: str) -> None:
        self._send(GuiCommandType.DMD_LOAD_PATTERN, {"filename": filename})

    def display_loaded_dmd_pattern(self) -> None:
        self._send(GuiCommandType.DMD_DISPLAY_LOADED_PATTERN)

    def calibrate_dmd(self) -> None:
        self._send(GuiCommandType.DMD_CALIBRATE)

    def refresh_dmd_calibration_operation(self) -> None:
        self._send(GuiCommandType.DMD_CALIBRATION_STATUS)

    def cancel_dmd_calibration(self) -> None:
        self._send(GuiCommandType.DMD_CANCEL_CALIBRATION)

    def load_dmd_calibration(self, filename: str) -> None:
        self._send(GuiCommandType.DMD_LOAD_CALIBRATION, {"filename": filename})

    def request_dmd_calibration_points(self) -> None:
        self._send(GuiCommandType.DMD_CALIBRATION_POINTS)

    def refresh_autofocus(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_STATUS)

    def configure_autofocus(self, config: dict[str, Any] | None = None) -> None:
        payload = {} if config is None else {"config": config}
        self._send(GuiCommandType.AUTOFOCUS_CONFIGURE, payload)

    def initialise_autofocus(
            self,
            lock_after_initialise: bool = False,
            config: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"lock_after_initialise": lock_after_initialise}
        if config is not None:
            payload["config"] = config
        self._send(GuiCommandType.AUTOFOCUS_INITIALISE, payload)

    def refresh_autofocus_calibration_operation(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_CALIBRATION_STATUS)

    def cancel_autofocus_calibration(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_CANCEL_CALIBRATION)

    def lock_autofocus(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_LOCK)

    def unlock_autofocus(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_UNLOCK)

    def reset_autofocus_offset(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_RESET_OFFSET)

    def disable_autofocus(self) -> None:
        self._send(GuiCommandType.AUTOFOCUS_DISABLE)

    def refresh_focus_defaults(self):
        self._send(GuiCommandType.FOCUS_DEFAULTS)

    def decide_strategy_reference(self, identifier, accepted):
        self._send(GuiCommandType.STRATEGY_REFERENCE_DECIDE, {"id": identifier, "accepted": accepted})

    def refresh_software_focus(self) -> None:
        self._send(GuiCommandType.SOFTWARE_FOCUS_STATUS)

    def configure_software_focus(self, config: dict[str, Any]) -> None:
        self._send(GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, {"config": config})

    def run_software_focus(self, action: str = "run") -> None:
        """Start a run, test, or calibration on the unified focus engine."""
        self._send(GuiCommandType.SOFTWARE_FOCUS_RUN, {"action": action})

    def edit_software_focus(self, action: str, smoothing: float | None = None) -> None:
        """Accept, clear, or refit the current reference profile."""
        self._send(GuiCommandType.SOFTWARE_FOCUS_EDIT, {"action": action, "smoothing": smoothing})

    def cancel_software_focus(self) -> None:
        """Cancel the running unified focus operation."""
        self._send(GuiCommandType.SOFTWARE_FOCUS_CANCEL)

    def refresh_software_focus_operation(self) -> None:
        if GuiCommandType.SOFTWARE_FOCUS_OPERATION_STATUS not in self._request_commands.values():
            self._send(GuiCommandType.SOFTWARE_FOCUS_OPERATION_STATUS)

    def show_latest_software_focus_stack(self) -> None:
        """Request a fresh image transfer for the latest completed focus scan."""
        self._send(GuiCommandType.SOFTWARE_FOCUS_LATEST_STACK, self._with_image_transport({}))

    def refresh_strategy_status(self) -> None:
        self._send(GuiCommandType.STRATEGY_STATUS, self._with_image_transport({}))

    def refresh_strategies(self) -> None:
        self._send(GuiCommandType.STRATEGY_LIST)

    def set_strategy(self, name: str, file_path: str | None = None) -> None:
        payload: dict[str, Any] = {"name": name}
        if file_path is not None:
            payload["file_path"] = file_path
        self._send(GuiCommandType.STRATEGY_SET, payload)

    def start_strategy(self) -> None:
        self._send(GuiCommandType.STRATEGY_START)

    def generate_strategy(self, prompt: str) -> None:
        self._send(GuiCommandType.STRATEGY_GENERATE, {"prompt": prompt})

    def cancel_strategy_generation(self) -> None:
        self._send(GuiCommandType.STRATEGY_GENERATION_CANCEL)

    def configure_autostrat(
            self,
            *,
            api_key: str,
            provider: str,
            model: str,
            base_url: str | None,
            preset: str,
    ) -> None:
        self._send(
            GuiCommandType.AUTOSTRAT_CONFIGURE,
            {
                "api_key": api_key,
                "provider": provider,
                "model": model,
                "base_url": base_url,
                "preset": preset,
            },
        )

    def refresh_strategy_generation(self) -> None:
        self._send(GuiCommandType.STRATEGY_GENERATION_STATUS)

    def refresh_autostrat_strategies(self) -> None:
        self._send(GuiCommandType.AUTOSTRAT_STRATEGY_LIST)

    def load_autostrat_strategy(self, name: str) -> None:
        self._send(GuiCommandType.AUTOSTRAT_STRATEGY_LOAD, {"name": name})

    def save_autostrat_strategy(
            self, name: str, source: str, *, overwrite: bool = False
    ) -> None:
        self._send(
            GuiCommandType.AUTOSTRAT_STRATEGY_SAVE,
            {"name": name, "source": source, "overwrite": overwrite},
        )

    def validate_autostrat_strategy(self, source: str) -> None:
        self._send(GuiCommandType.AUTOSTRAT_STRATEGY_VALIDATE, {"source": source})

    def set_generated_strategy(self, generation_id: str) -> None:
        self._send(GuiCommandType.STRATEGY_SET, {"generation_id": generation_id})

    def set_autostrat_strategy(self, name: str, source: str) -> None:
        self._send(
            GuiCommandType.STRATEGY_SET,
            {"autostrat_name": name, "autostrat_source": source},
        )

    def stop_strategy(self) -> None:
        self._send(GuiCommandType.STRATEGY_STOP)

    def _send(self, command: GuiCommandType, payload: dict[str, Any] | None = None) -> None:
        request = GuiRequest(command=command, payload={} if payload is None else payload)
        self._request_commands[request.request_id] = command
        if self._worker is None:
            try:
                response = self.client.request_object(request)
            except Exception as error:
                if isinstance(error, (TimeoutError, ConnectionError, OSError)):
                    logger.warning("GUI transport failed for %s: %s", command.value, error)
                else:
                    logger.exception("GUI transport failed for %s.", command.value)
                self._handle_request_failure(request, f"{type(error).__name__}: {error}")
            else:
                self._handle_response(response)
            return
        self.request_ready.emit(request)

    def _handle_request_failure(self, request: GuiRequest, error: str) -> None:
        self._handle_response(GuiResponse(request_id=request.request_id, ok=False, error=error))

    def _with_image_transport(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        updated = {} if payload is None else dict(payload)
        updated.setdefault("image_transport", self._image_transport)
        return updated

    @pyqtSlot(object)
    def _handle_response(self, response: GuiResponse) -> None:
        command = self._request_commands.pop(response.request_id, None)
        generation_response = command in {
            GuiCommandType.STRATEGY_GENERATE,
            GuiCommandType.STRATEGY_GENERATION_STATUS,
            GuiCommandType.STRATEGY_GENERATION_CANCEL,
        }
        if not response.ok:
            if generation_response:
                self.strategy_generation_received.emit({"state": "failed", "error": response.error})
                return
            error = response.error or "Unknown automaton RPC error."
            if command is not None:
                self.request_error.emit(command, error)
            self.response_error.emit(error)
            return
        payload = response.payload
        # Cached reads also carry peripheral state changed by backend cleanup or
        # other actions. Reuse the existing panel signals, only on state changes.
        for key, state in payload.get("device_states", {}).items():
            if key not in self._last_device_states or self._last_device_states[key] != state:
                self._last_device_states[key] = state
                payload = {**payload, **state} if key == "lifecycle" else {**payload, key: state}
        initialisation = payload.get("initialisation")
        if initialisation is None and payload.get("operation", {}).get("kind") == "initialisation":
            initialisation = payload["operation"]
        if isinstance(initialisation, dict) and not payload.get("cached"):
            if initialisation.get("state") == "running":
                self._initialisation_timer.start()
            else:
                self._initialisation_timer.stop()
                operation_id = initialisation.get("operation_id")
                if operation_id != self._completed_initialisation_id:
                    self._completed_initialisation_id = operation_id
                    result = initialisation.get("result")
                    if isinstance(result, dict):
                        payload = {**result, **payload}
        if "image_transport_probe" in payload:
            self._handle_image_transport_probe(payload["image_transport_probe"])
        if "coordinate" in payload:
            self.stage_coordinates_received.emit(payload)
        if "controllers" in payload:
            self.controller_status_received.emit(payload)
        if "logs" in payload:
            self.logs_received.emit(payload["logs"])
        if "fovs" in payload:
            self.fovs_received.emit(payload["fovs"])
        if "stage" in payload and "coordinate" not in payload:
            self.stage_status_received.emit(payload["stage"])
        if "camera" in payload:
            self.camera_status_received.emit(payload["camera"])
        if "virtual_image_source" in payload:
            self.virtual_image_source_received.emit(payload["virtual_image_source"])
        if "acquisition_files" in payload:
            self.acquisition_files_received.emit(payload["acquisition_files"])
        if "acquisition_directory" in payload:
            self.acquisition_directory_received.emit({
                "directory": payload["acquisition_directory"],
            })
        if "filename_pattern" in payload:
            self.output_configuration_received.emit({
                "directory": payload.get("acquisition_directory"),
                "filename_pattern": payload["filename_pattern"],
                "filename_pattern_fields": payload.get("filename_pattern_fields", []),
            })
        if "loading_directory" in payload:
            self.acquisition_loading_directory_received.emit(payload["loading_directory"])
        if "frame" in payload:
            self.frame_received.emit(payload["frame"])
        if "filter_wheel" in payload:
            self.filter_wheel_status_received.emit(payload["filter_wheel"])
        if "leds" in payload:
            self.led_list_received.emit(payload["leds"])
        if "led_states" in payload:
            for state in payload["led_states"]:
                self.led_state_received.emit(state)
        if "state" in payload:
            self.led_state_received.emit(payload["state"])
        if "dmd" in payload:
            self.dmd_status_received.emit(payload["dmd"])
        if "dmd_calibration_points" in payload:
            self.dmd_calibration_points_received.emit(payload["dmd_calibration_points"])
        if "autofocus" in payload:
            self.autofocus_status_received.emit(payload["autofocus"])
        if "software_focus" in payload:
            self.software_focus_status_received.emit(payload["software_focus"])
        for key, signal in (("focus_defaults", self.focus_defaults_received),
                            ("strategy_focus", self.strategy_focus_received)):
            if key in payload:
                signal.emit(payload[key])
        if "operation" in payload:
            operation = payload["operation"]
            self.operation_status_received.emit(operation)
            result = operation.get("result") if isinstance(operation, dict) else None
            operation_id = operation.get("operation_id")
            kind = operation.get("kind", "")
            already_consumed = operation_id and self._completed_operation_ids.get(kind) == operation_id
            if isinstance(result, dict) and not already_consumed:
                if operation_id:
                    self._completed_operation_ids[kind] = operation_id
                if "coordinate" in result:
                    self.stage_coordinates_received.emit(result)
                if "frame" in result:
                    self.frame_received.emit(result["frame"])
                if "software_focus" in result:
                    self.software_focus_status_received.emit(result["software_focus"])
        if "strategies" in payload:
            self.strategies_received.emit(payload["strategies"])
        if "strategy" in payload:
            self.strategy_status_received.emit(payload["strategy"])
        if "generation" in payload:
            self.strategy_generation_received.emit(payload["generation"])
        if "autostrat_strategies" in payload:
            self.autostrat_strategies_received.emit(payload["autostrat_strategies"])
        if "autostrat_strategy" in payload:
            self.autostrat_strategy_received.emit(payload["autostrat_strategy"])
        if "autostrat_validation" in payload:
            self.autostrat_validation_received.emit(payload["autostrat_validation"])
        if "autostrat" in payload:
            self.autostrat_configuration_received.emit(payload["autostrat"])
        if (
            "devices_initialised" in payload
            or "shutdown" in payload
            or "strategy_active" in payload
            or "stopped" in payload
        ):
            self.lifecycle_status_received.emit(payload)

    def _handle_image_transport_probe(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        path = payload.get("path")
        token = payload.get("token")
        if not isinstance(path, str) or not isinstance(token, str):
            self._image_transport = IMAGE_TRANSPORT_SOCKET_TIFF
            return
        try:
            probe_path = Path(path)
            can_read = probe_path.read_text(encoding="ascii") == token
            probe_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Image transport probe read failed; falling back to socket TIFF transport.")
            can_read = False
        self._image_transport = IMAGE_TRANSPORT_TEMP_TIFF if can_read else IMAGE_TRANSPORT_SOCKET_TIFF
