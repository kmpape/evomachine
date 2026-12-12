from __future__ import annotations

from dataclasses import asdict

from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from evomachine.config import EVOMACHINE_DIR, get_logger
from evomachine.settings import SETTINGS
from evomachine.gui.protocol import (
    ALWAYS_ALLOWED_MUTATING_COMMANDS,
    MUTATING_COMMANDS,
    GuiCommandType,
    GuiRequest,
    GuiResponse,
)
from evomachine.gui.image_payloads import IMAGE_TRANSPORT_SOCKET_TIFF, array_to_preview_payload
from evomachine.gui.autostrat_config import AutoStratModelConfig
from evomachine.gui.operations import GuiOperationManager
from evomachine.gui.focus import FocusGuiState, reference_status, software_payload
from evomachine.gui.request_map import GUI_REQUEST_HANDLERS, gui_coordinate_to_payload
from evomachine.strategy_generation.files import StrategyFileStore


logger = get_logger(name=__name__)

_OPERATION_SAFE_MUTATING_COMMANDS = frozenset(
    {
        *ALWAYS_ALLOWED_MUTATING_COMMANDS,
        GuiCommandType.DMD_CANCEL_CALIBRATION,
        GuiCommandType.AUTOFOCUS_CANCEL_CALIBRATION,
    }
)


class AutomatonGuiFacade:
    """Allowlisted GUI command facade around one Automaton instance."""

    def __init__(self, automaton: Any):
        self.automaton = automaton
        self._last_dmd_pattern: str | None = None
        self._last_dmd_preview: dict[str, Any] | None = None
        self._loaded_dmd_pattern: dict[str, Any] | None = None
        self._last_software_focus_result: dict[str, Any] | None = None
        self._last_strategy_frame_sequence: int = 0
        self._last_strategy_projection_sequence: int = 0
        self.gui_operations = GuiOperationManager()
        self._initialisation_results = []
        self._attempted_controllers = set()
        self._controller_snapshot = {"controllers": []}
        self._last_dmd_pattern_state = None
        self._cached_dmd_display_state = None
        self._cached_dmd_display_payload: dict[str, Any] = {}
        self.focus_state = FocusGuiState(self)
        # Generation has no hardware access and must not lock out microscope controls.
        self.strategy_generation = GuiOperationManager()
        self.autostrat_enabled = False
        self.autostrat_model_config: AutoStratModelConfig | None = None
        self._installed_generation_id: str | None = None
        self._installed_generated_strategy = None
        self._installed_autostrat_name: str | None = None
        self.autostrat_strategy_store = StrategyFileStore(SETTINGS.autostrat_strategies_dir)

    def handle(self, request: GuiRequest) -> GuiResponse:
        active_operation = self.gui_operations.active()
        if active_operation is not None and active_operation["kind"] == "initialisation":
            allowed = {GuiCommandType.PING, GuiCommandType.CONTROLLER_STATUS,
                       GuiCommandType.CONTROLLER_CACHED_STATUS,
                       GuiCommandType.INITIALISATION_STATUS, GuiCommandType.LOGS_RECENT,
                       GuiCommandType.SOFTWARE_FOCUS_LATEST_STACK,
                       GuiCommandType.STOP, GuiCommandType.SHUTDOWN}
            if request.command not in allowed:
                return self._reject_request(request, "Device initialisation is running.")
        if (
                active_operation is not None
                and request.command in MUTATING_COMMANDS
                and request.command not in _OPERATION_SAFE_MUTATING_COMMANDS
        ):
            return self._reject_request(
                request, f"{request.command.value} is not allowed while "
                f"{active_operation['kind']} is running.",
            )
        if self.gui_strategy_active() and self.gui_is_rejected_during_strategy(request.command):
            return self._reject_request(
                request, f"{request.command.value} is not allowed while a strategy is running."
            )
        log_command = request.command in MUTATING_COMMANDS or request.command in {
            GuiCommandType.STOP,
            GuiCommandType.SHUTDOWN,
        }
        started_at = perf_counter()
        if log_command:
            logger.info("GUI command started: %s.", request.command.value)
        try:
            payload = self.gui_handle_payload(request.command, request.payload)
            if log_command:
                logger.info(
                    "GUI command completed: %s (%.2fs).",
                    request.command.value,
                    perf_counter() - started_at,
                )
            return GuiResponse(request_id=request.request_id, ok=True, payload=payload)
        except Exception as error:
            if isinstance(error, TimeoutError):
                logger.warning("GUI command %s timed out: %s", request.command.value, error)
            else:
                logger.exception("GUI command failed: %s.", request.command.value)
            return GuiResponse(
                request_id=request.request_id, ok=False, error=f"{type(error).__name__}: {error}"
            )

    @staticmethod
    def _reject_request(request: GuiRequest, message: str) -> GuiResponse:
        logger.warning("GUI command rejected: %s: %s", request.command.value, message)
        return GuiResponse(request_id=request.request_id, ok=False, error=message)

    def gui_strategy_active(self) -> bool:
        started = bool(self.automaton.strategy_has_started())
        stopped = bool(self.automaton.strategy_has_stopped())
        return bool(getattr(self.automaton, "_strategy_processing", False)) or (
            started and not stopped and not self.automaton.stopped()
        )

    @staticmethod
    def gui_is_rejected_during_strategy(command: GuiCommandType) -> bool:
        return command in MUTATING_COMMANDS and command not in ALWAYS_ALLOWED_MUTATING_COMMANDS

    def gui_handle_payload(
        self, command: GuiCommandType, payload: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            handler = GUI_REQUEST_HANDLERS[command]
        except KeyError as error:
            raise ValueError(f"Unsupported GUI command {command}.") from error
        return handler(self, payload)

    def gui_stage(self) -> Any:
        focus_nav = getattr(self.automaton, "focus_nav", None)
        stage = getattr(focus_nav, "stage", None)
        if stage is None:
            logger.warning(
                "AutomatonGuiFacade: GUI stage request ignored because no stage is configured."
            )
            raise RuntimeError("GUI stage request ignored because no stage is configured.")
        return stage

    def gui_acquisition_manager(self) -> Any:
        acq_mngr = getattr(self.automaton, "acq_mngr", None)
        if acq_mngr is None:
            logger.warning(
                "AutomatonGuiFacade: GUI acquisition request ignored because no acquisition manager is configured."
            )
            raise RuntimeError(
                "GUI acquisition request ignored because no acquisition manager is configured."
            )
        return acq_mngr

    def gui_led_manager(self) -> Any:
        acq_mngr = self.gui_acquisition_manager()
        led_manager = getattr(acq_mngr, "led_manager", None)
        if led_manager is None:
            logger.warning(
                "AutomatonGuiFacade: GUI LED request ignored because no LED manager is configured."
            )
            raise RuntimeError("GUI LED request ignored because no LED manager is configured.")
        return led_manager

    def gui_camera(self) -> Any:
        acq_mngr = self.gui_acquisition_manager()
        camera = getattr(acq_mngr, "camera", None)
        if camera is None:
            logger.warning(
                "AutomatonGuiFacade: GUI camera request ignored because no camera is configured."
            )
            raise RuntimeError("GUI camera request ignored because no camera is configured.")
        return camera

    def gui_filter_wheel(self) -> Any:
        acq_mngr = self.gui_acquisition_manager()
        filter_wheel = getattr(acq_mngr, "filter_wheel", None)
        if filter_wheel is None:
            filter_wheel = getattr(self.automaton, "_filt_wheel", None)
        if filter_wheel is None:
            logger.warning(
                "AutomatonGuiFacade: GUI filter wheel request ignored because no filter wheel is configured."
            )
            raise RuntimeError(
                "GUI filter wheel request ignored because no filter wheel is configured."
            )
        return filter_wheel

    def gui_dmd(self) -> Any:
        acq_mngr = getattr(self.automaton, "acq_mngr", None)
        dmd = getattr(acq_mngr, "dmd", None)
        if dmd is None:
            dmd = getattr(self.automaton, "_dmd", None)
        if dmd is None:
            logger.warning(
                "AutomatonGuiFacade: GUI DMD request ignored because no DMD is configured."
            )
            raise RuntimeError("GUI DMD request ignored because no DMD is configured.")
        return dmd

    def gui_autofocus(self) -> Any:
        focus_nav = getattr(self.automaton, "focus_nav", None)
        autofocus = getattr(focus_nav, "autofocus", None)
        if autofocus is None:
            autofocus = getattr(self.automaton, "_autofocus", None)
        if autofocus is None:
            logger.warning(
                "AutomatonGuiFacade: GUI autofocus request ignored because no autofocus is configured."
            )
            raise RuntimeError("GUI autofocus request ignored because no autofocus is configured.")
        return autofocus

    def gui_software_focus(self) -> Any:
        from copy import deepcopy
        from evomachine.softwarefocus import (
            MaximumFocusSelectionConfig, SoftwareFocus, SquaredGradientScoringConfig,
        )
        from evomachine.types import FocusScoringType, FocusSelectionType
        if self.focus_state.manual_software is None:
            base = self.gui_strategy_software_focus()
            if not isinstance(base, SoftwareFocus):
                return base
            config = replace(
                deepcopy(base.default_config),
                cropping_boxes=(),
                scoring=(FocusScoringType.SQUARED_GRAD_AVG, SquaredGradientScoringConfig()),
                selection=(FocusSelectionType.MAXIMUM,
                           deepcopy(base.default_config.selection[1])
                           if base.default_config.selection[0] is FocusSelectionType.MAXIMUM
                           else MaximumFocusSelectionConfig()),
            )
            self.focus_state.manual_software = SoftwareFocus(base.acquisition_manager, config)
            self.focus_state.manual_software.process_events = self.focus_state.process_events
        return self.focus_state.manual_software

    def gui_strategy_software_focus(self) -> Any:
        focus_nav = getattr(self.automaton, "focus_nav", None)
        software_focus = getattr(focus_nav, "software_focus", None)
        if software_focus is None:
            software_focus = getattr(self.automaton, "_swfocus", None)
        if software_focus is None:
            logger.warning(
                "AutomatonGuiFacade: GUI software focus request ignored because no software focus is configured."
            )
            raise RuntimeError(
                "GUI software focus request ignored because no software focus is configured."
            )
        return software_focus

    def gui_status_payload(self) -> dict[str, Any]:
        return {
            "devices_initialised": bool(self.automaton.devices_is_initialised()),
            "strategy_active": self.gui_strategy_active(),
            "stopped": bool(self.automaton.stopped()),
            "shutdown": bool(self.automaton.has_shutdown()),
            "initialisation": self.gui_operations.status("initialisation"),
            "initialisation_results": [asdict(item) for item in self._initialisation_results],
            "device_readiness": self.gui_device_readiness(),
            "operation_availability": self.gui_operation_availability(),
        }

    def gui_strategy_config(self) -> Any:
        cfg = getattr(self.automaton, "_cfg", None)
        if cfg is None:
            raise RuntimeError(
                "GUI strategy request ignored because no image processor config is configured."
            )
        return cfg

    def gui_strategy_status_payload(self) -> dict[str, Any]:
        strategy = getattr(self.automaton, "_strategy", None)
        command_names: list[str] = []
        command_error = None
        if strategy is not None:
            try:
                command_names = sorted(
                    command_type.name for command_type in strategy.register_automaton_commands()
                )
            except Exception as error:
                command_error = f"{type(error).__name__}: {error}"
        payload = {
            "name": None if strategy is None else strategy.name(),
            "generation_id": self._installed_generation_id
            if strategy is self._installed_generated_strategy else None,
            "autostrat_name": self._installed_autostrat_name,
            "is_initialised": bool(getattr(self.automaton, "_strategy_is_initialised", False)),
            "fovs_initialised": bool(getattr(self.automaton, "_fov_list_is_initialised", False)),
            "running": self.gui_strategy_active(),
            "started": bool(self.automaton.strategy_has_started()),
            "stopped": bool(self.automaton.strategy_has_stopped()) or (
                self.automaton.strategy_has_started() and self.automaton.stopped()
            ),
            "next_commands": len(getattr(self.automaton, "next_commands", []) or []),
            "last_commands": len(getattr(self.automaton, "last_commands", []) or []),
            "commands": command_names,
        }
        if command_error is not None:
            payload["error"] = command_error
        return payload

    def gui_fov_status_payload(self) -> list[dict[str, Any]]:
        fovs = getattr(self.automaton, "_fovs", {}) or {}
        return [
            {
                "fov_id": fov_id,
                **gui_coordinate_to_payload(coordinate),
            }
            for fov_id, coordinate in sorted(fovs.items())
        ]

    def gui_controller_status_payload(self) -> dict[str, Any]:
        active = self.gui_operations.active()
        if active is not None:
            return self._controller_snapshot
        self._controller_snapshot = {
            "controllers": [
                self._gui_controller_entry_payload(
                    controller=entry["controller"], owners=entry["owners"]
                )
                for entry in self._gui_controller_entries()
            ],
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._controller_snapshot

    def gui_controller_cached_status_payload(self) -> dict[str, Any]:
        """Read current recorded states even while a hardware operation owns connections."""
        previous = self._controller_snapshot.get("controllers", [])
        controllers = []
        for entry in self._gui_controller_entries():
            controller = entry["controller"]
            name = getattr(controller, "name", type(controller).__name__)
            getter = getattr(controller, "get_cached_state", None)
            if not callable(getter):
                # Older external controllers can only expose their last explicit check.
                cached = next((item for item in previous if item["name"] == name), None)
                if cached is not None:
                    controllers.append(cached)
                continue
            state = getter()
            controllers.append({
                "name": name,
                "type": type(controller).__name__,
                **asdict(state),
                "connected": bool(state.is_initialised and state.is_alive),
                "owners": entry["owners"],
                "warning": getattr(controller, "warning", None),
            })
        return {"controllers": controllers, "cached": True,
                "device_states": self.gui_cached_device_states_payload()}

    def gui_cached_device_states_payload(self) -> dict[str, Any]:
        """Expose recorded device state without querying any hardware."""
        from evomachine.gui.request_map import gui_led_manager_status_payload

        acq = getattr(self.automaton, "acq_mngr", None)
        nav = getattr(self.automaton, "focus_nav", None)
        readiness = self.gui_device_readiness()
        initialisation = self.gui_operations.status("initialisation")
        lifecycle = {
            "devices_initialised": bool(self.automaton.devices_is_initialised()),
            "device_readiness": readiness,
            "operation_availability": self.gui_operation_availability(),
            "stopped": bool(self.automaton.stopped()),
            "shutdown": bool(self.automaton.has_shutdown()),
            "strategy_active": self.gui_strategy_active(),
            "initialisation": None if initialisation is None else {
                key: value for key, value in initialisation.items() if key != "result"
            },
            "initialisation_results": [asdict(item) for item in self._initialisation_results],
        }
        states: dict[str, Any] = {"lifecycle": lifecycle}

        def flags(role: str, device: Any) -> dict[str, Any]:
            return {"cached": True, "is_initialised": bool(device.is_initialised()),
                    "is_alive": readiness[role]}

        leds = getattr(acq, "led_manager", None)
        if leds is not None:
            states.update(gui_led_manager_status_payload(self))
        camera = getattr(acq, "camera", None)
        if camera is not None:
            states["camera"] = {**flags("camera", camera), "exposure": camera.get_exposure()}
        wheel = getattr(acq, "filter_wheel", None)
        if wheel is not None:
            current = wheel.get_filter_wheel()
            states["filter_wheel"] = {
                **flags("filter_wheel", wheel),
                "current_filter": {"name": getattr(current, "name", str(current)),
                                   "value": getattr(current, "value", None)},
                "available_filters": [{"name": item.name, "value": item.value}
                                      for item in wheel.get_available_filters()],
            }
        dmd = getattr(acq, "dmd", None)
        if dmd is not None:
            states["dmd"] = {**flags("dmd", dmd), **self._gui_dmd_display_payload(dmd)}
        autofocus = getattr(nav, "autofocus", None)
        if autofocus is not None:
            states["autofocus"] = {**flags("autofocus", autofocus),
                                   "is_locked": getattr(autofocus, "last_known_locked", None)}
        return states

    def _gui_dmd_display_payload(self, dmd: Any) -> dict[str, Any]:
        """Identify the applied pattern and encode its preview only when it changes."""
        state = getattr(dmd, "last_display_state", None)
        if state is None:
            return {"last_pattern": self._last_dmd_pattern, "preview": self._last_dmd_preview}
        if state is not self._cached_dmd_display_state:
            if state is self._last_dmd_pattern_state:
                pattern = self._last_dmd_pattern
            elif not state.image.any():
                pattern = "empty"
            elif state.is_full_display:
                pattern = "full_dmd"
            else:
                pattern = None
            self._cached_dmd_display_payload = {
                "last_pattern": pattern,
                "is_full_display": bool(state.is_full_display),
                "preview": array_to_preview_payload(state.image.T, transport=IMAGE_TRANSPORT_SOCKET_TIFF),
            }
            self._cached_dmd_display_state = state
        return self._cached_dmd_display_payload

    def gui_initialise_controllers(self, cancelled=lambda: False, progress=lambda *_: None):
        """Try every independent controller and retain a result for each one."""
        from evomachine.initialisation import InitialisationResult, invalidate_device
        results = []
        entries = self._gui_controller_entries()
        for index, entry in enumerate(entries):
            controller = entry["controller"]
            name = getattr(controller, "name", type(controller).__name__)
            progress(index / max(1, len(entries)), name)
            if cancelled():
                results.append(InitialisationResult(name, "blocked", "Initialization cancelled"))
                continue
            try:
                healthy = controller.is_initialised() and controller.is_alive()
            except TimeoutError as error:
                logger.warning("Controller readiness query timed out before initialization: %s: %s", name, error)
                healthy = False
            except Exception:
                logger.exception("Controller readiness query failed before initialization: %s", name)
                healthy = False
            if not healthy:
                for source in self._gui_controller_sources():
                    if getattr(source, "peripheral_ctrl", None) is controller:
                        invalidate_device(source)
            try:
                if not healthy:
                    if (id(controller) in self._attempted_controllers
                            or getattr(controller, "initialisation_attempted", False)
                            or controller.is_initialised()):
                        controller.reinitialise(force=True)
                    else:
                        controller.initialise(force=True)
                    self._attempted_controllers.add(id(controller))
                results.append(InitialisationResult(name, "ready"))
            except Exception as error:
                if isinstance(error, TimeoutError):
                    logger.warning("Controller initialization timed out: %s: %s", name, error)
                else:
                    logger.exception("Controller initialization failed: %s", name)
                self._attempted_controllers.add(id(controller))
                controller.last_error = f"{type(error).__name__}: {error}"
                results.append(InitialisationResult(name, "failed", controller.last_error))
        return results

    def gui_device_readiness(self) -> dict[str, bool]:
        """Read lifecycle flags without I/O while a background operation owns hardware."""
        def ready(device):
            if device is None:
                return False
            sources = getattr(device, "led_sources", None)
            if sources is not None:
                return bool(sources) and all(ready(source) for source in sources)
            controller = getattr(device, "peripheral_ctrl", None)
            controller_ready = controller is None or (
                controller.is_initialised() and getattr(controller, "_is_alive", False))
            return bool(controller_ready and callable(getattr(device, "is_initialised", None))
                        and device.is_initialised())

        acq = getattr(self.automaton, "acq_mngr", None)
        nav = getattr(self.automaton, "focus_nav", None)
        devices = {
            "camera": getattr(acq, "camera", None),
            "stage": getattr(nav, "stage", None),
            "leds": getattr(acq, "led_manager", None),
            "filter_wheel": getattr(acq, "filter_wheel", None),
            "dmd": getattr(acq, "dmd", None),
            "autofocus": getattr(nav, "autofocus", None),
        }
        # Preserve support for lightweight facade clients exposing cached devices.
        for role, attr in {"camera": "_camera", "stage": "_stage", "leds": "_led_mngr",
                           "filter_wheel": "_filt_wheel", "dmd": "_dmd", "autofocus": "_autofocus"}.items():
            devices[role] = devices[role] or getattr(self.automaton, attr, None)
        result = {role: ready(device) for role, device in devices.items()}
        for source in getattr(devices["leds"], "led_sources", []):
            for led in source.get_available_leds():
                result[f"led:{led.name}"] = ready(source)
        return result

    def gui_operation_availability(self) -> dict[str, bool]:
        if not callable(getattr(self.automaton, "_iter_peripherals", None)):
            aggregate = bool(self.automaton.devices_is_initialised())
            return dict.fromkeys(("camera", "stage", "leds", "filter_wheel", "dmd",
                                  "autofocus", "acquisition", "software_focus", "strategy"), aggregate)
        ready = self.gui_device_readiness()
        # Acquisition metadata selects its LED/filter/DMD dependencies at request
        # time. Keep the dialog available when the camera itself is usable.
        return {**ready, "leds": any(value for key, value in ready.items() if key.startswith("led:")) or ready["leds"],
                "acquisition": ready["camera"],
                "software_focus": ready["camera"] and ready["stage"] and ready["leds"],
                "strategy": bool(self.automaton.devices_is_initialised())}

    def gui_shutdown_controllers(self) -> None:
        """Shutdown every peripheral controller used by configured devices."""
        errors: list[str] = []
        for entry in reversed(self._gui_controller_entries()):
            controller = entry["controller"]
            shutdown = getattr(controller, "shutdown", None)
            if not callable(shutdown):
                continue
            controller_name = getattr(controller, "name", type(controller).__name__)
            try:
                shutdown()
            except Exception as error:
                logger.exception(
                    "AutomatonGuiFacade: failed to shutdown controller %s.", controller_name
                )
                errors.append(f"{controller_name}: {type(error).__name__}: {error}")
        if errors:
            raise RuntimeError("Controller shutdown completed with errors: " + "; ".join(errors))

    def gui_mark_automaton_shutdown(self) -> None:
        """Set automaton shutdown events when normal shutdown cannot run safely."""
        for attr_name in (
            "_stop_strategy_event",
            "_start_strategy_event",
            "_stop_event",
            "_shutdown_event",
        ):
            event = getattr(self.automaton, attr_name, None)
            set_event = getattr(event, "set", None)
            if callable(set_event):
                set_event()

    def gui_stage_status_payload(self) -> dict[str, Any]:
        stage = self.gui_stage()
        bounds = stage.get_coordinate_bounds()
        lower_limit, upper_limit = bounds.as_limits()
        camera_fov_step_size = None
        try:
            camera_fov_step_size = float(self.gui_camera().fov_size())
        except RuntimeError:
            logger.debug("AutomatonGuiFacade: camera FoV size unavailable for stage status.")
        return {
            "is_initialised": bool(stage.is_initialised()),
            "is_alive": bool(stage.is_alive()),
            "fov_id": stage.get_fov_id(),
            "fov_step_size": stage.get_fov_step_size(),
            "camera_fov_step_size": camera_fov_step_size,
            "coordinate_bounds": {
                "low": gui_coordinate_to_payload(lower_limit),
                "high": gui_coordinate_to_payload(upper_limit),
            },
        }

    def gui_stage_coordinates_payload(self, query_hardware: bool) -> dict[str, Any]:
        coordinate = self.gui_stage().get_coordinates(query_hardware=query_hardware)
        return {
            "coordinate": gui_coordinate_to_payload(coordinate),
            "stage": self.gui_stage_status_payload(),
        }

    def gui_camera_status_payload(self) -> dict[str, Any]:
        camera = self.gui_camera()
        config = getattr(camera, "config", None)
        objective_config = getattr(config, "objective_config", None)
        readout_mode = getattr(camera, "readout_mode", None)
        return {
            "name": getattr(camera, "name", "Camera"),
            "is_initialised": bool(camera.is_initialised()),
            "is_alive": bool(camera.is_alive()),
            "exposure": camera.get_exposure(),
            "default_exposure": getattr(camera, "default_exposure_time", None),
            "readout_mode": getattr(readout_mode, "value", readout_mode),
            "image_shape": list(camera.image.shape),
            "dtype": str(camera.image.pxl_dtype),
            "sensor_pixel_size_um": getattr(config, "sensor_pixel_size_um", None),
            "objective": None
            if objective_config is None
            else {
                "na": getattr(objective_config, "na", None),
                "mag": getattr(objective_config, "mag", None),
                "descr": getattr(objective_config, "descr", None),
            },
        }

    def gui_filter_wheel_status_payload(self) -> dict[str, Any]:
        filter_wheel = self.gui_filter_wheel()
        current_filter = filter_wheel.get_filter_wheel()
        return {
            "name": getattr(filter_wheel, "name", "Filter Wheel"),
            "is_initialised": bool(filter_wheel.is_initialised()),
            "is_alive": bool(filter_wheel.is_alive()),
            "current_filter": {
                "name": getattr(current_filter, "name", str(current_filter)),
                "value": getattr(current_filter, "value", None),
            },
            "available_filters": [
                {"name": filter_type.name, "value": filter_type.value}
                for filter_type in filter_wheel.get_available_filters()
            ],
        }

    def gui_dmd_status_payload(self) -> dict[str, Any]:
        dmd = self.gui_dmd()
        display_state = getattr(dmd, "last_display_state", None)
        display_preview = (
            None
            if display_state is None
            else array_to_preview_payload(display_state.image.T)
        )
        calibration_filename = None
        if hasattr(dmd, "get_calibration_filename"):
            calibration_filename = dmd.get_calibration_filename()
        return {
            "name": getattr(dmd, "name", "DMD"),
            "is_initialised": bool(dmd.is_initialised()),
            "is_alive": bool(dmd.is_alive()),
            "is_full_display": bool(dmd.is_full_display()),
            "is_calibrated": bool(dmd.is_calibrated()),
            "width_height": list(getattr(dmd, "width_height_DMD", ())),
            "camera_width_height": list(getattr(dmd, "width_height_CAM", ())),
            "calibration_file": None if calibration_filename is None else str(calibration_filename),
            "calibration_files": self.gui_dmd_calibration_files_payload(
                current_file=calibration_filename
            ),
            **self._gui_dmd_display_payload(dmd),
            "preview": display_preview or self._last_dmd_preview,
            "custom_pattern": self._loaded_dmd_pattern,
        }

    @staticmethod
    def gui_dmd_calibration_files_payload(
        current_file: Path | str | None = None,
    ) -> list[dict[str, Any]]:
        current_path = Path(current_file) if current_file is not None else None
        candidates: list[Path] = []
        calibration_directories = (
            EVOMACHINE_DIR / "calibration_data" / "dmd",
            EVOMACHINE_DIR / "evomachine" / "calibration_data" / "dmd",
        )
        for calibration_directory in calibration_directories:
            if calibration_directory.exists():
                candidates.extend(calibration_directory.glob("*.pkl"))
        if current_path is not None and current_path.exists():
            candidates.append(current_path)

        seen: set[str] = set()
        files: list[dict[str, Any]] = []
        for path in sorted(candidates, key=lambda item: item.name):
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            files.append(
                {
                    "label": path.name,
                    "path": key,
                    "is_current": current_path is not None and path == current_path,
                }
            )
        return files

    def gui_autofocus_status_payload(self) -> dict[str, Any]:
        autofocus = self.gui_autofocus()
        status = autofocus.get_status()
        config = getattr(autofocus, "tiger_config", None)
        calibration_result = getattr(autofocus, "last_calibration_result", None)
        return {
            "name": getattr(autofocus, "name", "Autofocus"),
            "is_initialised": bool(autofocus.is_initialised()),
            "is_alive": bool(autofocus.is_alive()),
            "status": {
                "name": getattr(status, "name", str(status)),
                "value": getattr(status, "value", None),
            },
            "is_locked": bool(autofocus.is_locked()),
            "live_error": autofocus.get_error(),
            "config": self._gui_autofocus_config_payload(config),
            "calibration_result": None
            if calibration_result is None
            else {
                "success": bool(calibration_result.success),
                "measurements": dict(calibration_result.measurements),
                "failure_reason": calibration_result.failure_reason,
                "cancelled": bool(calibration_result.cancelled),
            },
        }

    @staticmethod
    def _gui_autofocus_config_payload(config: Any | None) -> dict[str, Any] | None:
        if config is None:
            return None
        return {
            key: getattr(config, key)
            for key in (
                "averaging",
                "led_intensity",
                "lock_range",
                "loop_gain",
                "update_rate",
                "objective_na",
                "min_snr",
                "min_error",
            )
            if hasattr(config, key)
        }

    def gui_software_focus_status_payload(self) -> dict[str, Any]:
        software_focus = self.gui_software_focus()
        config = getattr(software_focus, "config", None)
        payload = {
            "available": True,
            "config": None
            if config is None
            else software_payload(config),
            "last_result": self._last_software_focus_result,
            "has_latest_stack": self.focus_state.stack_snapshot() is not None,
            "camera_shape": list(software_focus.acquisition_manager.camera.image.shape),
        }
        if config is not None and config.selection[0].name == "REFERENCE_PROFILE":
            payload.update(reference_status(software_focus))
        return payload

    def gui_software_focus_result_payload(self, result: Any) -> dict[str, Any]:
        focus_status = getattr(result, "focus_status", None)
        curve_status = getattr(result, "curve_status", None)
        best_coordinate = getattr(result, "best_coordinate", None)
        previous_coordinate = getattr(result, "previous_coordinate", None)
        scans = tuple(getattr(result, "scans", ()))
        z_coordinates = scans[-1].z_coordinates if scans else None
        payload = {
            "focus_status": {
                "name": getattr(focus_status, "name", str(focus_status)),
                "value": getattr(focus_status, "value", None),
            },
            "curve_status": {
                "name": getattr(curve_status, "name", str(curve_status)),
                "value": getattr(curve_status, "value", None),
            },
            "best_coordinate": None
            if best_coordinate is None
            else gui_coordinate_to_payload(best_coordinate),
            "previous_coordinate": None
            if previous_coordinate is None
            else gui_coordinate_to_payload(previous_coordinate),
            "z_points": None
            if z_coordinates is None
            else int(getattr(z_coordinates, "size", len(z_coordinates))),
            "failure_reason": getattr(result, "failure_reason", None),
            "recovery_attempted": bool(getattr(result, "recovery_attempted", False)),
            "reference_reset": bool(getattr(result, "reference_reset", False)),
            "scan": None if not scans else {
                "z": scans[-1].z_coordinates.tolist(),
                "scores": scans[-1].focus_scores.tolist(),
                "selected_z": scans[-1].selected_z,
            },
        }
        self._last_software_focus_result = payload
        return payload

    def _gui_controller_entries(self) -> list[dict[str, Any]]:
        entries: dict[int, dict[str, Any]] = {}
        for source in self._gui_controller_sources():
            controller = getattr(source, "peripheral_ctrl", None)
            if not self._looks_like_controller(controller):
                continue
            entry = entries.setdefault(id(controller), {"controller": controller, "owners": []})
            owner_name = getattr(source, "name", type(source).__name__)
            if owner_name not in entry["owners"]:
                entry["owners"].append(owner_name)
        return list(entries.values())

    def _gui_controller_sources(self) -> list[Any]:
        roots: list[Any] = []
        iter_peripherals = getattr(self.automaton, "_iter_peripherals", None)
        if callable(iter_peripherals):
            try:
                roots.extend(iter_peripherals())
            except Exception:
                logger.exception(
                    "AutomatonGuiFacade: failed to iterate automaton peripherals for controller status."
                )
        acq_mngr = getattr(self.automaton, "acq_mngr", None)
        focus_nav = getattr(self.automaton, "focus_nav", None)
        proj_mngr = getattr(self.automaton, "proj_mngr", None)
        for container, attr_names in (
            (acq_mngr, ("camera", "stage", "led_manager", "filter_wheel", "dmd")),
            (focus_nav, ("stage", "autofocus")),
            (proj_mngr, ("camera", "dmd", "led_manager", "filter_wheel", "photodiode")),
            (
                self.automaton,
                (
                    "_camera",
                    "_stage",
                    "_led_mngr",
                    "_filt_wheel",
                    "_dmd",
                    "_autofocus",
                    "_photodiode",
                ),
            ),
        ):
            if container is None:
                continue
            for attr_name in attr_names:
                value = getattr(container, attr_name, None)
                if value is not None:
                    roots.append(value)

        sources: list[Any] = []
        seen_ids: set[int] = set()
        for root in roots:
            for source in self._gui_expand_controller_sources(root):
                if id(source) in seen_ids:
                    continue
                sources.append(source)
                seen_ids.add(id(source))
        return sources

    def _gui_expand_controller_sources(self, source: Any) -> list[Any]:
        sources = [source]
        led_sources = getattr(source, "led_sources", None)
        if isinstance(led_sources, list):
            sources.extend(led_sources)
        return sources

    @staticmethod
    def _looks_like_controller(value: Any) -> bool:
        return (
            value is not None
            and callable(getattr(value, "is_initialised", None))
            and callable(getattr(value, "is_alive", None))
        )

    def _gui_controller_entry_payload(self, controller: Any, owners: list[str]) -> dict[str, Any]:
        is_initialised, initialised_error = self._safe_bool_call(controller.is_initialised)
        is_alive, alive_error = self._safe_bool_call(controller.is_alive)
        return {
            "name": getattr(controller, "name", type(controller).__name__),
            "type": type(controller).__name__,
            "is_initialised": is_initialised,
            "is_alive": is_alive,
            "connected": bool(is_initialised and is_alive),
            "owners": owners,
            "error": initialised_error or alive_error or getattr(controller, "last_error", None),
            "warning": getattr(controller, "warning", None),
            "cleanup_error": getattr(controller, "cleanup_error", None),
        }

    @staticmethod
    def _safe_bool_call(method: Any) -> tuple[bool, str | None]:
        try:
            return bool(method()), None
        except Exception as error:
            return False, f"{type(error).__name__}: {error}"
