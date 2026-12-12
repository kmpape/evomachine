from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from dataclasses import replace

import numpy as np
from delta.utils import CroppingBox

from evomachine.acquisition import FrameAcquisitionSettings
from evomachine.config import CAM_WIDTH_HEIGHT, DMD_WIDTH_HEIGHT, get_logger, gui_log_handler
from evomachine.coordinates import Coordinate
from evomachine.filemanager import FileManager, FileNameField
from evomachine.frame import FrameMetaDataFactory
from evomachine.gui.image_payloads import (
    IMAGE_TRANSPORT_SOCKET_TIFF,
    array_to_preview_payload,
    create_image_transport_probe_payload,
    stack_to_preview_payload,
)
from evomachine.peripherals.autofocus import AutofocusCalibrationConfig
from evomachine.peripherals.dmd import DMD_BUILT_IN_PATTERNS, DmdCalibrationConfigFactory, DmdShapeConfig
from evomachine.strategy import NoStrategy, create_strategy_from_definition, list_strategy_definitions
from evomachine.types import FilterWheelType, LEDType
from evomachine.types import FovDirectionType
from evomachine.gui.protocol import GuiCommandType
from evomachine.navigation import FovConfig, FocusNavigatorConfig, FocusNavigatorFovRecord
from evomachine.softwarefocus import (
    MaximumFocusSelectionConfig, ReferenceFocusSelectionConfig, SCORING_CONFIG_TYPES,
    SoftwareFocusConfig,
)
from evomachine.types import FocusMode, FocusScoringType, FocusSelectionType
from evomachine.gui import focus as focus_handlers


GuiRequestHandler = Callable[[Any, dict[str, Any]], dict[str, Any]]
DMD_PATTERNS = DMD_BUILT_IN_PATTERNS
MAX_Z_STACK_PLANES = 10000
logger = get_logger(name=__name__)
GUI_CAMERA_FOV_DIRECTION_DELTAS = {
    FovDirectionType.UP: (0.0, -1.0),
    FovDirectionType.DOWN: (0.0, 1.0),
    FovDirectionType.LEFT: (1.0, 0.0),
    FovDirectionType.RIGHT: (-1.0, 0.0),
}


def gui_coordinate_to_payload(coordinate: Coordinate) -> dict[str, Any]:
    """Serialize an evomachine Coordinate for JSON transport."""
    return {
        "x": coordinate.x,
        "y": coordinate.y,
        "z": coordinate.z,
        "channel_id": coordinate.get_channel_id(),
    }


def gui_coordinate_from_payload(payload: dict[str, Any]) -> Coordinate:
    """Build a Coordinate from JSON payload fields."""
    return Coordinate(
        x=payload.get("x"),
        y=payload.get("y"),
        z=payload.get("z"),
        channel_id=int(payload.get("channel_id", 0)),
    )


def gui_recent_logs(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Return buffered application logs newer than the GUI's cursor."""
    del facade
    after_sequence = payload.get("after_sequence", 0)
    if not isinstance(after_sequence, int) or isinstance(after_sequence, bool):
        raise TypeError("after_sequence must be an integer.")
    records = gui_log_handler.records_after(after_sequence)
    return {
        "logs": {
            "records": list(records),
            "latest_sequence": gui_log_handler.latest_sequence,
        }
    }


def gui_led_type_from_payload(value: Any) -> LEDType:
    """Convert a JSON LED identifier to LEDType."""
    if isinstance(value, LEDType):
        return value
    if isinstance(value, str):
        try:
            return LEDType[value]
        except KeyError:
            return LEDType(value)
    return LEDType(value)


def gui_filter_wheel_type_from_payload(value: Any) -> FilterWheelType:
    """Convert a JSON filter-wheel identifier to FilterWheelType."""
    if isinstance(value, FilterWheelType):
        return value
    if isinstance(value, str):
        try:
            return FilterWheelType[value]
        except KeyError:
            return FilterWheelType(value)
    return FilterWheelType(value)


def gui_fov_direction_from_payload(value: Any) -> FovDirectionType:
    """Convert a JSON FoV movement direction to FovDirectionType."""
    if isinstance(value, FovDirectionType):
        return value
    if isinstance(value, str):
        try:
            return FovDirectionType[value.upper()]
        except KeyError:
            return FovDirectionType(value)
    return FovDirectionType(value)


def gui_camera_fov_move_coordinate(stage: Any, camera: Any, direction: FovDirectionType, multiplier: float) -> Coordinate:
    """Build the stage target coordinate for one camera FoV movement."""
    if direction not in GUI_CAMERA_FOV_DIRECTION_DELTAS:
        raise ValueError("Camera FoV movement only supports UP, DOWN, LEFT, and RIGHT.")
    if multiplier <= 0:
        raise ValueError(f"Camera FoV movement multiplier must be positive, received {multiplier}.")
    current = stage.get_coordinates(query_hardware=True)
    if current.x is None or current.y is None:
        raise RuntimeError("Camera FoV movement requires current X/Y stage coordinates.")
    step_size = float(camera.fov_size())
    x_delta, y_delta = GUI_CAMERA_FOV_DIRECTION_DELTAS[direction]
    return Coordinate(
        x=round(current.x + x_delta * step_size * multiplier, 3),
        y=round(current.y + y_delta * step_size * multiplier, 3),
        z=None,
        channel_id=current.get_channel_id(),
    )


def gui_autofocus_config_from_payload(payload: dict[str, Any]) -> AutofocusCalibrationConfig | None:
    """Build an optional Tiger autofocus config from GUI payload fields."""
    config_payload = payload.get("config")
    if config_payload is None:
        return None
    if not isinstance(config_payload, dict):
        raise TypeError("Autofocus config payload must be a dict.")

    from evomachine.bindings.asitiger.autofocus import TigerAutofocusConfig, TigerAutofocusConfigFactory

    preset = config_payload.get("preset")
    if preset == "oil":
        base_config = TigerAutofocusConfigFactory.default_oil_config()
    else:
        base_config = TigerAutofocusConfigFactory.default_config()
    values = dict(base_config.__dict__)
    for key in (
            "averaging",
            "led_intensity",
            "lock_range",
            "loop_gain",
            "update_rate",
            "objective_na",
            "min_snr",
            "min_error",
    ):
        if key not in config_payload:
            continue
        value = config_payload[key]
        if isinstance(value, str):
            value = TigerAutofocusConfig.get_attr_from_str(key, value)
        values[key] = value
    return TigerAutofocusConfig(**values)


def gui_frame_acquisition_settings_from_payload(payload: dict[str, Any]) -> FrameAcquisitionSettings:
    """Build frame acquisition settings from GUI payload booleans."""
    settings_payload = payload.get("settings", {})
    if settings_payload is None:
        settings_payload = {}
    if not isinstance(settings_payload, dict):
        raise TypeError("Acquisition settings payload must be a dict.")
    allowed_fields = {
        "save",
        "normalise",
        "illuminate_dmd",
        "clear_dmd_after",
        "restore_leds_after",
        "disable_leds_after",
    }
    unknown_fields = sorted(set(settings_payload) - allowed_fields)
    if unknown_fields:
        raise ValueError(f"Unknown acquisition setting(s): {', '.join(unknown_fields)}.")
    return FrameAcquisitionSettings(**{
        field_name: settings_payload[field_name]
        for field_name in allowed_fields
        if field_name in settings_payload
    })


def gui_bool_from_payload(payload: dict[str, Any], field_name: str, default: bool) -> bool:
    """Return one external payload boolean without truthiness coercion."""
    value = payload.get(field_name, default)
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be bool, received {type(value)}.")
    return value


def gui_acquisition_uses_current_main_controls(payload: dict[str, Any]) -> bool:
    """Return whether acquisition should leave main-control peripheral state alone."""
    return gui_bool_from_payload(payload, "use_current_main_controls", False)


def gui_acquisition_leds_from_payload(payload: dict[str, Any]) -> dict[LEDType, float] | None:
    """Build optional explicit acquisition LED settings from a GUI payload."""
    if gui_acquisition_uses_current_main_controls(payload):
        return None
    led_payload = payload.get("leds")
    if led_payload is None:
        return None
    if not isinstance(led_payload, dict):
        raise TypeError("Acquisition LEDs payload must be a dict.")
    return {
        gui_led_type_from_payload(led): float(brightness)
        for led, brightness in led_payload.items()
    }


def gui_acquisition_filter_wheel_from_payload(payload: dict[str, Any]) -> FilterWheelType | None:
    """Build an optional explicit acquisition filter-wheel setting."""
    if gui_acquisition_uses_current_main_controls(payload):
        return None
    filter_wheel = payload.get("filter_wheel")
    if filter_wheel is None:
        return None
    return gui_filter_wheel_type_from_payload(filter_wheel)


def gui_acquisition_dmd_pattern_from_payload(facade: Any, payload: dict[str, Any]) -> np.ndarray | None:
    """Build an optional explicit acquisition DMD pattern array."""
    if gui_acquisition_uses_current_main_controls(payload):
        return None
    pattern = payload.get("dmd_pattern")
    if pattern in (None, "full"):
        return None
    if pattern not in DMD_PATTERNS:
        raise ValueError(f"Unsupported acquisition DMD pattern {pattern!r}.")
    config_payload = {"config": payload.get("dmd_config", {})}
    return gui_dmd_pattern_array(
        dmd=facade.gui_dmd(),
        pattern=pattern,
        config=gui_dmd_shape_config_from_payload(config_payload),
    )


def gui_frame_metadata_from_payload(facade: Any, payload: dict[str, Any]) -> Any:
    """Build frame metadata from optional GUI acquisition config fields."""
    return FrameMetaDataFactory.default(
        leds=gui_acquisition_leds_from_payload(payload),
        filter_wheel=gui_acquisition_filter_wheel_from_payload(payload),
        exposure=payload.get("exposure"),
        dmd_pattern=gui_acquisition_dmd_pattern_from_payload(facade, payload),
    )


def gui_dmd_shape_config_from_payload(payload: dict[str, Any]) -> DmdShapeConfig:
    """Build DMD built-in shape configuration from GUI payload fields."""
    config_payload = payload.get("config", {})
    if config_payload is None:
        config_payload = {}
    if not isinstance(config_payload, dict):
        raise TypeError("DMD pattern config payload must be a dict.")
    return DmdShapeConfig().update_from_mapping(config_payload)


def gui_z_coordinates_from_payload(payload: dict[str, Any]) -> list[Coordinate]:
    """Build an inclusive list of relative Z deltas from the GUI fields."""
    start_z = float(payload["start_z"])
    end_z = float(payload["end_z"])
    step_z = abs(float(payload["step_z"]))
    if step_z <= 0:
        raise ValueError("Z-stack step must be greater than zero.")
    direction = 1.0 if end_z >= start_z else -1.0
    signed_step = step_z * direction
    z_values: list[float] = []
    current_z = start_z
    while not (
        (direction > 0 and current_z > end_z)
        or (direction < 0 and current_z < end_z)
    ):
        if len(z_values) >= MAX_Z_STACK_PLANES:
            raise ValueError(f"Z-stack cannot exceed {MAX_Z_STACK_PLANES} planes.")
        z_values.append(current_z)
        current_z += signed_step
    if not z_values or not np.isclose(z_values[-1], end_z):
        if len(z_values) >= MAX_Z_STACK_PLANES:
            raise ValueError(f"Z-stack cannot exceed {MAX_Z_STACK_PLANES} planes.")
        z_values.append(end_z)
    return [Coordinate(None, None, z) for z in z_values]


def gui_fovs_from_payload(payload: dict[str, Any]) -> dict[int, Coordinate]:
    """Build an FoV coordinate map from GUI table rows."""
    fov_rows = payload.get("fovs")
    if not isinstance(fov_rows, list) or not fov_rows:
        raise ValueError("FoV initialisation requires at least one FoV row.")
    fovs: dict[int, Coordinate] = {}
    for row in fov_rows:
        if not isinstance(row, dict):
            raise TypeError("Every FoV row must be a dict.")
        fov_id = int(row["fov_id"])
        if fov_id in fovs:
            raise ValueError(f"Duplicate FoV ID {fov_id}.")
        fovs[fov_id] = Coordinate(
            x=None if row.get("x") is None else float(row.get("x")),
            y=None if row.get("y") is None else float(row.get("y")),
            z=None if row.get("z") is None else float(row.get("z")),
            channel_id=int(row.get("channel_id", 0)),
        )
    return fovs


def gui_software_focus_config_from_payload(
        facade: Any,
        payload: dict[str, Any] | None,
        *, manual: bool = False,
) -> SoftwareFocusConfig | None:
    """Apply GUI scan overrides to the backend's complete software-focus config."""
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise TypeError("Software-focus config payload must be a dict.")
    base = (facade.gui_software_focus() if manual else facade.gui_strategy_software_focus()).default_config
    updates: dict[str, Any] = {}
    scoring_name = payload.get("scoring_type")
    if scoring_name is not None:
        try:
            scoring_type = FocusScoringType[scoring_name]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Unknown software-focus scoring type {scoring_name!r}.") from error
        scoring_values = payload.get("scoring_config", {})
        updates["scoring"] = (scoring_type, SCORING_CONFIG_TYPES[scoring_type](**scoring_values))
    selection_name = payload.get("selection_type")
    if selection_name is not None:
        try:
            selection_type = FocusSelectionType[selection_name]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Unknown focus selection type {selection_name!r}.") from error
        selection_values = dict(payload.get("selection_config", {}))
        if selection_type is FocusSelectionType.MAXIMUM:
            selection_config = MaximumFocusSelectionConfig(**selection_values)
        else:
            for key in ("sample_offsets", "recovery_offsets"):
                if key in selection_values:
                    selection_values[key] = tuple(selection_values[key])
            selection_config = ReferenceFocusSelectionConfig(**selection_values)
        updates["selection"] = (selection_type, selection_config)
    elif "rel_range" in payload or "step_size" in payload:
        current = base.selection[1]
        if not isinstance(current, MaximumFocusSelectionConfig):
            current = MaximumFocusSelectionConfig()
        updates["selection"] = (
            FocusSelectionType.MAXIMUM,
            replace(
                current,
                rel_range=float(payload.get("rel_range", current.rel_range)),
                step_size=float(payload.get("step_size", current.step_size)),
            ),
        )
    if "focus_frames" in payload:
        updates["focus_frames"] = tuple(
            focus_handlers.frame_from_payload(frame, base.focus_frames[0])
            for frame in payload["focus_frames"]
        )
    if "acquisition_settings" in payload:
        updates["acquisition_settings"] = FrameAcquisitionSettings(**payload["acquisition_settings"])
    if "cropping_boxes" in payload:
        updates["cropping_boxes"] = tuple(
            CroppingBox(
                xtl=int(box["x_left"]), ytl=int(box["y_top"]),
                xbr=int(box["x_right"]), ybr=int(box["y_bottom"]),
            )
            for box in payload["cropping_boxes"]
        )
    return replace(base, **updates)


def _standard_focus_config(facade, payload, base=None):
    if not isinstance(payload, dict):
        raise TypeError("Focus navigation config payload must be a dict.")
    base = base or FocusNavigatorConfig(use_autofocus=True)
    bool_fields = ("use_autofocus", "refocus", "refocus_using_software_focus",
                   "refocus_on_all_fovs", "toggle_autofocus_on_channel_change",
                   "initialise_from_first_fov_z")
    values = {key: gui_bool_from_payload(payload, key, getattr(base, key)) for key in bool_fields}
    values.update(max_refocus_trials=int(payload.get("max_refocus_trials", base.max_refocus_trials)),
                  out_of_focus_wait_s=float(payload.get("out_of_focus_wait_s", base.out_of_focus_wait_s)),
                  out_of_focus_poll_interval_s=float(payload.get(
                      "out_of_focus_poll_interval_s", base.out_of_focus_poll_interval_s)),
                  post_autofocus_wait_s=float(payload.get("post_autofocus_wait_s", base.post_autofocus_wait_s)),
                  post_move_wait_s=float(payload.get("post_move_wait_s", base.post_move_wait_s)))
    values["default_fov_config"] = gui_fov_config_from_payload(
        facade, payload.get("default_fov_config"), base=base.default_fov_config)
    values["autofocus_initialise_config"] = (
        gui_autofocus_config_from_payload({"config": payload["autofocus"]})
        if payload.get("autofocus") is not None else base.autofocus_initialise_config)
    return FocusNavigatorConfig(**values)


def gui_fov_config_from_payload(facade, payload, *, base=None, standard=None):
    base = base or FovConfig()
    if payload is None:
        return base
    if not isinstance(payload, dict):
        raise TypeError("FoV focus config payload must be a dict.")
    from dataclasses import replace
    if "override_settings" in payload and not isinstance(payload["override_settings"], bool):
        raise ValueError("override_settings must be boolean.")
    mode_name = payload.get("focus_mode", "INHERIT")
    try:
        mode = None if mode_name == "INHERIT" else FocusMode[mode_name]
    except (KeyError, TypeError) as error:
        raise ValueError("Unknown FoV focus mode.") from error
    if payload.get("override_settings") is False:
        return replace(base, focus_mode=mode)
    flags = payload.get("default_fov_config", payload)
    keys = ("lock_autofocus_during_arrival_move", "lock_autofocus_on_fov",
            "lock_autofocus_during_departure_move", "run_software_focus_on_arrival")
    values = {key: gui_bool_from_payload(flags, key, getattr(base, key)) for key in keys}
    values["focus_mode"] = mode
    values["software_focus_config"] = gui_software_focus_config_from_payload(
        facade, payload.get("software_focus"))
    if payload.get("autofocus") is not None:
        values["autofocus_initialise_config"] = gui_autofocus_config_from_payload(
            {"config": payload["autofocus"]})
    if "override_settings" in payload:
        values["navigator_config"] = _standard_focus_config(facade, payload, standard)
        if payload.get("reference_profile") is not None:
            software = values.get("software_focus_config") or facade.gui_strategy_software_focus().config
            current_reference = (
                software.selection[1]
                if software.selection[0] is FocusSelectionType.REFERENCE_PROFILE
                else ReferenceFocusSelectionConfig()
            )
            reference = focus_handlers.reference_from_payload(payload["reference_profile"], current_reference)
            values["software_focus_config"] = replace(
                software,
                selection=(FocusSelectionType.REFERENCE_PROFILE, reference),
            )
    return FovConfig(**values)


def gui_focus_navigator_config_from_payload(facade, payload):
    from dataclasses import replace
    config_payload = payload.get("focus_config")
    standard = _standard_focus_config(facade, config_payload) if config_payload is not None else None
    rows = payload.get("fovs", [])
    fov_configs = {
        int(row["fov_id"]): gui_fov_config_from_payload(
            facade, row["focus_config"], base=standard.default_fov_config if standard else None,
            standard=standard)
        for row in rows if isinstance(row, dict) and row.get("focus_config") is not None}
    if standard is None:
        return None, fov_configs or None
    try:
        mode = FocusMode[config_payload.get("focus_mode", "STANDARD")]
    except (KeyError, TypeError) as error:
        raise ValueError("Unknown global focus mode.") from error
    software = gui_software_focus_config_from_payload(facade, config_payload.get("software_focus"))
    if software is not None:
        facade.gui_strategy_software_focus().update_config(software)
    if config_payload.get("reference_profile") is not None:
        focus = facade.gui_strategy_software_focus()
        current_reference = (
            focus.config.selection[1]
            if focus.config.selection[0] is FocusSelectionType.REFERENCE_PROFILE
            else ReferenceFocusSelectionConfig()
        )
        reference = focus_handlers.reference_from_payload(
            config_payload["reference_profile"], current_reference
        )
        focus.update_config(replace(
            focus.config,
            selection=(FocusSelectionType.REFERENCE_PROFILE, reference),
        ))
    facade.automaton.focus_nav.standard_config = standard
    return replace(standard, focus_mode=mode,
                   use_autofocus=False if mode == FocusMode.REFERENCE_PROFILE else standard.use_autofocus), fov_configs or None


def gui_focus_navigation_result_payload(
        facade: Any,
        record: FocusNavigatorFovRecord,
) -> dict[str, Any]:
    """Serialize a FocusNavigator preflight movement result."""
    return {
        "fov_id": record.fov_id,
        "is_locked": record.is_locked,
        "refocusing": record.refocusing,
        "software_focus_status": record.software_focus_status.name,
        "skipped": record.skipped,
        "skip_reason": record.skip_reason,
        "coordinate": gui_coordinate_to_payload(
            facade.gui_stage().get_coordinates(query_hardware=True)
        ),
    }


def gui_strategy_notes(command_names: list[str]) -> list[str]:
    """Create user-facing notes for strategies with extra setup needs."""
    notes = []
    if "PROJECT_ROI" in command_names:
        notes.append("Requires ROI/DeLTA outputs before DMD projection can run.")
        notes.append("Uses the DMD ROI projection mode; this still needs GUI validation.")
    return notes


def gui_frame_payload(
        frame: Any,
        *,
        kind: str,
        z_positions: list[float] | None = None,
        image_transport: str | None = None,
) -> dict[str, Any]:
    """Serialize an acquired Frame preview for GUI display/status panels."""
    image = frame.array[-1]
    saved_paths = getattr(frame, "saved_paths", None) or []
    payload: dict[str, Any] = {
        "kind": kind,
        "image_shape": list(image.shape),
        "stack_shape": list(frame.array.shape),
        "dtype": str(image.dtype),
        "fov_id": frame.fov_id,
        "planes": int(frame.array.shape[0]),
        "saved_paths": [None if path is None else str(path) for path in saved_paths],
    }
    if payload["planes"] > 1:
        payload["stack_preview"] = stack_to_preview_payload(frame.array, transport=image_transport)
    else:
        payload["preview"] = array_to_preview_payload(image, transport=image_transport)
    if z_positions is not None:
        payload["z_positions"] = list(z_positions)
    return payload


def gui_loaded_image_payload(
        image: np.ndarray,
        *,
        filename: Path,
        image_transport: str | None = None,
) -> dict[str, Any]:
    """Serialize an image loaded from disk for GUI display/status panels."""
    loaded = np.asarray(image)
    payload: dict[str, Any] = {
        "source": "file",
        "loaded_path": str(filename),
        "dtype": str(loaded.dtype),
        "saved_paths": [str(filename)],
    }
    if loaded.ndim == 2 or (loaded.ndim == 3 and loaded.shape[-1] in {3, 4}):
        payload.update({
            "kind": "loaded_frame",
            "image_shape": list(loaded.shape),
            "stack_shape": [1, *loaded.shape],
            "planes": 1,
            "preview": array_to_preview_payload(loaded, transport=image_transport),
        })
        return payload
    payload.update({
        "kind": "loaded_z_stack",
        "image_shape": list(loaded[-1].shape),
        "stack_shape": list(loaded.shape),
        "planes": int(loaded.shape[0]),
        "stack_preview": stack_to_preview_payload(loaded, transport=image_transport),
    })
    return payload


def gui_acquisition_file_manager(facade: Any) -> FileManager:
    """Return the file manager used by the GUI acquisition manager."""
    acq_mngr = facade.gui_acquisition_manager()
    file_manager = getattr(acq_mngr, "file_manager", None)
    if file_manager is None:
        raise RuntimeError("GUI acquisition file request ignored because no file manager is configured.")
    return file_manager


def gui_acquisition_file_path(facade: Any, filename: str) -> Path:
    """Resolve a GUI-selected acquisition filename."""
    path = Path(filename)
    if path.is_absolute():
        return path
    file_manager = gui_acquisition_file_manager(facade)
    return file_manager.config.directory / path


def gui_acquisition_file_payload(path: Path) -> dict[str, Any]:
    """Serialize one loadable acquisition file for a GUI dropdown."""
    stat = path.stat()
    return {
        "label": path.name,
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_time": stat.st_mtime,
    }


def gui_led_state_to_payload(state: Any) -> dict[str, Any]:
    """Serialize a LedState-like object."""
    led_type = getattr(state, "led_type")
    return {
        "led": led_type.name if isinstance(led_type, LEDType) else str(led_type),
        "brightness": getattr(state, "brightness"),
        "is_on": getattr(state, "is_on"),
        "stop_time": getattr(state, "stop_time"),
    }


def gui_led_manager_status_payload(facade: Any) -> dict[str, Any]:
    """Serialize the available LEDs and each channel's current state."""
    led_manager = facade.gui_led_manager()
    available_leds = list(led_manager.get_available_leds())
    return {
        "leds": [led_type.name for led_type in available_leds],
        "led_states": [
            gui_led_state_to_payload(led_manager.get_led_state(led_type))
            for led_type in available_leds
        ],
    }


def gui_require_devices_initialised(facade: Any, control_name: str, payload: dict | None = None) -> None:
    """Reject hardware commands before the automaton has initialised devices."""
    key = {"LED": "leds", "DMD": "dmd", "filter wheel": "filter_wheel",
           "software focus": "software_focus"}.get(control_name, control_name)
    if control_name == "LED" and payload and "led" in payload:
        led = gui_led_type_from_payload(payload["led"])
        readiness = facade.gui_device_readiness()
        if f"led:{led.name}" in readiness:
            if not readiness[f"led:{led.name}"]:
                raise RuntimeError(f"Initialise devices before using {led.name} controls.")
            return
    availability = facade.gui_operation_availability()
    # Compatibility for clients with no discoverable per-device graph.
    if not availability.get(key, False):
        raise RuntimeError(f"Initialise devices before using {control_name} controls.")


def gui_ping(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    controllers = facade.gui_controller_status_payload()
    return {"status": "ok", **facade.gui_status_payload(), **controllers}


def gui_image_transport_probe(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        probe = create_image_transport_probe_payload()
    except Exception as error:
        probe = {"mode": IMAGE_TRANSPORT_SOCKET_TIFF, "error": f"{type(error).__name__}: {error}"}
    return {"image_transport_probe": probe}


def gui_initialise_devices(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    if facade.gui_strategy_active():
        raise RuntimeError("Stop the strategy before initialising devices.")
    # Capture a safe baseline before the worker owns the connections.
    facade.gui_controller_status_payload()

    def run(cancel, report):
        controller_results = facade.gui_initialise_controllers(
            cancel.is_set, lambda fraction, name: report(fraction / 2, name))
        facade._initialisation_results = controller_results
        if callable(getattr(facade.automaton, "_iter_peripherals", None)):
            device_results = facade.automaton.initialise_devices(
                cancelled=cancel.is_set,
                progress=lambda fraction, name: report(0.5 + fraction / 2, name))
        else:
            facade.automaton.initialise_devices()
            device_results = []
        facade._initialisation_results = controller_results + device_results
        failures = [item for item in facade._initialisation_results if item.state != "ready"]
        message = "Initialization incomplete" if failures else "Devices initialised. Hardware controls are ready."
        logger.info("%s: %d ready, %d failed/blocked", message,
                    len(facade._initialisation_results) - len(failures), len(failures))
        result = gui_initialisation_readback(facade, {})
        result["initialisation_message"] = message
        # Refresh while still holding exclusive hardware ownership.
        result["controllers"] = [facade._gui_controller_entry_payload(
            controller=entry["controller"], owners=entry["owners"])
            for entry in facade._gui_controller_entries()]
        facade._controller_snapshot = {"controllers": result["controllers"]}
        return result

    return {"operation": facade.gui_operations.start("initialisation", run), **facade.gui_status_payload()}


def gui_initialisation_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    operation = facade.gui_operations.status("initialisation")
    result = operation.get("result") if operation else None
    return {**(result or {}), **facade.gui_status_payload(),
            **facade.gui_controller_status_payload(), "operation": operation}


def gui_initialisation_readback(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    acq_mngr = getattr(facade.automaton, "acq_mngr", None)
    dmd = getattr(acq_mngr, "dmd", None)
    synchronise_display_state = getattr(dmd, "synchronise_display_state", None)
    if callable(synchronise_display_state):
        try:
            synchronise_display_state()
        except TimeoutError as error:
            logger.warning("GUI initialisation: DMD display-state readback timed out: %s", error)
        except Exception:
            logger.exception("GUI initialisation: DMD display-state readback failed.")
    response = {**facade.gui_status_payload(), **facade.gui_controller_status_payload()}
    warnings: list[str] = []

    def add_status(name: str, loader: Callable[[], dict[str, Any]]) -> None:
        role = {"LEDs": "leds", "filter wheel": "filter_wheel", "DMD": "dmd",
                "software focus": "software_focus"}.get(name, name)
        if not facade.gui_operation_availability().get(role, False):
            return
        try:
            response.update(loader())
        except Exception as error:
            message = f"{name}: {type(error).__name__}: {error}"
            warnings.append(message)
            if isinstance(error, TimeoutError):
                logger.warning("GUI initialisation: %s status readback timed out: %s", name, error)
            else:
                logger.exception("GUI initialisation: %s status readback failed.", name)

    focus_nav = getattr(facade.automaton, "focus_nav", None)
    if getattr(focus_nav, "stage", None) is not None:
        add_status("stage", lambda: facade.gui_stage_coordinates_payload(query_hardware=False))
    if getattr(acq_mngr, "camera", None) is not None:
        add_status("camera", lambda: {"camera": facade.gui_camera_status_payload()})
    if getattr(acq_mngr, "led_manager", None) is not None:
        add_status("LEDs", lambda: gui_led_manager_status_payload(facade))
    filter_wheel = getattr(acq_mngr, "filter_wheel", None)
    if filter_wheel is None:
        filter_wheel = getattr(facade.automaton, "_filt_wheel", None)
    if filter_wheel is not None:
        add_status("filter wheel", lambda: {"filter_wheel": facade.gui_filter_wheel_status_payload()})
    if dmd is not None:
        add_status("DMD", lambda: {"dmd": facade.gui_dmd_status_payload()})
    if getattr(focus_nav, "autofocus", None) is not None:
        add_status("autofocus", lambda: {"autofocus": facade.gui_autofocus_status_payload()})
    if getattr(focus_nav, "software_focus", None) is not None:
        add_status(
            "software focus",
            lambda: {"software_focus": facade.gui_software_focus_status_payload()},
        )
    if warnings:
        response["initialisation_warnings"] = warnings
    return response


def gui_stop(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    active_operation = facade.gui_operations.active()
    if active_operation is not None:
        facade.gui_operations.cancel_active()
        if active_operation["kind"] == "initialisation":
            if not facade.gui_operations.wait_for_completion("initialisation", timeout=5.0):
                raise RuntimeError("Initialization is stopping; wait for the current connection attempt.")
        if active_operation["kind"] == "autofocus_calibration":
            facade.gui_autofocus().mark_calibration_cancelled()
    facade.automaton.stop()
    response = facade.gui_status_payload()
    if active_operation is not None:
        response["operation"] = facade.gui_operations.status(active_operation["kind"])
    return response


def gui_shutdown(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    active_operation = facade.gui_operations.active()
    if active_operation is not None:
        facade.gui_operations.cancel_active()
        if active_operation["kind"] == "initialisation":
            if not facade.gui_operations.wait_for_completion("initialisation", timeout=5.0):
                raise RuntimeError("Initialization is stopping; wait for the current connection attempt.")
        if active_operation["kind"] == "autofocus_calibration":
            facade.gui_autofocus().mark_calibration_cancelled()
        try:
            facade.automaton.stop()
        except Exception as error:
            errors.append(f"operation halt: {type(error).__name__}: {error}")
        if not facade.gui_operations.wait_for_completion(active_operation["kind"], timeout=5.0):
            errors.append(
                f"operation {active_operation['kind']} did not stop within 5 seconds"
            )
    generation_operation = facade.strategy_generation.active()
    if generation_operation is not None:
        facade.strategy_generation.cancel_active()
        if not facade.strategy_generation.wait_for_completion(
                generation_operation["kind"],
                timeout=5.0,
        ):
            errors.append("strategy generation did not stop within 5 seconds")
    try:
        facade.automaton.shutdown()
    except Exception as error:
        errors.append(f"automaton: {type(error).__name__}: {error}")
        facade.gui_mark_automaton_shutdown()
    try:
        facade.gui_shutdown_controllers()
    except Exception as error:
        errors.append(f"controllers: {type(error).__name__}: {error}")
    if errors:
        raise RuntimeError("GUI shutdown completed with errors: " + "; ".join(errors))
    return {**facade.gui_status_payload(), **facade.gui_controller_status_payload()}


def gui_controller_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return facade.gui_controller_status_payload()


def gui_controller_cached_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return facade.gui_controller_cached_status_payload()


def gui_fov_initialise(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    fovs = gui_fovs_from_payload(payload)
    focus_config, fov_configs = gui_focus_navigator_config_from_payload(facade, payload)
    facade.gui_initialise_controllers()
    initialise_kwargs: dict[str, Any] = dict(
        fovs=fovs,
        use_autofocus=(
            focus_config.use_autofocus
            if focus_config is not None
            else gui_bool_from_payload(payload, "use_autofocus", False)
        ),
    )
    if focus_config is not None:
        initialise_kwargs["focus_config"] = focus_config
    if fov_configs is not None:
        initialise_kwargs["fov_configs"] = fov_configs
    facade.automaton.initialise(**initialise_kwargs)
    return {
        **facade.gui_status_payload(),
        "fovs": facade.gui_fov_status_payload(),
        "strategy": facade.gui_strategy_status_payload(),
        **facade.gui_controller_status_payload(),
    }


def gui_fov_move(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Run the exact registered-FoV focus workflow as a preflight operation."""
    gui_require_devices_initialised(facade, "stage")
    fov_id = int(payload["fov_id"])

    def run(cancel_event, report):
        report(0.0, f"Moving to FoV {fov_id} and applying its focus policy.")
        record = facade.automaton.focus_nav.move(
            fov_id=fov_id,
            manage_focus=True,
            stop_event=cancel_event,
        )
        return {
            "focus_navigation": gui_focus_navigation_result_payload(facade, record),
            "coordinate": gui_coordinate_to_payload(
                facade.gui_stage().get_coordinates(query_hardware=True)
            ),
        }

    return {"operation": facade.gui_operations.start("focus_navigation", run)}


def gui_fov_movement_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "focus_navigation"),
            "strategy_focus": facade.focus_state.strategy_status()}


def gui_stage_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    return {"stage": facade.gui_stage_status_payload()}


def gui_stage_get_coordinates(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    return facade.gui_stage_coordinates_payload(
        query_hardware=gui_bool_from_payload(payload, "query_hardware", True)
    )


def _start_stage_movement(facade: Any, target: Coordinate) -> dict[str, Any]:
    def run(cancel_event, report):
        report(0.0, "Moving stage.")
        if cancel_event.is_set():
            return None
        facade.gui_stage().move(target=target, block=True)
        if cancel_event.is_set():
            return None
        return facade.gui_stage_coordinates_payload(query_hardware=True)

    return {"operation": facade.gui_operations.start("stage_movement", run)}


def gui_stage_move_absolute(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    target = gui_coordinate_from_payload(payload)
    gui_bool_from_payload(payload, "block", True)
    return _start_stage_movement(facade, target)


def gui_stage_move_relative(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    current = facade.gui_stage().get_coordinates(query_hardware=True)
    target = Coordinate(
        x=None if payload.get("dx") is None else current.x + payload.get("dx"),
        y=None if payload.get("dy") is None else current.y + payload.get("dy"),
        z=None if payload.get("dz") is None else current.z + payload.get("dz"),
    )
    gui_bool_from_payload(payload, "block", True)
    return _start_stage_movement(facade, target)


def gui_stage_move_fov(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    direction = gui_fov_direction_from_payload(payload["direction"])
    multiplier = float(payload.get("multiplier", 1.0))
    stage = facade.gui_stage()
    camera = facade.gui_camera()
    target = gui_camera_fov_move_coordinate(stage=stage, camera=camera, direction=direction, multiplier=multiplier)
    gui_bool_from_payload(payload, "block", True)
    return _start_stage_movement(facade, target)


def gui_stage_zero_coordinates(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Set the current position to XYZ zero without moving the stage."""
    gui_require_devices_initialised(facade, "stage")
    facade.gui_stage().zero_coordinates()
    return facade.gui_stage_coordinates_payload(query_hardware=False)


def gui_stage_stop(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    operation = facade.gui_operations.status("stage_movement")
    if operation is not None and operation["state"] == "running":
        facade.gui_operations.cancel("stage_movement")
    facade.gui_stage().stop()
    response = {"stage": facade.gui_stage_status_payload()}
    if operation is not None:
        response["operation"] = facade.gui_operations.status("stage_movement")
    return response


def gui_stage_movement_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "stage_movement")}


def gui_stage_return_origin(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "stage")
    return _start_stage_movement(facade, Coordinate(0, 0, 0))


def gui_camera_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "camera")
    return {"camera": facade.gui_camera_status_payload()}


def gui_camera_set_exposure(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "camera")
    facade.gui_camera().set_exposure(exposure_time=payload["exposure"])
    return {"camera": facade.gui_camera_status_payload()}


def gui_virtual_image_source_payload(camera: Any) -> dict[str, Any]:
    """
    Serialize the active source configuration for a virtual camera.

    Parameters
    ----------
    camera
        Candidate camera that must be a VirtualCamera.

    Returns
    -------
    dict[str, Any]
        Source mode, folder, glob, validated files, skipped files, and next file.
    """
    from evomachine.bindings.virtual.camera import VirtualCamera

    if not isinstance(camera, VirtualCamera):
        raise RuntimeError("Virtual image sources are available only for a virtual camera.")
    status = camera.image_source_status()
    return {
        "supported": True,
        "mode": status.mode.value,
        "directory": None if status.directory is None else str(status.directory),
        "filename_glob": status.filename_glob,
        "usable_count": len(status.usable_files),
        "usable_files": [str(path) for path in status.usable_files],
        "skipped_count": len(status.skipped_files),
        "skipped_files": [
            {"filename": str(path), "reason": reason}
            for path, reason in status.skipped_files
        ],
        "next_filename": None if status.next_filename is None else str(status.next_filename),
    }


def gui_virtual_image_source_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Return virtual image-source support and current state.

    Parameters
    ----------
    facade
        GUI facade providing the active camera.
    payload
        Unused request payload.

    Returns
    -------
    dict[str, Any]
        Supported source state, or a payload marking non-virtual cameras unsupported.
    """
    from evomachine.bindings.virtual.camera import VirtualCamera

    del payload
    camera = facade.gui_camera()
    if not isinstance(camera, VirtualCamera):
        return {"virtual_image_source": {"supported": False}}
    return {"virtual_image_source": gui_virtual_image_source_payload(camera)}


def gui_virtual_image_source_set(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Validate and apply a virtual-camera image source.

    Parameters
    ----------
    facade
        GUI facade providing the active camera.
    payload
        Source mode, optional directory, and filename glob.

    Returns
    -------
    dict[str, Any]
        Payload containing the authoritative active source.
    """
    from evomachine.bindings.virtual.camera import (
        VirtualCamera,
        VirtualImageSource,
        VirtualImageSourceMode,
    )

    camera = facade.gui_camera()
    if not isinstance(camera, VirtualCamera):
        raise RuntimeError("Virtual image sources are available only for a virtual camera.")
    try:
        mode = VirtualImageSourceMode(payload.get("mode"))
    except (TypeError, ValueError) as error:
        raise ValueError("Virtual image source mode must be 'random' or 'folder'.") from error
    filename_glob = payload.get("filename_glob", "*.tiff")
    source = (
        VirtualImageSource.from_folder(
            directory=payload.get("directory"),
            filename_glob=filename_glob,
        )
        if mode is VirtualImageSourceMode.FOLDER
        else VirtualImageSource(mode=mode, filename_glob=filename_glob)
    )
    camera.configure_image_source(source=source)
    return {"virtual_image_source": gui_virtual_image_source_payload(camera)}


def gui_acquisition_files_payload(
        file_manager: FileManager,
        directory: Path | str | None = None,
) -> dict[str, Any]:
    """List TIFF files in a local loading directory without changing the save destination."""
    loading_directory = file_manager.config.directory if directory is None else Path(directory).expanduser()
    if not loading_directory.is_dir():
        raise FileNotFoundError(f"Acquisition loading directory does not exist: {loading_directory}.")
    paths: dict[Path, None] = {}
    for pattern in ("*.tiff", "*.tif"):
        for path in FileManager.list_filenames(directory=loading_directory, filename_pattern=pattern):
            paths[path] = None
    files = sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True)
    return {
        **gui_output_configuration_payload(file_manager=file_manager),
        "loading_directory": str(loading_directory),
        "acquisition_files": [gui_acquisition_file_payload(path) for path in files],
    }


def gui_output_configuration_payload(file_manager: FileManager) -> dict[str, Any]:
    """
    Serialize the active output directory and filename-pattern configuration.

    Parameters
    ----------
    file_manager
        FileManager whose active configuration should be exposed to the GUI.

    Returns
    -------
    dict[str, Any]
        Output directory, filename pattern, and allowed substitution fields.
    """
    return {
        "acquisition_directory": str(file_manager.config.directory),
        "filename_pattern": file_manager.config.filename_pattern,
        "filename_pattern_fields": [field.value for field in FileNameField],
    }


def gui_acquisition_list_files(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return gui_acquisition_files_payload(
        gui_acquisition_file_manager(facade),
        directory=payload.get("directory"),
    )


def gui_acquisition_set_directory(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Select the existing local directory used for saved acquisitions."""
    file_manager = gui_acquisition_file_manager(facade)
    file_manager.set_output_directory(payload.get("directory"))
    return gui_output_configuration_payload(file_manager=file_manager)


def gui_acquisition_set_filename_pattern(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """
    Validate and select the filename pattern used for subsequent saved frames.

    Parameters
    ----------
    facade
        GUI facade providing access to the shared acquisition FileManager.
    payload
        Request payload containing the candidate ``filename_pattern`` string.

    Returns
    -------
    dict[str, Any]
        Authoritative output configuration after the update.
    """
    file_manager = gui_acquisition_file_manager(facade)
    file_manager.update_config(filename_pattern=payload.get("filename_pattern"))
    return gui_output_configuration_payload(file_manager=file_manager)


def gui_acquisition_load_frame(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    filename = payload.get("filename")
    if not isinstance(filename, str) or not filename:
        raise ValueError("Acquisition image filename must be a non-empty string.")
    path = gui_acquisition_file_path(facade, filename=filename)
    image = FileManager.load_image(path)
    return {
        "frame": gui_loaded_image_payload(
            image=image,
            filename=path,
            image_transport=payload.get("image_transport"),
        ),
    }


def gui_acquisition_take_frame(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "acquisition")
    acq_mngr = facade.gui_acquisition_manager()
    metadata = gui_frame_metadata_from_payload(facade=facade, payload=payload)
    settings = gui_frame_acquisition_settings_from_payload(payload)
    frame = acq_mngr.take_frame(frame_metadata=metadata, settings=settings)
    return {
        "frame": gui_frame_payload(
            frame=frame,
            kind="frame",
            image_transport=payload.get("image_transport"),
        ),
    }


def gui_acquisition_take_z_stack(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "acquisition")
    gui_require_devices_initialised(facade, "stage")
    acq_mngr = facade.gui_acquisition_manager()
    z_deltas = gui_z_coordinates_from_payload(payload)
    current_coordinate = facade.gui_stage().get_coordinates(query_hardware=True)
    if current_coordinate.z is None:
        raise RuntimeError("Relative Z-stack acquisition requires a current stage Z coordinate.")
    z_coordinates = [
        Coordinate(None, None, current_coordinate.z + delta.z)
        for delta in z_deltas
    ]
    metadata = gui_frame_metadata_from_payload(facade=facade, payload=payload)
    settings = gui_frame_acquisition_settings_from_payload(payload)
    def run(cancel_event, report):
        report(0.0, "Acquiring Z-stack.")
        frame = acq_mngr.take_z_stack(
            frame_metadata=metadata,
            z_coordinates=z_coordinates,
            settings=settings,
            stop_event=cancel_event,
        )
        return {
            "frame": gui_frame_payload(
                frame=frame,
                kind="z_stack",
                z_positions=[coordinate.z for coordinate in z_deltas],
                image_transport=payload.get("image_transport"),
            ),
        }

    return {"operation": facade.gui_operations.start("z_stack_acquisition", run)}


def gui_acquisition_z_stack_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "z_stack_acquisition")}


def gui_filter_wheel_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "filter wheel")
    return {"filter_wheel": facade.gui_filter_wheel_status_payload()}


def gui_filter_wheel_set(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "filter wheel")
    filter_type = gui_filter_wheel_type_from_payload(payload["filter_wheel"])
    facade.gui_filter_wheel().set_filter_wheel(filter_type=filter_type)
    return {"filter_wheel": facade.gui_filter_wheel_status_payload()}


def gui_led_list(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "LED", payload)
    return gui_led_manager_status_payload(facade)


def gui_led_set(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "LED", payload)
    led_type = gui_led_type_from_payload(payload["led"])
    led_manager = facade.gui_led_manager()
    led_manager.set_led(
        led_type=led_type,
        brightness=payload.get("brightness", 100.0),
        duration=payload.get("duration"),
    )
    return {"state": gui_led_state_to_payload(led_manager.get_led_state(led_type))}


def gui_led_disable(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "LED", payload)
    led_type = gui_led_type_from_payload(payload["led"])
    led_manager = facade.gui_led_manager()
    led_manager.disable_led(led_type=led_type)
    return {"state": gui_led_state_to_payload(led_manager.get_led_state(led_type))}


def gui_led_disable_all(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    led_manager = facade.gui_led_manager()
    led_manager.disable_led()
    return {"leds": [led_type.name for led_type in led_manager.get_available_leds()]}


def gui_led_get_state(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "LED", payload)
    led_type = gui_led_type_from_payload(payload["led"])
    led_manager = facade.gui_led_manager()
    return {"state": gui_led_state_to_payload(led_manager.get_led_state(led_type))}


def gui_dmd_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "DMD")
    return {"dmd": facade.gui_dmd_status_payload()}


def gui_dmd_display_pattern(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "DMD")
    pattern = payload["pattern"]
    if pattern not in DMD_PATTERNS:
        raise ValueError(f"Unsupported DMD pattern {pattern!r}.")
    warp = payload.get("warp", True)
    if not isinstance(warp, bool):
        raise TypeError(f"DMD pattern warp must be bool, received {type(warp)}.")
    dmd = facade.gui_dmd()
    pattern_array = gui_dmd_pattern_array(
        dmd=dmd,
        pattern=pattern,
        config=gui_dmd_shape_config_from_payload(payload),
        warp=warp,
    )
    dmd.display_image(pattern_array, _is_full_display=pattern == "full" and not warp)
    facade._last_dmd_pattern = "full_dmd" if pattern == "full" and not warp else pattern
    facade._last_dmd_pattern_state = getattr(dmd, "last_display_state", None)
    facade._last_dmd_preview = gui_dmd_preview_payload(dmd=dmd, pattern_array=pattern_array)
    return {"dmd": facade.gui_dmd_status_payload()}


def gui_dmd_load_pattern(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Load and preview a custom pattern without displaying it on the DMD."""
    gui_require_devices_initialised(facade, "DMD")
    filename = payload.get("filename")
    if not isinstance(filename, str) or not filename:
        raise ValueError("DMD pattern filename must be a non-empty string.")
    dmd = facade.gui_dmd()
    facade._loaded_dmd_pattern = None
    dmd.load_image(filename, display_image=False)
    info = dmd.get_loaded_image_info()
    if info is None:
        raise RuntimeError("DMD did not report metadata for the loaded custom pattern.")
    facade._loaded_dmd_pattern = {
        "filename": str(info.filename),
        "source_shape": list(info.source_shape),
        "coordinate_space": info.coordinate_space,
    }
    return {"dmd": facade.gui_dmd_status_payload()}


def gui_dmd_display_loaded_pattern(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Display the custom pattern most recently loaded through the GUI."""
    gui_require_devices_initialised(facade, "DMD")
    dmd = facade.gui_dmd()
    dmd.display_loaded_image()
    facade._last_dmd_pattern = "custom"
    facade._last_dmd_pattern_state = getattr(dmd, "last_display_state", None)
    return {"dmd": facade.gui_dmd_status_payload()}


def gui_dmd_calibrate(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "DMD")
    config_updates = payload.get("config", {})
    if not isinstance(config_updates, dict):
        raise TypeError("DMD calibration config payload must be a dict.")
    if "channel" in config_updates:
        channel = config_updates["channel"]
        if isinstance(channel, list):
            config_updates = {**config_updates, "channel": [gui_led_type_from_payload(item) for item in channel]}
        else:
            config_updates = {**config_updates, "channel": gui_led_type_from_payload(channel)}
    config = DmdCalibrationConfigFactory.default().update_from_mapping(config_updates)
    filename = payload.get("filename")

    def run(cancel_event, report):
        projection_manager = facade.automaton.proj_mngr
        previous_stop_requested = projection_manager.stop_requested
        projection_manager.stop_requested = lambda: cancel_event.is_set() or (
            previous_stop_requested is not None and previous_stop_requested()
        )
        try:
            facade.automaton.dmd_calibrate(
                cfg=config,
                filename=filename,
                progress_callback=report,
            )
        finally:
            projection_manager.stop_requested = previous_stop_requested

    return {"operation": facade.gui_operations.start("dmd_calibration", run)}


def gui_dmd_calibration_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "dmd_calibration")}


def gui_dmd_cancel_calibration(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": facade.gui_operations.cancel("dmd_calibration")}


def gui_dmd_load_calibration(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "DMD")
    filename = payload.get("filename")
    if not isinstance(filename, str) or not filename:
        raise ValueError("DMD calibration filename must be a non-empty string.")
    dmd = facade.gui_dmd()
    dmd.calibrate_from_path(Path(filename))
    return {"dmd": facade.gui_dmd_status_payload()}


def gui_dmd_calibration_points(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "DMD")
    dmd = facade.gui_dmd()
    calibration_data = getattr(dmd, "_calib_data", None)
    if calibration_data is None:
        raise RuntimeError("No DMD calibration data is loaded.")
    dmd_points = getattr(calibration_data, "dmd_points", None)
    cam_points = getattr(calibration_data, "cam_points", None)
    if not dmd_points or not cam_points:
        raise RuntimeError("No DMD calibration point correspondences are loaded.")
    if len(dmd_points) != len(cam_points):
        raise RuntimeError("DMD and camera calibration point counts do not match.")

    calibration_file = getattr(calibration_data, "path", None)
    if calibration_file is None and hasattr(dmd, "get_calibration_filename"):
        calibration_file = dmd.get_calibration_filename()
    return {
        "dmd_calibration_points": {
            "dmd_points": gui_pixel_points_payload(dmd_points),
            "cam_points": gui_pixel_points_payload(cam_points),
            "dmd_shape": list(getattr(dmd, "width_height_DMD", DMD_WIDTH_HEIGHT)),
            "cam_shape": list(getattr(dmd, "width_height_CAM", CAM_WIDTH_HEIGHT)),
            "calibration_file": None if calibration_file is None else str(calibration_file),
        },
    }


def gui_autofocus_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    return {"autofocus": facade.gui_autofocus_status_payload()}


def gui_autofocus_configure(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    facade.focus_state.invalidate_hardware_focus()
    configured = facade.gui_autofocus().apply_config(config=gui_autofocus_config_from_payload(payload))
    return {"autofocus": {**facade.gui_autofocus_status_payload(), "configured": bool(configured)}}


def gui_autofocus_initialise(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    facade.focus_state.invalidate_hardware_focus()
    config = gui_autofocus_config_from_payload(payload)
    lock_after_calibration = gui_bool_from_payload(payload, "lock_after_initialise", False)
    autofocus = facade.gui_autofocus()
    autofocus.prepare_calibration()

    def run(cancel_event, report):
        initialised = autofocus.run_calibration(
            config=config,
            lock_after_calibration=lock_after_calibration,
            stop_event=cancel_event,
            progress_callback=report,
        )
        if not initialised and not cancel_event.is_set():
            raise RuntimeError("Autofocus calibration did not pass its acceptance checks.")

    return {"operation": facade.gui_operations.start("autofocus_calibration", run)}


def gui_autofocus_calibration_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "autofocus_calibration")}


def gui_autofocus_cancel_calibration(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    operation = facade.gui_operations.cancel("autofocus_calibration")
    if operation["state"] == "running":
        facade.gui_autofocus().mark_calibration_cancelled()
    return {"operation": operation}


def gui_autofocus_lock(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    facade.gui_autofocus().lock()
    return {"autofocus": facade.gui_autofocus_status_payload()}


def gui_autofocus_unlock(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    facade.gui_autofocus().unlock()
    return {"autofocus": facade.gui_autofocus_status_payload()}


def gui_autofocus_reset_offset(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Reset CRISP's lock reference at the current calibrated focal position."""
    gui_require_devices_initialised(facade, "autofocus")
    facade.focus_state.invalidate_hardware_focus()
    response = facade.gui_autofocus().reset_offset()
    autofocus_payload = facade.gui_autofocus_status_payload()
    autofocus_payload.update({
        "offset_reset": True,
        "offset_reset_response": None if response is None else str(response),
    })
    return {"autofocus": autofocus_payload}


def gui_autofocus_disable(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "autofocus")
    facade.gui_autofocus().disable()
    return {"autofocus": facade.gui_autofocus_status_payload()}


def gui_software_focus_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "software focus")
    return {"software_focus": facade.gui_software_focus_status_payload()}


def gui_software_focus_run(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "software focus")
    fov_id = payload.get("fov_id")
    action = payload.get("action", "run")
    if action not in {"run", "calibrate", "test"}:
        raise ValueError("Unknown software-focus operation.")
    def run(cancel_event, report):
        report(0.0, "Running software focus.")
        facade.focus_state.prepare_manual_scan()
        focus = facade.gui_software_focus()
        if action == "calibrate":
            previous_scan = getattr(focus, "calibration_scan", None)
            try:
                focus.calibrate(stop_event=cancel_event)
            finally:
                scan = getattr(focus, "calibration_scan", None)
                if scan is not previous_scan:
                    facade.focus_state.retain_scan(scan)
            result_payload = None
        else:
            result = focus.run(
                fov_id=None if fov_id is None else int(fov_id),
                stop_event=cancel_event,
                apply=action == "run",
            )
            result_payload = facade.gui_software_focus_result_payload(result)
            scans = tuple(getattr(result, "scans", ()))
            if scans:
                facade.focus_state.retain_scan(scans[-1])
        return {
            "software_focus": {
                **facade.gui_software_focus_status_payload(),
                "last_result": result_payload,
            },
        }

    return {"operation": facade.gui_operations.start("software_focus", run)}


def gui_software_focus_configure(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Update the independent manual software-focus settings."""
    gui_require_devices_initialised(facade, "software focus")
    config = gui_software_focus_config_from_payload(facade, payload.get("config"), manual=True)
    if config is None:
        raise ValueError("Software-focus configuration is required.")
    facade.gui_software_focus().update_config(config=config)
    return {"software_focus": facade.gui_software_focus_status_payload()}


def gui_software_focus_operation_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"operation": _require_operation_status(facade, "software_focus")}


def gui_software_focus_latest_stack(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Encode a fresh transport payload on demand for the retained manual scan."""
    stack = facade.focus_state.stack_snapshot()
    if stack is None:
        raise ValueError("No completed software-focus Z stack is available.")
    return {"frame": {
        "kind": "software_focus_stack",
        "stack_shape": list(stack.array.shape),
        "image_shape": list(stack.array.shape[-2:]),
        "dtype": str(stack.array.dtype),
        "planes": len(stack.z_coordinates),
        "z_positions": stack.z_coordinates.tolist(),
        "stack_preview": stack_to_preview_payload(
            stack.array, transport=payload.get("image_transport")
        ),
    }}


def gui_software_focus_edit(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Accept, clear, or refit the unified engine's reference profile."""
    focus = facade.gui_software_focus()
    action = payload.get("action")
    if action == "accept":
        focus.accept_reference()
    elif action == "clear":
        focus.clear_reference()
    elif action == "refit":
        focus.refit_reference(payload.get("smoothing"))
    else:
        raise ValueError("Unknown software-focus edit action.")
    return {"software_focus": facade.gui_software_focus_status_payload()}


def gui_software_focus_cancel(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Request cancellation of the active manual focus operation."""
    facade.gui_software_focus().stop()
    return {"operation": facade.gui_operations.cancel("software_focus")}


def _require_operation_status(facade: Any, kind: str) -> dict[str, Any]:
    status = facade.gui_operations.status(kind)
    if status is None:
        raise RuntimeError(f"No {kind} operation has been started.")
    return status


def gui_strategy_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    response: dict[str, Any] = {"strategy": facade.gui_strategy_status_payload(),
                                "strategy_focus": facade.focus_state.strategy_status()}
    frame_sequence = int(getattr(facade.automaton, "_latest_frame_sequence", 0))
    frame = getattr(facade.automaton, "_latest_frame", None)
    if frame is not None and frame_sequence > facade._last_strategy_frame_sequence:
        response["frame"] = gui_frame_payload(
            frame=frame,
            kind="strategy_frame",
            image_transport=payload.get("image_transport"),
        )
        facade._last_strategy_frame_sequence = frame_sequence
    projection_sequence = int(getattr(facade.automaton, "_latest_projection_sequence", 0))
    pattern = getattr(facade.automaton, "_latest_projection_pattern", None)
    if pattern is not None and projection_sequence > facade._last_strategy_projection_sequence:
        facade._last_dmd_preview = gui_dmd_preview_payload(
            dmd=facade.gui_dmd(),
            pattern_array=pattern,
        )
        response["dmd"] = facade.gui_dmd_status_payload()
        facade._last_strategy_projection_sequence = projection_sequence
    return response


def gui_autostrat_files_payload(facade: Any) -> list[dict[str, str]]:
    """Return saved `.strat` files from the configured AutoStrat directory."""
    return [
        {"name": item.name, "filename": item.path.name}
        for item in facade.autostrat_strategy_store.list()
    ]


def gui_autostrat_strategy_list(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    del payload
    return {"autostrat_strategies": gui_autostrat_files_payload(facade)}


def gui_autostrat_strategy_load(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    stored, source = facade.autostrat_strategy_store.load(payload.get("name"))
    return {
        "autostrat_strategy": {
            "name": stored.name,
            "filename": stored.path.name,
            "source": source,
        }
    }


def gui_autostrat_strategy_save(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    overwrite = gui_bool_from_payload(payload, "overwrite", False)
    stored = facade.autostrat_strategy_store.save(
        name=payload.get("name"),
        source=payload.get("source"),
        overwrite=overwrite,
    )
    _, source = facade.autostrat_strategy_store.load(stored.name)
    return {
        "autostrat_strategy": {
            "name": stored.name,
            "filename": stored.path.name,
            "source": source,
            "saved": True,
        },
        "autostrat_strategies": gui_autostrat_files_payload(facade),
    }


def _gui_autostrat_strategy_from_source(facade: Any, source: str):
    from autostrat import load_domain_pack
    from evomachine.domain_packs import MICROSCOPY_DOMAIN_PACK_PATH
    from evomachine.strategy_generation.microscopy import (
        MicroscopyCommandAdapter, MicroscopyCollectionProvider,
        MicroscopyObservationProvider, MicroscopyRuntimeErrorProvider,
    )
    from evomachine.strategy_generation.strategy import AutoStratStrategy

    return AutoStratStrategy.from_source(
        cfg=facade.gui_strategy_config().updated(preproc_enabled=True),
        source=source,
        domain=load_domain_pack(MICROSCOPY_DOMAIN_PACK_PATH),
        command_adapter=MicroscopyCommandAdapter(segment_images=False, save_images=True),
        collection_provider=MicroscopyCollectionProvider(),
        observation_provider=MicroscopyObservationProvider(),
        runtime_error_provider=MicroscopyRuntimeErrorProvider(),
    )


def gui_autostrat_strategy_validate(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    source = payload.get("source")
    strategy = _gui_autostrat_strategy_from_source(facade, source)
    return {
        "autostrat_validation": {
            "valid": True,
            "source": strategy.source,
            "commands": sorted(item.name for item in strategy.register_automaton_commands()),
            "message": "Strategy syntax and domain validation passed.",
        }
    }


def gui_strategy_list(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    cfg = facade.gui_strategy_config()
    definitions = [
        {
            "name": "NoStrategy",
            "file_path": None,
            "commands": [],
            "notes": [],
            "built_in": True,
        }
    ]
    for definition in list_strategy_definitions():
        commands: list[str] = []
        error = None
        try:
            strategy = create_strategy_from_definition(
                name=definition.name,
                file_path=definition.file_path,
                cfg=cfg,
            )
            commands = sorted(command_type.name for command_type in strategy.register_automaton_commands())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        entry = {
            "name": definition.name,
            "file_path": str(definition.file_path),
            "commands": commands,
            "notes": gui_strategy_notes(commands),
            "built_in": False,
        }
        if error is not None:
            entry["error"] = error
        definitions.append(entry)
    return {
        "strategies": definitions,
        "strategy": facade.gui_strategy_status_payload(),
    }


def gui_strategy_set(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    if "generation_id" in payload:
        return gui_generated_strategy_set(facade, payload)
    if "autostrat_source" in payload:
        strategy = _gui_autostrat_strategy_from_source(facade, payload["autostrat_source"])
        facade.automaton.set_strategy(strategy=strategy)
        facade._installed_generation_id = None
        facade._installed_generated_strategy = None
        facade._installed_autostrat_name = str(payload.get("autostrat_name") or "Unsaved strategy")
        return {**facade.gui_status_payload(), "strategy": facade.gui_strategy_status_payload()}
    name = str(payload["name"])
    cfg = facade.gui_strategy_config()
    if name == "NoStrategy":
        strategy = NoStrategy(cfg=cfg)
    else:
        file_path = payload.get("file_path")
        if file_path is None:
            matches = [
                definition
                for definition in list_strategy_definitions()
                if definition.name == name
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one strategy named {name}, found {len(matches)}.")
            file_path = matches[0].file_path
        strategy = create_strategy_from_definition(name=name, file_path=file_path, cfg=cfg)
    facade.automaton.set_strategy(strategy=strategy)
    facade._installed_generation_id = None
    facade._installed_generated_strategy = None
    facade._installed_autostrat_name = None
    return {
        **facade.gui_status_payload(),
        "strategy": facade.gui_strategy_status_payload(),
    }


def gui_strategy_start(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    gui_require_devices_initialised(facade, "strategy")
    facade.automaton.start_strategy()
    return {
        **facade.gui_status_payload(),
        "strategy": facade.gui_strategy_status_payload(),
    }


def gui_strategy_generate(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    from evomachine.gui.strategy_generation import generate_cancellable

    if not facade.autostrat_enabled:
        raise ValueError("AutoStrat is disabled: no API key was supplied at GUI startup.")
    request = payload.get("prompt")
    if not isinstance(request, str) or not request.strip():
        raise ValueError("Enter a strategy prompt first.")

    def run(cancel_event, report):
        report(0, "Generating and verifying strategy; hardware is unchanged.")
        return generate_cancellable(
            request.strip(),
            cancel_event,
            model_config=facade.autostrat_model_config,
        )

    facade.strategy_generation.start("strategy_generation", run)
    return gui_strategy_generation_status(facade, {})


def gui_strategy_generation_cancel(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    facade.strategy_generation.cancel("strategy_generation")
    return gui_strategy_generation_status(facade, {})


def gui_autostrat_configure(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    from evomachine.gui.autostrat_config import AutoStratModelConfig

    if facade.strategy_generation.active() is not None:
        raise ValueError("Cannot change AutoStrat model configuration while generation is running.")
    config = AutoStratModelConfig.from_payload(payload)
    # Backend session memory only: never write credentials to a file or response.
    facade.autostrat_model_config = config
    facade.autostrat_enabled = config.enabled
    return {"autostrat": config.public_payload()}


def gui_strategy_generation_status(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    from evomachine.strategy_generation.preview import GenerationPreview

    operation = facade.strategy_generation.status("strategy_generation")
    if operation is None:
        return {"generation": {"state": "idle"}}
    preview = operation.pop("result")
    operation.update(accepted=False, dsl="", diagnostics=operation.get("error") or "")
    if isinstance(preview, GenerationPreview):
        operation.update(
            accepted=preview.verified is not None,
            dsl=preview.dsl or "", diagnostics=preview.diagnostics(),
        )
    return {"generation": operation}


def gui_generated_strategy_set(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    from autostrat import load_domain_pack
    from evomachine.domain_packs import MICROSCOPY_DOMAIN_PACK_PATH
    from evomachine.strategy_generation.microscopy import (
        MicroscopyCommandAdapter, MicroscopyCollectionProvider,
        MicroscopyObservationProvider, MicroscopyRuntimeErrorProvider,
    )
    from evomachine.strategy_generation.strategy import AutoStratStrategy
    from evomachine.strategy_generation.preview import GenerationPreview

    if not facade.autostrat_enabled:
        raise ValueError("AutoStrat is disabled for this GUI session.")
    operation = facade.strategy_generation.status("strategy_generation")
    if (operation is None or operation["operation_id"] != payload["generation_id"]
            or operation["state"] != "completed"):
        raise ValueError("This generated strategy is not available; generate and review it again.")
    preview = operation["result"]
    if not isinstance(preview, GenerationPreview) or preview.verified is None:
        raise ValueError("Only an accepted generated strategy can be installed.")
    strategy = AutoStratStrategy(
        # Explicit DSL image flags opt into processing; model loading remains lazy.
        cfg=facade.gui_strategy_config().updated(preproc_enabled=True), verified=preview.verified,
        domain=load_domain_pack(MICROSCOPY_DOMAIN_PACK_PATH),
        command_adapter=MicroscopyCommandAdapter(segment_images=False, save_images=True),
        collection_provider=MicroscopyCollectionProvider(),
        observation_provider=MicroscopyObservationProvider(),
        runtime_error_provider=MicroscopyRuntimeErrorProvider(),
    )
    facade.automaton.set_strategy(strategy=strategy)
    facade._installed_generation_id = operation["operation_id"]
    facade._installed_generated_strategy = strategy
    facade._installed_autostrat_name = None
    return {**facade.gui_status_payload(), "strategy": facade.gui_strategy_status_payload()}


def gui_strategy_stop(facade: Any, payload: dict[str, Any]) -> dict[str, Any]:
    facade.automaton.stop_strategy()
    return {
        **facade.gui_status_payload(),
        "strategy": facade.gui_strategy_status_payload(),
    }


GUI_REQUEST_HANDLERS: dict[GuiCommandType, GuiRequestHandler] = {
    GuiCommandType.FOCUS_DEFAULTS: focus_handlers.focus_defaults,
    GuiCommandType.STRATEGY_REFERENCE_DECIDE: focus_handlers.strategy_reference_decide,
    GuiCommandType.PING: gui_ping,
    GuiCommandType.IMAGE_TRANSPORT_PROBE: gui_image_transport_probe,
    GuiCommandType.INITIALISE_DEVICES: gui_initialise_devices,
    GuiCommandType.INITIALISATION_STATUS: gui_initialisation_status,
    GuiCommandType.STOP: gui_stop,
    GuiCommandType.SHUTDOWN: gui_shutdown,
    GuiCommandType.CONTROLLER_STATUS: gui_controller_status,
    GuiCommandType.CONTROLLER_CACHED_STATUS: gui_controller_cached_status,
    GuiCommandType.LOGS_RECENT: gui_recent_logs,
    GuiCommandType.FOV_INITIALISE: gui_fov_initialise,
    GuiCommandType.FOV_MOVE: gui_fov_move,
    GuiCommandType.FOV_MOVEMENT_STATUS: gui_fov_movement_status,
    GuiCommandType.STAGE_STATUS: gui_stage_status,
    GuiCommandType.STAGE_GET_COORDINATES: gui_stage_get_coordinates,
    GuiCommandType.STAGE_MOVE_ABSOLUTE: gui_stage_move_absolute,
    GuiCommandType.STAGE_MOVE_RELATIVE: gui_stage_move_relative,
    GuiCommandType.STAGE_MOVE_FOV: gui_stage_move_fov,
    GuiCommandType.STAGE_STOP: gui_stage_stop,
    GuiCommandType.STAGE_MOVEMENT_STATUS: gui_stage_movement_status,
    GuiCommandType.STAGE_RETURN_ORIGIN: gui_stage_return_origin,
    GuiCommandType.STAGE_ZERO_COORDINATES: gui_stage_zero_coordinates,
    GuiCommandType.CAMERA_STATUS: gui_camera_status,
    GuiCommandType.CAMERA_SET_EXPOSURE: gui_camera_set_exposure,
    GuiCommandType.VIRTUAL_IMAGE_SOURCE_STATUS: gui_virtual_image_source_status,
    GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET: gui_virtual_image_source_set,
    GuiCommandType.ACQUISITION_SET_DIRECTORY: gui_acquisition_set_directory,
    GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN: gui_acquisition_set_filename_pattern,
    GuiCommandType.ACQUISITION_LIST_FILES: gui_acquisition_list_files,
    GuiCommandType.ACQUISITION_LOAD_FRAME: gui_acquisition_load_frame,
    GuiCommandType.ACQUISITION_TAKE_FRAME: gui_acquisition_take_frame,
    GuiCommandType.ACQUISITION_TAKE_Z_STACK: gui_acquisition_take_z_stack,
    GuiCommandType.ACQUISITION_Z_STACK_STATUS: gui_acquisition_z_stack_status,
    GuiCommandType.FILTER_WHEEL_STATUS: gui_filter_wheel_status,
    GuiCommandType.FILTER_WHEEL_SET: gui_filter_wheel_set,
    GuiCommandType.LED_LIST: gui_led_list,
    GuiCommandType.LED_SET: gui_led_set,
    GuiCommandType.LED_DISABLE: gui_led_disable,
    GuiCommandType.LED_DISABLE_ALL: gui_led_disable_all,
    GuiCommandType.LED_GET_STATE: gui_led_get_state,
    GuiCommandType.DMD_STATUS: gui_dmd_status,
    GuiCommandType.DMD_DISPLAY_PATTERN: gui_dmd_display_pattern,
    GuiCommandType.DMD_LOAD_PATTERN: gui_dmd_load_pattern,
    GuiCommandType.DMD_DISPLAY_LOADED_PATTERN: gui_dmd_display_loaded_pattern,
    GuiCommandType.DMD_LOAD_CALIBRATION: gui_dmd_load_calibration,
    GuiCommandType.DMD_CALIBRATION_POINTS: gui_dmd_calibration_points,
    GuiCommandType.DMD_CALIBRATE: gui_dmd_calibrate,
    GuiCommandType.DMD_CALIBRATION_STATUS: gui_dmd_calibration_status,
    GuiCommandType.DMD_CANCEL_CALIBRATION: gui_dmd_cancel_calibration,
    GuiCommandType.AUTOFOCUS_STATUS: gui_autofocus_status,
    GuiCommandType.AUTOFOCUS_CONFIGURE: gui_autofocus_configure,
    GuiCommandType.AUTOFOCUS_INITIALISE: gui_autofocus_initialise,
    GuiCommandType.AUTOFOCUS_CALIBRATION_STATUS: gui_autofocus_calibration_status,
    GuiCommandType.AUTOFOCUS_CANCEL_CALIBRATION: gui_autofocus_cancel_calibration,
    GuiCommandType.AUTOFOCUS_LOCK: gui_autofocus_lock,
    GuiCommandType.AUTOFOCUS_UNLOCK: gui_autofocus_unlock,
    GuiCommandType.AUTOFOCUS_RESET_OFFSET: gui_autofocus_reset_offset,
    GuiCommandType.AUTOFOCUS_DISABLE: gui_autofocus_disable,
    GuiCommandType.SOFTWARE_FOCUS_STATUS: gui_software_focus_status,
    GuiCommandType.SOFTWARE_FOCUS_CONFIGURE: gui_software_focus_configure,
    GuiCommandType.SOFTWARE_FOCUS_RUN: gui_software_focus_run,
    GuiCommandType.SOFTWARE_FOCUS_EDIT: gui_software_focus_edit,
    GuiCommandType.SOFTWARE_FOCUS_CANCEL: gui_software_focus_cancel,
    GuiCommandType.SOFTWARE_FOCUS_OPERATION_STATUS: gui_software_focus_operation_status,
    GuiCommandType.SOFTWARE_FOCUS_LATEST_STACK: gui_software_focus_latest_stack,
    GuiCommandType.STRATEGY_STATUS: gui_strategy_status,
    GuiCommandType.STRATEGY_GENERATE: gui_strategy_generate,
    GuiCommandType.STRATEGY_GENERATION_CANCEL: gui_strategy_generation_cancel,
    GuiCommandType.AUTOSTRAT_CONFIGURE: gui_autostrat_configure,
    GuiCommandType.STRATEGY_GENERATION_STATUS: gui_strategy_generation_status,
    GuiCommandType.AUTOSTRAT_STRATEGY_LIST: gui_autostrat_strategy_list,
    GuiCommandType.AUTOSTRAT_STRATEGY_LOAD: gui_autostrat_strategy_load,
    GuiCommandType.AUTOSTRAT_STRATEGY_SAVE: gui_autostrat_strategy_save,
    GuiCommandType.AUTOSTRAT_STRATEGY_VALIDATE: gui_autostrat_strategy_validate,
    GuiCommandType.STRATEGY_LIST: gui_strategy_list,
    GuiCommandType.STRATEGY_SET: gui_strategy_set,
    GuiCommandType.STRATEGY_START: gui_strategy_start,
    GuiCommandType.STRATEGY_STOP: gui_strategy_stop,
}


def gui_dmd_pattern_array(
        dmd: Any,
        pattern: str,
        config: DmdShapeConfig | None = None,
        warp: bool = True,
) -> np.ndarray:
    """Build the DMD array sent for a built-in GUI pattern."""
    return dmd.get_pattern(pattern=pattern, config=config, warp=warp)


def gui_dmd_preview_payload(dmd: Any, pattern_array: np.ndarray) -> dict[str, Any]:
    """Return a display-oriented preview for a DMD array."""
    dmd_shape = tuple(getattr(dmd, "width_height_DMD", DMD_WIDTH_HEIGHT))
    display_array = pattern_array.T if pattern_array.shape == dmd_shape else pattern_array
    return array_to_preview_payload(display_array)


def gui_pixel_points_payload(points: list[tuple[int, int]]) -> list[dict[str, int]]:
    """Serialize row/column pixel point pairs for GUI plotting."""
    return [
        {"row": int(row), "col": int(col)}
        for row, col in points
    ]
