from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable
from pathlib import Path
import threading
import time

import numpy as np
from pydantic import ConfigDict, field_validator

from evomachine.config_models import EvoConfig
from evomachine.config import get_logger, now
from evomachine.peripherals.camera import Camera
from evomachine.coordinates import Coordinate
from evomachine.frame import Frame, FrameMetaData
from evomachine.peripherals.dmd import Dmd
from evomachine.filemanager import FileManager
from evomachine.peripherals.filterwheel import FilterWheel
from evomachine.peripherals.leds import LedManager, LedState
from evomachine.peripherals.stage import Stage
from evomachine.types import LEDType

logger = get_logger(name=__name__)


class FrameAcquisitionSettings(EvoConfig):
    """
    Runtime options controlling how frame acquisition uses peripherals.

    Instances are immutable; use ``updated()`` to obtain a validated copy with
    changed fields.
    """

    model_config = ConfigDict(frozen=True)

    save: bool = False
    "Save acquired frames with the configured FileManager."
    normalise: bool = False
    "Return camera-normalised image data when the camera supports it."
    illuminate_dmd: bool = True
    "Display DMD illumination before each captured frame when a DMD is available."
    clear_dmd_after: bool = False
    "Blank the DMD after the acquisition call completes."
    restore_leds_after: bool = True
    "Restore cached LED states after the acquisition call completes."
    disable_leds_after: bool = False
    "Disable all LEDs after the acquisition call completes."

    @field_validator(
        "save",
        "normalise",
        "illuminate_dmd",
        "clear_dmd_after",
        "restore_leds_after",
        "disable_leds_after",
        mode="before",
    )
    @classmethod
    def _validate_bool_field(cls, value: object, info) -> object:
        if not isinstance(value, bool):
            raise TypeError(f"FrameAcquisitionSettings: {info.field_name} must be bool, received {type(value)}.")
        return value

    @classmethod
    def experiment_defaults(cls) -> FrameAcquisitionSettings:
        """
        Return the default settings for acquisitions that are part of an experiment.

        After every acquisition call the DMD is blanked and all LEDs are switched
        off, so the sample is not left illuminated between images. This is safe
        because every image applies its own DMD pattern, filter, exposure, and
        LEDs before capture. The class defaults, which restore the previous LED
        states instead, suit manual images taken outside an experiment.

        Returns
        -------
        FrameAcquisitionSettings
            Settings that blank the DMD and switch LEDs off after each acquisition call.
        """
        return cls(clear_dmd_after=True, restore_leds_after=False, disable_leds_after=True)


class FrameAcquisitionManager:
    """Coordinate low-level frame capture through camera and imaging peripherals."""

    def __init__(
            self,
            camera: Camera,
            led_manager: LedManager,
            filter_wheel: FilterWheel | None = None,
            dmd: Dmd | None = None,
            file_manager: FileManager | None = None,
            stage: Stage | None = None,
            default_settings: FrameAcquisitionSettings | None = None,
    ):
        """
        Initialise a frame acquisition manager.

        Parameters
        ----------
        camera
            Camera used to capture image data.
        led_manager
            LED manager used to actuate illumination.
        filter_wheel
            Optional filter wheel used when FrameMetaData contains a filter setting.
        dmd
            Optional DMD used for full or image illumination.
        file_manager
            Optional file manager used when acquisition settings request saving.
        stage
            Optional stage used by Z-stack acquisition.
        default_settings
            Optional default settings used when take_frame() and take_z_stack()
            are called without per-call settings.

        Returns
        -------
        None
        """
        self.camera = camera
        self.led_manager = led_manager
        self.filter_wheel = filter_wheel
        self.dmd = dmd
        self.file_manager = file_manager
        self.stage = stage
        self.step_callback = None
        self.default_settings = self._validate_settings(settings=default_settings)

    def update_settings(
            self,
            settings: FrameAcquisitionSettings | None = None,
            **updates,
    ) -> FrameAcquisitionSettings:
        """
        Replace or update the default frame acquisition settings.

        Parameters
        ----------
        settings
            Optional complete replacement settings. If None, updates are applied
            to the current default settings.
        **updates
            FrameAcquisitionSettings fields to update on the current defaults.

        Returns
        -------
        FrameAcquisitionSettings
            The new default settings object.
        """
        if settings is not None and updates:
            raise ValueError("FrameAcquisitionManager.update_settings: provide settings or updates, not both.")
        if settings is not None:
            self.default_settings = self._validate_settings(settings=settings)
            return self.default_settings
        try:
            self.default_settings = self.default_settings.updated(**updates)
        except TypeError as error:
            raise ValueError("FrameAcquisitionManager.update_settings: unknown settings field.") from error
        return self.default_settings

    def set_camera_live_mode(self, status: bool = False) -> None:
        """
        Set camera live mode when the camera exposes a compatible method.

        Parameters
        ----------
        status
            Desired live-mode state.

        Returns
        -------
        None
        """
        if not isinstance(status, bool):
            raise TypeError(
                f"FrameAcquisitionManager.set_camera_live_mode: status must be bool, received {type(status)}."
            )
        method_name = "enable_live_mode" if status else "disable_live_mode"
        live_mode = getattr(self.camera, method_name, None)
        if callable(live_mode):
            live_mode()

    def take_frame(
            self,
            frame_metadata: FrameMetaData | list[FrameMetaData],
            settings: FrameAcquisitionSettings | None = None,
    ) -> Frame:
        """
        Acquire one or more frames from the configured peripherals.

        Parameters
        ----------
        frame_metadata
            One FrameMetaData object or a list of FrameMetaData objects to
            acquire in order.
        settings
            Optional runtime acquisition settings. When omitted, the manager's
            default settings are used. When supplied, settings replace defaults
            for this call only.

        Returns
        -------
        Frame
            Acquired image stack, metadata, and optional saved paths.
        """
        metadata_items = self._normalise_frame_metadata(frame_metadata=frame_metadata)
        self._validate_frame_metadata_fov(frame_metadata=metadata_items)
        settings = self._normalise_settings(settings=settings)
        self._validate_requested_devices(metadata_items, settings)
        previous_led_states = self._capture_led_states() if settings.restore_leds_after else {}
        frames: list[np.ndarray] = []
        saved_paths: list[Path | None] = []
        logger.debug(
            "FrameAcquisitionManager.take_frame: acquiring %s frame(s) for fov_id=%s with save=%s.",
            len(metadata_items),
            metadata_items[0].fov_id,
            settings.save,
        )
        # Cleanup must run even when DMD display, LED/filter setup, camera
        # capture, or saving raises.
        try:
            for metadata in metadata_items:
                frame, saved_path = self._acquire_single_frame(frame_metadata=metadata, settings=settings)
                frames.append(frame)
                saved_paths.append(saved_path)
        finally:
            self._cleanup(settings=settings, previous_led_states=previous_led_states)
        if not frames:
            raise RuntimeError("FrameAcquisitionManager.take_frame: no frames were acquired.")
        return Frame(
            frame_metadata=metadata_items,
            array=np.stack(frames, axis=0),
            saved_paths=saved_paths,
        )

    def take_z_stack(
            self,
            frame_metadata: FrameMetaData | list[FrameMetaData],
            z_coordinates: list[Coordinate],
            settings: FrameAcquisitionSettings | None = None,
            stop_event: threading.Event | None = None,
            step_callback: Callable[[], None] | None = None,
    ) -> Frame:
        """
        Acquire frames at a sequence of Z coordinates and restore the original Z.

        Parameters
        ----------
        frame_metadata
            One FrameMetaData object or a list captured at each Z coordinate.
        z_coordinates
            List of Z-only Coordinates with x=None, y=None, and z set.
        settings
            Optional runtime acquisition settings. When omitted, the manager's
            default settings are used. When supplied, settings replace defaults
            for this call only.
        stop_event
            Optional cancellation event checked at safe boundaries between stage
            movement and frame acquisition.
        step_callback
            Optional callback after each completed plane, for servicing GUI requests.

        Returns
        -------
        Frame
            Acquired Z-stack as one leading-axis frame stack. With settings.save, each
            channel's stack is saved as ONE multi-page TIFF via FileManager.save_z_stack,
            and every plane's saved_paths entry is the path of its stack file.
        """
        if self.stage is None:
            raise RuntimeError("FrameAcquisitionManager.take_z_stack: stage is required for Z-stack acquisition.")
        metadata_items = self._normalise_frame_metadata(frame_metadata=frame_metadata)
        self._validate_frame_metadata_fov(frame_metadata=metadata_items)
        z_coordinates = self._validate_z_coordinates(z_coordinates=z_coordinates)
        settings = self._normalise_settings(settings=settings)
        if settings.save and self.file_manager is None:
            raise RuntimeError("FrameAcquisitionManager: saving requested but no file manager was provided.")
        # Planes are saved together as stack files after acquisition, not one file each.
        plane_settings = settings.updated(save=False) if settings.save else settings
        previous_coordinate = self.stage.get_coordinates(query_hardware=True)
        if previous_coordinate.z is None:
            raise RuntimeError("FrameAcquisitionManager.take_z_stack: current stage coordinate does not contain Z.")
        captured_metadata: list[FrameMetaData] = []
        frames: list[np.ndarray] = []

        def save_stacks() -> list[Path | None]:
            return self._save_z_stacks(
                frames=frames,
                frame_metadata=captured_metadata,
                channels=len(metadata_items),
                centre_z=previous_coordinate.z,
                expected_planes=len(z_coordinates),
            )

        try:
            for z_coordinate in z_coordinates:
                if stop_event is not None and stop_event.is_set():
                    break
                self.stage.move(target=z_coordinate, block=True)
                if stop_event is not None and stop_event.is_set():
                    break
                stack_coordinate = previous_coordinate.copy()
                stack_coordinate.z = z_coordinate.z
                stack_metadata = [
                    replace(metadata, coordinate=stack_coordinate.copy())
                    for metadata in metadata_items
                ]
                frame = self.take_frame(frame_metadata=stack_metadata, settings=plane_settings)
                captured_metadata.extend(frame.frame_metadata)
                frames.extend(frame.array[index] for index in range(frame.array.shape[0]))
                callback = step_callback or self.step_callback
                if callback is not None:
                    callback()
        except BaseException:
            # Keep the planes already captured, as per-plane saving used to.
            if settings.save and frames:
                try:
                    save_stacks()
                except Exception:
                    logger.exception("FrameAcquisitionManager.take_z_stack: failed to save the partial z-stack.")
            raise
        finally:
            if stop_event is None or not stop_event.is_set():
                self.stage.move(target=Coordinate(None, None, previous_coordinate.z), block=True)
        if not frames:
            raise RuntimeError("FrameAcquisitionManager.take_z_stack: no frames were acquired.")
        saved_paths = save_stacks() if settings.save else [None] * len(frames)
        return Frame(
            frame_metadata=captured_metadata,
            array=np.stack(frames, axis=0),
            saved_paths=saved_paths,
        )

    def _save_z_stacks(
            self,
            frames: list[np.ndarray],
            frame_metadata: list[FrameMetaData],
            channels: int,
            centre_z: float,
            expected_planes: int,
    ) -> list[Path | None]:
        """
        Save one stack file per channel and return the path for every plane.

        Planes are interleaved by channel (all channels at the first Z, then the next Z),
        so channel ``c`` owns planes ``c, c + channels, ...``.
        """
        saved_paths: list[Path | None] = [None] * len(frames)
        for channel in range(channels):
            indices = list(range(channel, len(frames), channels))
            if not indices:
                continue
            path = self.file_manager.save_z_stack(
                stack=np.stack([frames[index] for index in indices], axis=0),
                frame_metadata=[frame_metadata[index] for index in indices],
                centre_z=centre_z,
                expected_planes=expected_planes,
            )
            logger.debug("FrameAcquisitionManager: saved z-stack to %s.", path)
            for index in indices:
                saved_paths[index] = path
        return saved_paths

    def stop(self) -> None:
        """
        Stop acquisition-related peripherals.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        actions = [("LED manager", self._disable_ready_leds)]
        if self.dmd is not None and self._device_is_initialised(self.dmd):
            actions.append(("DMD", self.dmd.display_none))
        if self._device_is_initialised(self.camera):
            actions.append(("camera", self.camera.stop))
        if self.stage is not None and self._device_is_initialised(self.stage):
            actions.append(("stage", self.stage.stop))

        errors: list[str] = []
        for name, action in actions:
            try:
                action()
            except Exception as error:
                logger.exception("FrameAcquisitionManager.stop: failed to stop %s.", name)
                errors.append(f"{name}: {type(error).__name__}: {error}")
        if errors:
            raise RuntimeError("Acquisition shutdown completed with errors: " + "; ".join(errors))

    @staticmethod
    def _device_is_initialised(device: object) -> bool:
        is_initialised = getattr(device, "is_initialised", None)
        if not callable(is_initialised):
            return True
        try:
            return bool(is_initialised())
        except Exception:
            logger.exception("Device readiness query failed during stop; attempting to stop the device anyway.")
            return True

    @staticmethod
    def _normalise_frame_metadata(frame_metadata: FrameMetaData | list[FrameMetaData]) -> list[FrameMetaData]:
        """
        Return frame metadata as a validated non-empty list.

        Parameters
        ----------
        frame_metadata
            One FrameMetaData object or a list of them.

        Returns
        -------
        list[FrameMetaData]
            Validated frame metadata list.
        """
        if isinstance(frame_metadata, FrameMetaData):
            return [frame_metadata]
        if not isinstance(frame_metadata, list):
            raise TypeError(
                f"FrameAcquisitionManager: frame_metadata must be FrameMetaData or list[FrameMetaData], "
                f"received {type(frame_metadata)}."
            )
        if not frame_metadata:
            raise ValueError("FrameAcquisitionManager: frame_metadata list must not be empty.")
        if not all(isinstance(metadata, FrameMetaData) for metadata in frame_metadata):
            raise TypeError("FrameAcquisitionManager: every frame_metadata entry must be FrameMetaData.")
        return list(frame_metadata)

    @staticmethod
    def _validate_frame_metadata_fov(frame_metadata: list[FrameMetaData]) -> int:
        """
        Return the single FoV ID represented by a frame metadata list.

        Parameters
        ----------
        frame_metadata
            Validated non-empty metadata list.

        Returns
        -------
        int
            Shared FoV ID.
        """
        fov_ids = {metadata.fov_id for metadata in frame_metadata}
        if len(fov_ids) > 1:
            raise ValueError(
                "FrameAcquisitionManager: all frame_metadata entries must have the same fov_id, "
                f"received {sorted(fov_ids)}."
            )
        return next(iter(fov_ids))

    def _normalise_settings(self, settings: FrameAcquisitionSettings | None) -> FrameAcquisitionSettings:
        """
        Return per-call settings or manager defaults when omitted.

        Parameters
        ----------
        settings
            Optional FrameAcquisitionSettings.

        Returns
        -------
        FrameAcquisitionSettings
            Validated settings object for this call.
        """
        if settings is None:
            return self.default_settings
        return self._validate_settings(settings=settings)

    @staticmethod
    def _validate_settings(settings: FrameAcquisitionSettings | None) -> FrameAcquisitionSettings:
        """
        Validate a settings object or create defaults when omitted.

        Parameters
        ----------
        settings
            Optional FrameAcquisitionSettings object.

        Returns
        -------
        FrameAcquisitionSettings
            Validated settings object.
        """
        if settings is None:
            return FrameAcquisitionSettings()
        if not isinstance(settings, FrameAcquisitionSettings):
            raise TypeError(
                f"FrameAcquisitionManager: settings must be FrameAcquisitionSettings or None, "
                f"received {type(settings)}."
            )
        return settings

    @staticmethod
    def _validate_z_coordinates(z_coordinates: list[Coordinate]) -> list[Coordinate]:
        """
        Return a validated copy of Z-only coordinates.

        Parameters
        ----------
        z_coordinates
            Candidate list of Z-only Coordinates.

        Returns
        -------
        list[Coordinate]
            Copied Coordinate objects.
        """
        if not isinstance(z_coordinates, list):
            raise TypeError(f"FrameAcquisitionManager.take_z_stack: z_coordinates must be list[Coordinate], received {type(z_coordinates)}.")
        if not z_coordinates:
            raise ValueError("FrameAcquisitionManager.take_z_stack: z_coordinates must not be empty.")
        copied_coordinates: list[Coordinate] = []
        for coordinate in z_coordinates:
            if not isinstance(coordinate, Coordinate):
                raise TypeError("FrameAcquisitionManager.take_z_stack: every z coordinate must be Coordinate.")
            if coordinate.x is not None or coordinate.y is not None or coordinate.z is None:
                raise ValueError("FrameAcquisitionManager.take_z_stack: coordinates must have x=None, y=None, and z set.")
            copied_coordinates.append(coordinate.copy())
        return copied_coordinates

    def _acquire_single_frame(
            self,
            frame_metadata: FrameMetaData,
            settings: FrameAcquisitionSettings,
    ) -> tuple[np.ndarray, Path | None]:
        """
        Acquire one frame for one metadata entry.

        Parameters
        ----------
        frame_metadata
            Metadata and hardware settings for the frame.
        settings
            Runtime acquisition settings.

        Returns
        -------
        tuple[np.ndarray, Path | None]
            Captured image and optional saved path.
        """
        if self.dmd is not None and settings.illuminate_dmd:
            if frame_metadata.dmd_pattern is None:
                logger.debug("FrameAcquisitionManager: displaying full DMD illumination.")
                self.dmd.display_full()
            else:
                logger.debug("FrameAcquisitionManager: displaying metadata DMD pattern.")
                self.dmd.display_image(frame_metadata.dmd_pattern)
        if frame_metadata.filter_wheel is not None:
            if self.filter_wheel is None:
                logger.warning("FrameAcquisitionManager: filter wheel requested but no filter wheel was provided.")
                raise RuntimeError(
                    "FrameAcquisitionManager: frame metadata requested filter wheel control but no filter wheel was provided."
                )
            self.filter_wheel.set_filter_wheel(filter_type=frame_metadata.filter_wheel)
        if frame_metadata.exposure is not None:
            self.camera.set_exposure(frame_metadata.exposure)
        if frame_metadata.leds is not None:
            for led_type, brightness in frame_metadata.leds.items():
                self.led_manager.set_led(led_type=led_type, brightness=brightness)
        if self.stage is not None:
            frame_metadata.coordinate = self.stage.get_coordinates(query_hardware=True).copy()
        frame_metadata.execution_time = now()
        frame_metadata.acquisition_monotonic = time.monotonic()
        frame = self.camera.get_frame(normalise=settings.normalise)
        if not settings.save:
            return frame, None
        if self.file_manager is None:
            logger.warning("FrameAcquisitionManager: saving requested but no file manager was provided.")
            raise RuntimeError("FrameAcquisitionManager: saving requested but no file manager was provided.")
        saved_path = self.file_manager.save_frame(frame=frame, frame_metadata=frame_metadata)
        logger.debug("FrameAcquisitionManager: saved frame to %s.", saved_path)
        return frame, saved_path

    def _validate_requested_devices(self, metadata_items, settings) -> None:
        """Reject unavailable dependencies before changing illumination or position."""
        devices = [self.camera]
        for metadata in metadata_items:
            if metadata.filter_wheel is not None and self.filter_wheel is not None:
                devices.append(self.filter_wheel)
            for led in metadata.leds or {}:
                source = getattr(self.led_manager, "_led_to_source", {}).get(led)
                if source is not None:
                    devices.append(source)
        if self.dmd is not None and (settings.illuminate_dmd or settings.clear_dmd_after):
            devices.append(self.dmd)
        for device in {id(item): item for item in devices}.values():
            check = getattr(device, "is_initialised", None)
            if callable(check) and not check():
                raise RuntimeError(f"{device.name} is not initialised")
            alive = getattr(device, "is_alive", None)
            if callable(alive) and not alive():
                raise RuntimeError(f"{device.name} is not alive")

    def _led_available(self, led) -> bool:
        source = getattr(self.led_manager, "_led_to_source", {}).get(led)
        return source is None or source.is_initialised()

    def _disable_ready_leds(self) -> None:
        sources = getattr(self.led_manager, "led_sources", None)
        if sources is None:
            self.led_manager.disable_led()
            return
        errors = []
        for source in sources:
            if not source.is_initialised():
                continue
            try:
                source.disable_led()
            except Exception as error:
                errors.append(f"{source.name}: {error}")
        if errors:
            raise RuntimeError("LED cleanup failed: " + "; ".join(errors))

    def _capture_led_states(self) -> dict[LEDType, LedState]:
        """
        Return cached LED states when the LED manager exposes state readback.

        Parameters
        ----------
        None

        Returns
        -------
        dict[LEDType, LedState]
            Cached state by LED type, or an empty mapping when unavailable.
        """
        get_available_leds = getattr(self.led_manager, "get_available_leds", None)
        get_led_state = getattr(self.led_manager, "get_led_state", None)
        if not callable(get_available_leds) or not callable(get_led_state):
            return {}
        return {
            led_type: get_led_state(led_type)
            for led_type in get_available_leds() if self._led_available(led_type)
        }

    def _cleanup(
            self,
            settings: FrameAcquisitionSettings,
            previous_led_states: dict[LEDType, LedState],
    ) -> None:
        """
        Clean up DMD and LED state after acquisition.

        Parameters
        ----------
        settings
            Runtime acquisition settings.
        previous_led_states
            Cached LED states captured before acquisition.

        Returns
        -------
        None
        """
        if settings.clear_dmd_after and self.dmd is not None:
            self.dmd.display_none()
        if settings.disable_leds_after:
            self._disable_ready_leds()
            return
        if settings.restore_leds_after:
            self._restore_led_states(previous_led_states=previous_led_states)

    def _restore_led_states(self, previous_led_states: dict[LEDType, LedState]) -> None:
        """
        Restore cached LED states or disable all LEDs when no state was captured.

        Parameters
        ----------
        previous_led_states
            Cached LED states by LED type.

        Returns
        -------
        None
        """
        if not previous_led_states:
            self._disable_ready_leds()
            return
        for led_type, state in previous_led_states.items():
            if state.is_on:
                self.led_manager.set_led(led_type=led_type, brightness=state.brightness)
            else:
                self.led_manager.disable_led(led_type=led_type)
