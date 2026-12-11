from __future__ import annotations

from collections import deque
from collections.abc import Callable
import copy
import math
from multiprocessing import Event
from pathlib import Path
import time
from typing import Any, ClassVar

import numpy as np

from evomachine.acquisition import FrameAcquisitionManager, FrameAcquisitionSettings
from evomachine.commands import AutomatonCommand
from evomachine.delta_processing import (
    DeltaProcessor, DeltaProcessingError, FovMeasurements, MicroscopyState,
    ProjectionExposureError, TargetedProjectionError,
)
from evomachine.config import get_logger
from evomachine.coordinates import Coordinate
from evomachine.frame import Frame, FrameMetaData
from evomachine.gui.protocol import GuiRequestProcessor
from evomachine.image_processing_config import ImageProcessorConfig
from evomachine.navigation import FovConfig, FocusNavigator, FocusNavigatorConfig
from evomachine.peripherals.autofocus import Autofocus
from evomachine.peripherals.camera import Camera
from evomachine.peripherals.dmd import Dmd, DmdCalibrationConfig
from evomachine.peripherals.filterwheel import FilterWheel
from evomachine.peripherals.leds import LedManager
from evomachine.peripherals.photodiode import Photodiode
from evomachine.peripherals.stage import Stage
from evomachine.projection import ProjectionManager
from evomachine.runtime_errors import (
    CommandExecutionError,
    LifecycleSection,
    UnexpectedRuntimeError,
)
from evomachine.softwarefocus import SoftwareFocus
from evomachine.strategy import AbstractStrategy
from evomachine.types import AutomatonCommandType, LEDType
from evomachine.utils import normalise_frame

logger = get_logger(name=__name__)


class Automaton:
    """Execute strategies through acquisition, focus, and projection managers."""

    _COMMAND_REQUIREMENTS: ClassVar[dict[AutomatonCommandType, tuple[str, ...]]] = {
        AutomatonCommandType.MOVE: ("focus_nav", "_stage"),
        AutomatonCommandType.UPDATE_FOV_CONFIG: ("focus_nav", "_stage"),
        AutomatonCommandType.IMAGE: ("acq_mngr", "_camera", "_led_mngr"),
        AutomatonCommandType.Z_STACK: ("acq_mngr", "_camera", "_led_mngr", "_stage"),
        AutomatonCommandType.LIVE_MODE: ("acq_mngr", "_camera", "_led_mngr"),
        AutomatonCommandType.PROJECT: ("_dmd", "_led_mngr"),
        AutomatonCommandType.PROJECT_ROI: ("_dmd", "_led_mngr"),
        AutomatonCommandType.WAIT: (),
        AutomatonCommandType.CLEAR_PROJECTION_TARGETS: (),
        AutomatonCommandType.SELECT_PROJECTION_ROI: (),
        AutomatonCommandType.STOP: (),
        AutomatonCommandType.TERMINATE_STRATEGY: (),
        AutomatonCommandType.ABORT_STRATEGY: (),
        AutomatonCommandType.SAVE_STATE: (),
    }
    _REQUIREMENT_LABELS: ClassVar[dict[str, str]] = {
        "acq_mngr": "acquisition manager",
        "focus_nav": "focus navigator",
        "_camera": "camera",
        "_stage": "stage",
        "_led_mngr": "LED manager",
        "_dmd": "DMD",
    }

    def __init__(
            self,
            acq_mngr: FrameAcquisitionManager,
            focus_nav: FocusNavigator,
            strategy: AbstractStrategy | None,
            cfg_processor: ImageProcessorConfig,
            start_strategy_event: Event,
            stop_strategy_event: Event,
            stop_event: Event,
            shutdown_event: Event,
            proj_mngr: ProjectionManager | None = None,
            run_timeout: float = 0,
            frame_history_limit: int | None = 2,
            gui_request_processor: GuiRequestProcessor | None = None,
            gui_request_budget: int = 16,
            delta_processor: DeltaProcessor | None = None,
    ):
        """
        Initialise the automaton with runtime manager objects.

        Parameters
        ----------
        acq_mngr
            FrameAcquisitionManager used for camera, LED, filter wheel, and DMD
            commands.
        focus_nav
            FocusNavigator used for stage, autofocus, and software-focus work.
        strategy
            Strategy that produces AutomatonCommand objects, or None for
            device-only startup.
        cfg_processor
            Image-processing configuration.
        start_strategy_event
            Event that starts strategy execution.
        stop_strategy_event
            Event that stops strategy execution.
        stop_event
            Event that halts the current loop.
        shutdown_event
            Event that exits all loops.
        proj_mngr
            Optional ProjectionManager used for DMD calibration and photodiode
            workflows.
        run_timeout
            Delay between loop iterations in seconds.
        frame_history_limit
            Maximum number of raw Frame objects retained per FoV, or None to
            retain all frames in memory.
        gui_request_processor
            Optional callback used by a typed GUI RPC server to process a
            bounded number of pending GUI jobs on the automaton thread.
        gui_request_budget
            Maximum number of typed GUI jobs processed per automaton loop tick.
        delta_processor
            Optional DeLTA processor/target selection. Models load only for processed imaging.

        Returns
        -------
        None
        """
        if not isinstance(acq_mngr, FrameAcquisitionManager):
            raise TypeError("Automaton.__init__: acq_mngr must be FrameAcquisitionManager.")
        if not isinstance(focus_nav, FocusNavigator):
            raise TypeError("Automaton.__init__: focus_nav must be FocusNavigator.")
        if strategy is not None and not isinstance(strategy, AbstractStrategy):
            raise TypeError("Automaton.__init__: strategy must be AbstractStrategy or None.")
        if proj_mngr is not None and not isinstance(proj_mngr, ProjectionManager):
            raise TypeError("Automaton.__init__: proj_mngr must be ProjectionManager or None.")
        self.acq_mngr: FrameAcquisitionManager = acq_mngr
        "FrameAcquisitionManager used for camera, LED, filter wheel, and DMD acquisition commands."
        self.focus_nav: FocusNavigator = focus_nav
        "FocusNavigator used for stage movement, autofocus, and software-focus work."
        self.proj_mngr: ProjectionManager | None = proj_mngr
        "Optional ProjectionManager used for DMD calibration and photodiode workflows."
        self._camera: Camera = self.acq_mngr.camera
        "Camera cached from acq_mngr for strategy requirement validation and lifecycle handling."
        self._led_mngr: LedManager = self.acq_mngr.led_manager
        "LED manager cached from acq_mngr for illumination, projection, and lifecycle handling."
        self._filt_wheel: FilterWheel | None = self.acq_mngr.filter_wheel
        "Optional filter wheel cached from acq_mngr for lifecycle and consistency checks."
        self._dmd: Dmd | None = self.acq_mngr.dmd
        "Optional DMD cached from acq_mngr for projection commands."
        self._stage: Stage = self.focus_nav.stage
        "Stage cached from focus_nav for lifecycle and requirement validation."
        self._autofocus: Autofocus | None = self.focus_nav.autofocus
        "Optional autofocus cached from focus_nav for halt cleanup and lifecycle handling."
        self._swfocus: SoftwareFocus | None = self.focus_nav.software_focus
        "Optional SoftwareFocus cached from focus_nav for halt cleanup."
        self._photodiode: Photodiode | None = self.proj_mngr.photodiode if self.proj_mngr is not None else None
        "Optional photodiode cached from proj_mngr for lifecycle handling."
        self._validate_manager_device_consistency()
        self._strategy: AbstractStrategy | None = strategy
        "Strategy currently installed on the automaton, or None for device-only startup."
        self._cfg: ImageProcessorConfig = cfg_processor
        self._delta_processor = delta_processor or DeltaProcessor(cfg_processor)
        self.processing_state = MicroscopyState()
        "Image-processing configuration used by strategy commands and frame channel lookup."
        self._channel_to_index: dict[LEDType, int] = self._cfg.channel_to_index
        "Mapping from LED channel type to image channel index."
        self._curr_step: int = 0
        "Current strategy step counter reserved for future strategy bookkeeping."
        self._fovs: dict[int, Coordinate] = {}
        "Registered field-of-view coordinates keyed by FoV ID."
        self._configured_fov_focus_configs: dict[int, FovConfig] = {}
        "Explicit FoV focus overrides retained when replacing the strategy."
        self._fov_to_roi: dict[int, list[int]] = {}
        "ROI IDs keyed by FoV ID for strategy command validation and projection."
        self._cropping_boxes: dict[int, list[Any]] = {}
        "Cropping boxes keyed by FoV ID."
        self._fov_processors: dict[int, Any] = {}
        "Runtime FoV processors keyed by FoV ID."
        self._skip_image_fov_id: int | None = None
        "FoV ID whose next image command should be skipped after failed focus handling."
        self._skip_image_reason: str | None = None
        "Human-readable reason for skipping an image command."

        self.frame_history_limit: int | None = self._validate_frame_history_limit(
            frame_history_limit=frame_history_limit,
        )
        "Maximum number of raw Frame objects retained per FoV, or None to retain all."
        self._all_frames: dict[int, deque[Frame]] = {}
        "Raw acquired Frame objects keyed by FoV ID, newest frame first."
        self._latest_frame: Frame | None = None
        "Most recent strategy-acquired frame exposed for live GUI preview."
        self._latest_frame_sequence: int = 0
        "Monotonic counter incremented after every strategy image acquisition."
        self._latest_projection_pattern: np.ndarray | None = None
        "Most recent strategy DMD pattern exposed for live GUI preview."
        self._latest_projection_sequence: int = 0
        "Monotonic counter incremented after every strategy DMD update."

        self._fov_list_is_initialised: bool = False
        "True after FoV state has been registered."
        self._strategy_is_initialised: bool = False
        "True after the current strategy has been initialised."
        self._strategy_is_finalised: bool = False
        self._strategy_cleanup_done: bool = True
        "True after the current strategy run's peripherals have been made safe."
        self._strategy_processing = False
        "True after finalisation has been requested for the current strategy."
        self._fov_processors_is_initialised: dict[int, bool] = {}
        "Initialisation status of each FoV processor keyed by FoV ID."
        self.next_commands: list[AutomatonCommand] = []
        "Strategy commands scheduled for the next processing step."
        self.last_commands: list[AutomatonCommand] = []
        "Strategy commands executed during the previous processing step."
        self._command_section: LifecycleSection = "initialise"
        "Lifecycle section that produced next_commands."
        self._runtime_failure_history: list[CommandExecutionError | UnexpectedRuntimeError] = []
        "Detailed failures observed during the current Automaton lifetime."
        self._start_strategy_event: Event = start_strategy_event
        "Event set when strategy execution should begin."
        self._stop_strategy_event: Event = stop_strategy_event
        "Event set when strategy execution should stop."
        self._stop_event: Event = stop_event
        "Event set when current automaton work should halt."
        self._shutdown_event: Event = shutdown_event
        "Event set when all automaton loops should exit."
        self.run_timeout: float = self._validate_non_negative_float(run_timeout, "run_timeout")
        "Delay between run-loop ticks in seconds."
        if gui_request_processor is not None and not callable(gui_request_processor):
            raise TypeError(
                f"Automaton.__init__: gui_request_processor must be callable or None, "
                f"received {type(gui_request_processor)}."
            )
        if not isinstance(gui_request_budget, int) or isinstance(gui_request_budget, bool):
            raise TypeError(
                f"Automaton.__init__: gui_request_budget must be int, received {type(gui_request_budget)}."
            )
        if gui_request_budget < 1:
            raise ValueError(f"Automaton.__init__: gui_request_budget must be positive, received {gui_request_budget}.")
        self.gui_request_processor: GuiRequestProcessor | None = gui_request_processor
        "Optional callable that processes pending GUI requests on the automaton thread."
        self.gui_request_budget: int = gui_request_budget
        "Maximum number of GUI requests processed per automaton loop tick."
        self._servicing_gui = False

    def gui_set_request_processor(
            self,
            processor: GuiRequestProcessor | None,
            budget: int | None = None,
    ) -> None:
        """
        Install or clear the typed GUI request processor used by the run loop.

        Parameters
        ----------
        processor
            Callable that processes up to the supplied number of pending GUI
            requests, or None to clear the hook.
        budget
            Optional replacement per-loop processing budget.

        Returns
        -------
        None
        """
        if processor is not None and not callable(processor):
            raise TypeError(
                f"Automaton.gui_set_request_processor: processor must be callable or None, received {type(processor)}."
            )
        if budget is not None:
            if not isinstance(budget, int) or isinstance(budget, bool):
                raise TypeError(f"Automaton.gui_set_request_processor: budget must be int, received {type(budget)}.")
            if budget < 1:
                raise ValueError(f"Automaton.gui_set_request_processor: budget must be positive, received {budget}.")
            self.gui_request_budget = budget
        self.gui_request_processor = processor

    @staticmethod
    def _validate_non_negative_float(value: float, name: str) -> float:
        """
        Return a validated non-negative float.

        Parameters
        ----------
        value
            Candidate numeric value.
        name
            Field name used in error messages.

        Returns
        -------
        float
            Validated value.
        """
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise TypeError(f"Automaton.__init__: {name} must be numeric, received {type(value)}.")
        if value < 0:
            raise ValueError(f"Automaton.__init__: {name} must be non-negative, received {value}.")
        return float(value)

    @staticmethod
    def _validate_frame_history_limit(frame_history_limit: int | None) -> int | None:
        """
        Return a validated per-FoV frame history limit.

        Parameters
        ----------
        frame_history_limit
            Positive frame count to retain per FoV, or None to retain all.

        Returns
        -------
        int | None
            Validated limit.
        """
        if frame_history_limit is None:
            return None
        if not isinstance(frame_history_limit, int) or isinstance(frame_history_limit, bool):
            raise TypeError(
                "Automaton.__init__: frame_history_limit must be int or None, "
                f"received {type(frame_history_limit)}."
            )
        if frame_history_limit < 1:
            raise ValueError(
                "Automaton.__init__: frame_history_limit must be positive or None, "
                f"received {frame_history_limit}."
            )
        return frame_history_limit

    def _validate_manager_device_consistency(self) -> None:
        """
        Raise if managers expose different objects for a shared device role.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        acquisition_stage = getattr(self.acq_mngr, "stage", None)
        if acquisition_stage is not None and acquisition_stage is not self._stage:
            raise ValueError(
                "Automaton.__init__: acq_mngr.stage and focus_nav.stage "
                "must refer to the same object."
            )
        if self.proj_mngr is None:
            return
        self._validate_shared_manager_device("camera", self._camera, getattr(self.proj_mngr, "camera", None))
        self._validate_shared_manager_device("led_manager", self._led_mngr, getattr(self.proj_mngr, "led_manager", None))
        self._validate_shared_manager_device(
            "filter_wheel",
            self._filt_wheel,
            getattr(self.proj_mngr, "filter_wheel", None),
        )
        self._validate_shared_manager_device("dmd", self._dmd, getattr(self.proj_mngr, "dmd", None))

    @staticmethod
    def _validate_shared_manager_device(device_name: str, acq_device: Any, proj_device: Any) -> None:
        """
        Raise if two managers expose different non-None objects for one device.

        Parameters
        ----------
        device_name
            Attribute name to compare on both managers.
        acq_device
            Device exposed through FrameAcquisitionManager.
        proj_device
            Device exposed through ProjectionManager.

        Returns
        -------
        None
        """
        if acq_device is not None and proj_device is not None and acq_device is not proj_device:
            raise ValueError(
                f"Automaton.__init__: acq_mngr.{device_name} and proj_mngr.{device_name} "
                "must refer to the same object."
            )

    def _registered_strategy_commands(self) -> set[AutomatonCommandType]:
        """
        Return validated command types declared by the current strategy.

        Parameters
        ----------
        None

        Returns
        -------
        set[AutomatonCommandType]
            Command types declared by the current strategy.
        """
        if self._strategy is None:
            return set()
        command_types = self._strategy.register_automaton_commands()
        if not isinstance(command_types, set):
            raise TypeError(
                f"Automaton: strategy.register_automaton_commands() must return set[AutomatonCommandType], "
                f"received {type(command_types)}."
            )
        invalid_command_types = [
            command_type
            for command_type in command_types
            if not isinstance(command_type, AutomatonCommandType)
        ]
        if invalid_command_types:
            raise TypeError(
                "Automaton: strategy.register_automaton_commands() returned non-AutomatonCommandType "
                f"entries: {invalid_command_types}."
            )
        unsupported_command_types = command_types - set(self._COMMAND_REQUIREMENTS)
        if unsupported_command_types:
            unsupported_names = ", ".join(sorted(command_type.name for command_type in unsupported_command_types))
            raise RuntimeError(f"Automaton: unsupported strategy command types: {unsupported_names}.")
        return set(command_types)

    def _validate_strategy_command_requirements(self) -> None:
        """
        Raise if the current strategy declares commands requiring missing devices.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        missing_requirements: set[str] = set()
        for command_type in self._registered_strategy_commands():
            if command_type is AutomatonCommandType.Z_STACK and self.acq_mngr.stage is None:
                missing_requirements.add("Z_STACK: acquisition manager stage")
            for attribute_name in self._COMMAND_REQUIREMENTS[command_type]:
                if getattr(self, attribute_name) is None:
                    device_name = self._REQUIREMENT_LABELS.get(attribute_name, attribute_name)
                    missing_requirements.add(f"{command_type.name}: {device_name}")
        if missing_requirements:
            missing = ", ".join(sorted(missing_requirements))
            strategy_name = self.get_strategy_name() or "<none>"
            raise RuntimeError(
                f"Automaton: strategy {strategy_name} requires missing device(s): {missing}."
            )

    def _validate_commands_are_registered(self, commands: list[AutomatonCommand], source: str) -> None:
        """
        Raise if a strategy emitted a command type it did not declare. 
        NOTE: the strategy test run does not enforce every branch of the strategy code to be covered, 
        so this is not a guarantee that undeclared commands will never be emitted during actual runs. 

        Parameters
        ----------
        commands
            Command list returned by the strategy.
        source
            Human-readable strategy hook name used in error messages.

        Returns
        -------
        None
        """
        registered_commands = self._registered_strategy_commands()
        undeclared_commands = [
            command.command_type
            for command in commands
            if command.command_type not in registered_commands
        ]
        if undeclared_commands:
            names = ", ".join(sorted({command_type.name for command_type in undeclared_commands}))
            raise RuntimeError(
                f"Automaton: strategy {source} emitted undeclared command type(s): {names}."
            )

    def _require_runtime_devices(self, command_type: AutomatonCommandType, attribute_names: tuple[str, ...]) -> None:
        """
        Raise if a runtime command path needs a missing device.

        Parameters
        ----------
        command_type
            Command currently being executed.
        attribute_names
            Private/public attributes that must not be None.

        Returns
        -------
        None
        """
        missing_devices = [
            self._REQUIREMENT_LABELS.get(attribute_name, attribute_name)
            for attribute_name in attribute_names
            if getattr(self, attribute_name) is None
        ]
        if missing_devices:
            missing = ", ".join(missing_devices)
            raise RuntimeError(f"Automaton.{command_type.name}: missing required device(s): {missing}.")

    def initialise(
            self,
            fovs: dict[int, Coordinate],
            cropping_boxes: dict[int, list[Any]] | None = None,
            use_autofocus: bool = False,
            focus_config: FocusNavigatorConfig | None = None,
            fov_configs: dict[int, FovConfig] | None = None,
    ) -> None:
        """
        Initialise devices, field-of-view state, focus navigation, and strategy.

        Parameters
        ----------
        fovs
            Mapping from fov ID to Coordinate.
        cropping_boxes
            Optional mapping from FoV ID to cropping boxes.
        use_autofocus
            Whether registered stage fovs should omit Z for autofocus.
        focus_config
            Optional complete focus-navigation configuration supplied by the GUI.
        fov_configs
            Optional GUI-supplied per-FoV focus policies.

        Returns
        -------
        None
        """
        if not isinstance(fovs, dict) or not fovs:
            raise TypeError("Automaton.initialise: fovs must be a non-empty dict[int, Coordinate].")
        if not all(isinstance(key, int) and isinstance(value, Coordinate) for key, value in fovs.items()):
            raise TypeError("Automaton.initialise: fovs must map int to Coordinate.")
        if self._strategy is not None:
            self._validate_strategy_command_requirements()
        self.initialise_devices()
        self._fovs = {fov_id: coordinate.copy() for fov_id, coordinate in fovs.items()}
        self._cropping_boxes = {} if cropping_boxes is None else copy.copy(cropping_boxes)
        self._fov_to_roi = {fov_id: [] for fov_id in self._fovs}
        self._fov_processors = {}
        self.processing_state = MicroscopyState()
        self._delta_processor.reset()
        self._fov_processors_is_initialised = {fov_id: True for fov_id in self._fovs}
        self._fov_list_is_initialised = True
        self._skip_image_fov_id = None
        self._skip_image_reason = None
        if focus_config is not None:
            self.focus_nav.update_config(config=focus_config)
            use_autofocus = focus_config.use_autofocus
        self._configured_fov_focus_configs = {} if fov_configs is None else dict(fov_configs)
        configured_fovs = {}
        if self._strategy is not None:
            self._initialise_strategy()
            configured_fovs.update(self._strategy.initial_fov_configs())
        configured_fovs.update(self._configured_fov_focus_configs)
        self.focus_nav.initialise_fovs(
            fov_id_to_coordinate=self._fovs,
            use_autofocus=use_autofocus,
            fov_configs=configured_fovs or None,
        )

    def set_strategy(self, strategy: AbstractStrategy) -> None:
        """
        Prepare a fresh strategy before execution or after the previous run stops.

        Parameters
        ----------
        strategy
            Strategy to install.

        Returns
        -------
        None
        """
        if self.has_shutdown():
            raise RuntimeError("Cannot set a strategy after shutdown.")
        if self._strategy_processing or (self.strategy_has_started()
                and not self.strategy_has_stopped() and not self.stopped()):
            raise RuntimeError("Cannot set a strategy while execution is active.")
        if not isinstance(strategy, AbstractStrategy):
            raise TypeError(f"Automaton.set_strategy: strategy must be AbstractStrategy, received {type(strategy)}.")
        self._strategy = strategy
        self._start_strategy_event.clear()
        self._stop_strategy_event.clear()
        self._strategy_is_initialised = False
        self._strategy_is_finalised = False
        self.next_commands = []
        self.last_commands = []
        self._command_section = "initialise"
        if self._fov_list_is_initialised:
            self._initialise_strategy()
            configs = dict(self._strategy.initial_fov_configs())
            configs.update(self._configured_fov_focus_configs)
            for fov_id, fov_config in configs.items():
                self.focus_nav.update_fov_config(fov_id=fov_id, fov_config=fov_config)

    def initialise_devices(self, cancelled=lambda: False, progress=lambda *_: None):
        """
        Initialise every configured peripheral.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        from evomachine.initialisation import initialise_devices

        return initialise_devices(self._iter_peripherals(), cancelled, progress)

    def devices_is_initialised(self) -> bool:
        """
        Return whether all configured peripherals are initialised.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when all configured peripherals report initialised.
        """
        from evomachine.initialisation import lifecycle_devices
        for device in lifecycle_devices(self._iter_peripherals()):
            if not device.is_initialised():
                return False
            controller = getattr(device, "peripheral_ctrl", None)
            if controller is not None and not (
                controller.is_initialised() and getattr(controller, "_is_alive", False)
            ):
                return False
        return True

    def _iter_peripherals(self) -> list[Any]:
        """
        Return lifecycle-capable manager-owned devices in deterministic order.

        Parameters
        ----------
        None

        Returns
        -------
        list[Any]
            Configured peripheral objects.
        """
        ordered_devices = [
            self._camera,
            self._stage,
            self._led_mngr,
            self._filt_wheel,
            self._dmd,
            self._autofocus,
        ]
        if self.proj_mngr is not None:
            ordered_devices.extend([
                getattr(self.proj_mngr, "camera", None),
                getattr(self.proj_mngr, "dmd", None),
                getattr(self.proj_mngr, "led_manager", None),
                getattr(self.proj_mngr, "filter_wheel", None),
                self._photodiode,
            ])
        unique_devices: list[Any] = []
        seen_ids: set[int] = set()
        for device in ordered_devices:
            if device is None or id(device) in seen_ids:
                continue
            if callable(getattr(device, "initialise", None)) and callable(getattr(device, "is_initialised", None)):
                unique_devices.append(device)
                seen_ids.add(id(device))
        return unique_devices

    def _initialise_strategy(self) -> None:
        """
        Initialise the current strategy.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if not self._fov_list_is_initialised:
            raise RuntimeError("Automaton._initialise_strategy: field of views are not initialised.")
        if self._strategy is None:
            raise RuntimeError("Automaton._initialise_strategy: strategy is required.")
        self._validate_strategy_command_requirements()
        self._strategy_is_finalised = False
        self._command_section = "initialise"
        # A replacement strategy starts a new experiment, not a continuation of
        # the previous run's lineage, treatment records or scheduling clock.
        self.processing_state = MicroscopyState()
        self._delta_processor.reset()
        self._fov_processors.clear()
        self._latest_frame = None
        self._latest_projection_pattern = None
        for roi_ids in self._fov_to_roi.values():
            roi_ids.clear()
        self._strategy.command_factory.update_region_of_interests(region_of_interests=self._fov_to_roi)
        self.next_commands = self._strategy.initialise(
            fovs=self._fovs,
            region_of_interests=self._fov_to_roi,
            fov_processors=self._fov_processors,
            dmd=self._dmd,
            processing_state=self.processing_state,
        )
        self._validate_commands_are_registered(commands=self.next_commands, source="initialise")
        self._strategy_is_initialised = True

    def gui_process_requests(self) -> None:
        """
        Process a bounded batch of typed GUI requests without owning transport code.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self.gui_request_processor is not None and not self._servicing_gui:
            self._servicing_gui = True
            try:
                self.gui_request_processor(self.gui_request_budget)
            finally:
                self._servicing_gui = False

    @property
    def runtime_failure_history(
        self,
    ) -> tuple[CommandExecutionError | UnexpectedRuntimeError, ...]:
        """Return detailed runtime failures in observation order."""
        return tuple(self._runtime_failure_history)

    def _process(self, finalise: bool = False) -> None:
        """Execute one batch under the Automaton's fail-safe runtime boundary."""
        section: LifecycleSection = "finalise" if finalise else self._command_section
        self._strategy_processing = True
        try:
            self._process_commands(finalise=finalise)
        except BaseException as error:
            self._fail_safe_abort(error, section=section)
            raise
        finally:
            self._strategy_processing = False

    def _process_commands(self, finalise: bool = False) -> None:
        """
        Execute current strategy commands and request the next command list.

        Parameters
        ----------
        finalise
            If True, execute commands returned by strategy.finalise().

        Returns
        -------
        None
        """
        if self._strategy is None:
            raise RuntimeError("Automaton._process: strategy is required.")
        if not self._strategy_is_initialised:
            raise RuntimeError("Automaton._process: strategy is not initialised.")
        if not finalise and (self.stopped() or self.strategy_has_stopped()):
            return
        if finalise:
            if self._strategy_is_finalised:
                return
            self._strategy_is_finalised = True
            self.last_commands = self.next_commands
            self._command_section = "finalise"
            self.next_commands = self._strategy.finalise()
            self._validate_commands_are_registered(commands=self.next_commands, source="finalise")
        else:
            self._validate_commands_are_registered(commands=self.next_commands, source="next_commands")
        while True:
            self._execute_strategy_batch(finalise=finalise)
            if not finalise or self.stopped():
                if finalise and self.stopped():
                    logger.warning(
                        "Strategy finalisation interrupted: %s.", self._strategy.name()
                    )
                return
            self.next_commands = self._strategy.resume_finalise(self.get_fov_id(), self.last_commands)
            self._validate_commands_are_registered(commands=self.next_commands, source="finalise")
            if not self.next_commands:
                logger.info("Strategy finalisation completed: %s.", self._strategy.name())
                return

    def _execute_strategy_batch(self, finalise: bool = False) -> None:
        completed_commands: list[AutomatonCommand] = []
        command_errors: list[Exception] = []
        for command in self.next_commands:
            # Service status, log and stop requests at every safe boundary. A
            # strategy batch can contain many hardware commands, so waiting
            # until the whole batch completes can otherwise starve the GUI.
            self.gui_process_requests()
            if self.stopped() or (not finalise and self.strategy_has_stopped()):
                return
            command.command_data = None
            command_section = self._command_section
            try:
                if command.command_type == AutomatonCommandType.MOVE:
                    command.command_data = self._execute_move(command=command)
                elif command.command_type == AutomatonCommandType.UPDATE_FOV_CONFIG:
                    command.command_data = self._execute_update_fov_config(command=command)
                elif command.command_type == AutomatonCommandType.IMAGE:
                    command.command_data = self._execute_image(command=command)
                elif command.command_type == AutomatonCommandType.Z_STACK:
                    command.command_data = self._execute_z_stack(command=command)
                elif command.command_type == AutomatonCommandType.PROJECT:
                    command.command_data = self._execute_project(command=command)
                elif command.command_type == AutomatonCommandType.PROJECT_ROI:
                    command.command_data = self._execute_project_roi(command=command)
                elif command.command_type in {
                    AutomatonCommandType.CLEAR_PROJECTION_TARGETS,
                    AutomatonCommandType.SELECT_PROJECTION_ROI,
                }:
                    args = command.command_args
                    fov = self.processing_state.fovs.setdefault(args["fov_id"], FovMeasurements())
                    if command.command_type is AutomatonCommandType.CLEAR_PROJECTION_TARGETS:
                        fov.projection_targets.clear()
                    else:
                        trench = fov.rois.get(args["roi_id"])
                        if not fov.valid or trench is None or not trench.selected:
                            raise ValueError("Cannot select an invalid or unauthorised projection target")
                        fov.projection_targets.add(args["roi_id"])
                elif command.command_type == AutomatonCommandType.WAIT:
                    self.sleep(**command.command_args)
                elif command.command_type == AutomatonCommandType.STOP:
                    self.stop()
                    command.command_execution_time = time.time()
                    command.fov_id = self.get_fov_id()
                    return
                elif command.command_type == AutomatonCommandType.TERMINATE_STRATEGY:
                    if not finalise:
                        logger.info(
                            "Strategy termination condition reached: %s; starting finalisation.",
                            self._strategy.name(),
                        )
                        self._process_commands(finalise=True)
                    self.stop_strategy(reason="termination condition reached")
                    self._stop_event.set()
                    command.command_execution_time = time.time()
                    command.fov_id = self.get_fov_id()
                    return
                elif command.command_type == AutomatonCommandType.ABORT_STRATEGY:
                    self.stop_strategy(reason="abort command")
                    self.stop()
                    command.command_execution_time = time.time()
                    command.fov_id = self.get_fov_id()
                    return
                elif command.command_type == AutomatonCommandType.SAVE_STATE:
                    self.save_state(filename_suffix=command.command_args)
                elif command.command_type == AutomatonCommandType.LIVE_MODE:
                    self.set_cam_live_mode(status=command.command_args)
                else:
                    raise RuntimeError(
                        f"Automaton._process: unsupported command type {command.command_type}."
                    )
            except Exception as error:
                command.command_execution_time = time.time()
                command.fov_id = self.get_fov_id()
                failure = CommandExecutionError(
                    command_id=command.command_id,
                    command_type=command.command_type,
                    command_args=self._snapshot_command_args(command.command_args),
                    lifecycle_section=command_section,
                    original_error=error,
                )
                self._runtime_failure_history.append(failure)
                logger.exception(
                    "Strategy %s command %s (id=%s, section=%s, FOV=%s) failed: %s",
                    self.get_strategy_name(),
                    command.command_type.name,
                    command.command_id,
                    command_section,
                    command.fov_id,
                    error,
                )
                if finalise or command.command_type in {
                    AutomatonCommandType.TERMINATE_STRATEGY,
                    AutomatonCommandType.ABORT_STRATEGY,
                }:
                    raise failure from error
                command_errors.append(failure)
                break
            command.command_execution_time = time.time()
            command.fov_id = self.get_fov_id()
            completed_commands.append(command)
            self.gui_process_requests()
        self.last_commands = completed_commands
        if not finalise:
            self.next_commands = self._strategy.callback(
                fov_id=self.get_fov_id(),
                data=self.last_commands,
                errors=command_errors,
            )
            self._command_section = getattr(self._strategy, "pending_section", "step")
            self._validate_commands_are_registered(commands=self.next_commands, source="callback")

    @staticmethod
    def _snapshot_command_args(command_args: Any) -> Any:
        """Copy diagnostic arguments without allowing copy failures to mask command errors."""
        try:
            return copy.copy(command_args)
        except Exception:
            return repr(command_args)

    def _execute_move(self, command: AutomatonCommand) -> Any:
        """
        Execute one MOVE command through FocusNavigator.

        Parameters
        ----------
        command
            MOVE command to execute.

        Returns
        -------
        Any
            FocusNavigatorFovRecord returned by FocusNavigator.move().
        """
        target_fov_id = command.command_args
        if target_fov_id is None:
            return None
        if target_fov_id == -1:
            target_fov_id = self.focus_nav.get_next_fov_id(fov_id=self.get_fov_id())
        result = self.focus_nav.move(
            fov_id=target_fov_id,
            stop_event=self._stop_event,
        )
        if getattr(result, "skipped", False):
            self._skip_image_fov_id = target_fov_id
            self._skip_image_reason = getattr(result, "skip_reason", None)
        else:
            self._skip_image_fov_id = None
            self._skip_image_reason = None
        return result

    def _execute_update_fov_config(self, command: AutomatonCommand) -> Any:
        """
        Execute one UPDATE_FOV_CONFIG command through FocusNavigator.

        Parameters
        ----------
        command
            UPDATE_FOV_CONFIG command to execute.

        Returns
        -------
        Any
            Updated FocusNavigatorFovRecord.
        """
        args = command.command_args
        if not isinstance(args, dict):
            raise TypeError("Automaton._execute_update_fov_config: command_args must be dict.")
        return self.focus_nav.update_fov_config(
            fov_id=args["fov_id"],
            fov_config=args["fov_config"],
        )

    def _execute_image(self, command: AutomatonCommand) -> dict[str, Any]:
        """
        Execute one IMAGE command through FrameAcquisitionManager.

        Parameters
        ----------
        command
            IMAGE command containing FrameMetaData.

        Returns
        -------
        dict[str, Any]
            Acquired image data and metadata for strategy callbacks and GUI queues.
        """
        frame_metadata = command.command_args["frame_metadata"]
        segment = command.command_args["segment"]
        detect_rois = command.command_args.get("detect_rois")
        if detect_rois is None:
            detect_rois = segment and self.get_fov_id() not in self._fov_processors
        metadata_items = frame_metadata if isinstance(frame_metadata, list) else [frame_metadata]
        if self._strategy is None:
            raise RuntimeError("Automaton._execute_image: strategy is required.")
        for metadata in metadata_items:
            if not isinstance(metadata, FrameMetaData):
                raise TypeError("Automaton._execute_image: frame_metadata entries must be FrameMetaData.")
            metadata.callback_id = self._strategy.callback_counter
            if metadata.fov_id < 0:
                metadata.fov_id = self.get_fov_id()
        if segment or detect_rois:
            if self.get_fov_id() not in self._fovs or any(
                    metadata.fov_id != self.get_fov_id() for metadata in metadata_items):
                raise DeltaProcessingError("Processed acquisition must match the occupied, registered FOV")
        if any(metadata.fov_id == self._skip_image_fov_id for metadata in metadata_items):
            self.processing_state.invalidate(self.get_fov_id())
            return {
                "skipped": True,
                "skip_reason": self._skip_image_reason,
                "frame_metadata": metadata_items,
                "saved_paths": [None for _ in metadata_items],
            }
        self.processing_state.invalidate(self.get_fov_id())
        frame = self.acq_mngr.take_frame(
            frame_metadata=frame_metadata,
            settings=FrameAcquisitionSettings(save=command.command_args["save"]),
        )
        self._store_frame(frame=frame)
        acquired_at = self.processing_state.elapsed()
        capture_clock = frame.frame_metadata[0].acquisition_monotonic
        if capture_clock is not None:
            acquired_at = max(0.0, capture_clock - self.processing_state.started_at)
        channel_indices = [
            self._metadata_channel_index(metadata)
            for metadata in frame.frame_metadata
            if self._metadata_channel_index(metadata) is not None
        ]
        command_data = {
            "img": [frame.array],
            "frame_metadata": frame.frame_metadata,
            "saved_paths": frame.saved_paths,
        }
        if segment or detect_rois:
            if (len(frame.frame_metadata) != 1 or len(channel_indices) != 1
                    or self._cfg.channels[channel_indices[0]] not in self._cfg.channels_seg):
                raise DeltaProcessingError("Processed images require one configured segmentation channel")
            command_data["seg"] = self._delta_processor.process(
                fov_id=self.get_fov_id(), image=frame.array, acquired_at=acquired_at,
                processors=self._fov_processors, roi_ids=self._fov_to_roi,
                state=self.processing_state, roi_boxes=self._cropping_boxes.get(self.get_fov_id()),
                detect_rois=detect_rois, segment=segment,
            )
        return command_data

    def _execute_z_stack(self, command: AutomatonCommand) -> dict[str, Any]:
        """Acquire a centred Z-stack using the acquisition manager's Z handling.

        Args:
            command: Z_STACK command carrying one FrameMetaData, relative_range,
                step_size in stage units, and a boolean save flag.

        Returns:
            IMAGE-compatible callback data containing the stack, per-plane
            metadata and saved paths, or the existing skipped-image payload.
            Starting Z is restored by the manager unless cancellation is set.
        """
        self._require_runtime_devices(
            AutomatonCommandType.Z_STACK, ("acq_mngr", "_camera", "_led_mngr", "_stage")
        )
        stage = self.acq_mngr.stage
        if stage is None:
            raise RuntimeError("Z_STACK requires an acquisition manager stage.")
        if self._strategy is None:
            raise RuntimeError("Automaton._execute_z_stack: strategy is required.")
        args = command.command_args
        metadata = args["frame_metadata"]
        if not isinstance(metadata, FrameMetaData):
            raise TypeError("Automaton._execute_z_stack: frame_metadata must be FrameMetaData.")
        metadata.callback_id = self._strategy.callback_counter
        if metadata.fov_id < 0:
            metadata.fov_id = self.get_fov_id()
        self.processing_state.invalidate(self.get_fov_id())
        if metadata.fov_id == self._skip_image_fov_id:
            return {
                "skipped": True,
                "skip_reason": self._skip_image_reason,
                "frame_metadata": [metadata],
                "saved_paths": [None],
            }
        centre_z = stage.get_coordinates(query_hardware=True).z
        if centre_z is None:
            raise RuntimeError("Z_STACK requires a current stage Z coordinate.")
        relative_range, step_size = args["relative_range"], args["step_size"]
        ratio = relative_range / step_size
        nearest = round(ratio)
        # Include mathematically exact endpoints such as 0.3 / 0.1 despite
        # floating-point division rounding just below an integer.
        count = (
            nearest
            if math.isclose(ratio, nearest, rel_tol=0, abs_tol=1e-12)
            else math.floor(ratio)
        )
        positive = [min(index * step_size, relative_range) for index in range(1, count + 1)]
        offsets = [0, *positive, *(-offset for offset in positive)]
        frame = self.acq_mngr.take_z_stack(
            frame_metadata=metadata,
            z_coordinates=[Coordinate(None, None, centre_z + offset) for offset in offsets],
            settings=FrameAcquisitionSettings(save=args["save"]),
            stop_event=self._stop_event,
        )
        self._store_frame(frame=frame)
        return {
            "img": [frame.array],
            "frame_metadata": frame.frame_metadata,
            "saved_paths": frame.saved_paths,
        }

    def _store_frame(self, frame: Frame) -> None:
        """
        Store acquired frame data in the automaton frame buffers.

        Parameters
        ----------
        frame
            Frame returned by FrameAcquisitionManager.

        Returns
        -------
        None
        """
        fov_id = frame.fov_id if frame.fov_id >= 0 else self.get_fov_id()
        if fov_id not in self._fovs:
            raise KeyError(f"Automaton._store_frame: unknown fov ID {fov_id}.")
        if fov_id not in self._all_frames:
            self._all_frames[fov_id] = deque(maxlen=self.frame_history_limit)
        self._all_frames[fov_id].appendleft(frame)
        self._latest_frame = frame
        self._latest_frame_sequence += 1

    def _frame_channel_arrays(self, frame: Frame, channel: LEDType) -> list[np.ndarray]:
        """
        Return raw image arrays from a stored Frame for one channel.

        Parameters
        ----------
        frame
            Stored frame to inspect.
        channel
            LED channel to match against frame metadata.

        Returns
        -------
        list[np.ndarray]
            Matching raw image arrays in newest-first order within the Frame.
        """
        channel_index = self._channel_to_index[channel]
        matching_arrays: list[np.ndarray] = []
        for frame_index in reversed(range(len(frame.frame_metadata))):
            metadata = frame.frame_metadata[frame_index]
            metadata_channel_index = self._metadata_channel_index(metadata=metadata)
            if metadata_channel_index == channel_index:
                matching_arrays.append(frame.array[frame_index])
        return matching_arrays

    def _metadata_channel_index(self, metadata: FrameMetaData) -> int | None:
        """
        Return the image channel index associated with one FrameMetaData.

        Parameters
        ----------
        metadata
            Frame metadata to inspect.

        Returns
        -------
        int | None
            Channel index, or None when no LED channel is present.
        """
        if metadata.leds is None or len(metadata.leds) == 0:
            return None
        led_type = next(iter(metadata.leds))
        return self._channel_to_index[led_type]

    def _execute_project(self, command: AutomatonCommand) -> bool:
        """
        Execute one PROJECT command.

        Parameters
        ----------
        command
            PROJECT command to execute.

        Returns
        -------
        bool
            True after projection completes.
        """
        self._require_runtime_devices(AutomatonCommandType.PROJECT, ("_dmd", "_led_mngr"))
        assert self._dmd is not None
        args = command.command_args
        self._dmd.display_image(img=args["image"])
        self._latest_projection_pattern = np.array(args["image"], copy=True)
        self._latest_projection_sequence += 1
        exposure_error: Exception | None = None
        cleanup_errors: list[Exception] = []
        try:
            # A set_led failure is uncertain: hardware may have accepted the
            # command before communication failed.
            self._led_mngr.set_led(
                led_type=args["channel"],
                brightness=args["brightness"],
                duration=args["duration"] * 1000.0,
            )
            self.sleep(duration=args["duration"])
            if self.stopped() or self.has_shutdown() or self.strategy_has_stopped():
                raise RuntimeError("Full-field exposure was interrupted")
        except Exception as error:
            exposure_error = error
        finally:
            try:
                self._led_mngr.disable_led()
            except Exception as error:
                cleanup_errors.append(error)
            try:
                self._dmd.display_none()
            except Exception as error:
                cleanup_errors.append(error)
        if exposure_error is not None or cleanup_errors:
            details: list[str] = []
            if exposure_error is not None:
                details.append(
                    f"exposure: {type(exposure_error).__name__}: {exposure_error}"
                )
            details.extend(
                f"cleanup: {type(error).__name__}: {error}" for error in cleanup_errors
            )
            cause = exposure_error or cleanup_errors[0]
            raise ProjectionExposureError(
                "Full-field exposure not confirmed: " + "; ".join(details)
            ) from cause
        return True

    def _execute_project_roi(self, command: AutomatonCommand) -> np.ndarray | None:
        if not command.command_args.get("record_treatment", False):
            return self._project_roi_pattern(command)
        args = command.command_args
        if not args["roi_ids"]:
            return None  # Empty selection: no illumination and no treatment bookkeeping.
        try:
            if self.stopped() or self.has_shutdown() or self.strategy_has_stopped():
                raise RuntimeError("Experiment stopped before targeted exposure")
            fov = self.processing_state.fovs.get(args["fov_id"])
            if args["fov_id"] != self.get_fov_id() or fov is None or not fov.valid:
                raise ValueError("Targeted projection requires the selected FOV and valid processing")
            if any(roi_id not in fov.rois or not fov.rois[roi_id].selected for roi_id in args["roi_ids"]):
                raise ValueError("Projection target is not an authorised trench")
            try:
                pattern = self._project_roi_pattern(command)
            finally:
                try:
                    if self._led_mngr is not None:
                        self._led_mngr.disable_led()
                finally:
                    if self._dmd is not None:
                        self._dmd.display_none()
            if self.stopped() or self.has_shutdown() or self.strategy_has_stopped():
                raise RuntimeError("Targeted exposure was interrupted")
            completed_at = self.processing_state.elapsed()
            for roi_id in args["roi_ids"]:
                fov.rois[roi_id].treated(completed_at)
            fov.projection_targets.difference_update(args["roi_ids"])
            return pattern
        except Exception as error:
            raise TargetedProjectionError(f"Targeted exposure not confirmed: {error}") from error

    def _project_roi_pattern(self, command: AutomatonCommand) -> np.ndarray:
        """
        Execute one PROJECT_ROI command.

        Parameters
        ----------
        command
            PROJECT_ROI command to execute.

        Returns
        -------
        np.ndarray
            DMD pattern displayed for the ROI projection.
        """
        self._require_runtime_devices(AutomatonCommandType.PROJECT_ROI, ("_dmd", "_led_mngr"))
        assert self._dmd is not None
        args = command.command_args
        fov_id = args["fov_id"]
        if fov_id not in self._fov_processors:
            raise KeyError(f"Automaton._execute_project_roi: unknown fov ID {fov_id}.")
        processor = self._fov_processors[fov_id]
        roi_boxes = [processor.roi_boxes[roi_id] for roi_id in args["roi_ids"]]
        pattern = self._dmd.pattern_from_roi_boxes(
            boxes=roi_boxes,
            fill_x=args["fill_x"],
            fill_y=args["fill_y"],
            invert=args["invert"],
            warp=True,
        )
        self._dmd.display_image(img=pattern)
        self._latest_projection_pattern = np.array(pattern, copy=True)
        self._latest_projection_sequence += 1
        self._led_mngr.set_led(
            led_type=args["channel"],
            brightness=args["brightness"],
            duration=args["duration"] * 1000.0,
        )
        self.sleep(duration=args["duration"], set_live_mode=args["set_live_mode"])
        self._led_mngr.disable_led()
        return pattern

    def run(self) -> None:
        """
        Run the GUI and strategy loops until shutdown is requested.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        try:
            while not self.has_shutdown():
                self.gui_process_requests()
                if (self.strategy_has_started() and not self.strategy_has_stopped()
                        and not self.stopped() and not self.has_shutdown()):
                    self._process()
                if self.run_timeout > 0:
                    self._shutdown_event.wait(timeout=self.run_timeout)
        except BaseException as error:
            logger.exception("Automaton backend stopped after an execution failure.")
            self._fail_safe_abort(error, section=self._command_section)
            raise

    def set_cam_live_mode(self, status: bool = False) -> None:
        """
        Set camera live mode when the camera exposes a compatible method.

        Parameters
        ----------
        status
            Desired live mode state.

        Returns
        -------
        None
        """
        self._require_runtime_devices(AutomatonCommandType.LIVE_MODE, ("acq_mngr", "_camera"))
        self.acq_mngr.set_camera_live_mode(status=status)

    def dmd_calibrate(
            self,
            cfg: DmdCalibrationConfig,
            filename: str | Path | None = None,
            progress_callback: Callable[[float, str], None] | None = None,
    ) -> None:
        """
        Calibrate DMD projection through ProjectionManager.

        Parameters
        ----------
        cfg
            DMD calibration configuration.
        filename
            Optional calibration filename.

        Returns
        -------
        None
            ProjectionManager saves calibration data and updates the DMD
            calibration state.
        """
        if self.proj_mngr is None:
            raise RuntimeError("Automaton.dmd_calibrate: proj_mngr is required.")
        self.proj_mngr.dmd_calibrate(
            cfg=cfg,
            filename=filename,
            progress_callback=progress_callback,
        )

    def sleep(
            self,
            duration: float,
            set_live_mode: bool = False,
            channel: LEDType = LEDType.LED_450_NM,
            brightness: float | int = 10,
    ) -> None:
        """
        Sleep while respecting stop/shutdown events.

        Parameters
        ----------
        duration
            Duration in seconds.
        set_live_mode
            If True, enable LED/live mode during the wait when available.
        channel
            LED channel to enable during live-mode waits.
        brightness
            LED brightness for live-mode waits.

        Returns
        -------
        None
        """
        if duration < 0:
            raise ValueError(f"Automaton.sleep: duration must be non-negative, received {duration}.")
        end = time.perf_counter() + duration
        if set_live_mode:
            self._require_runtime_devices(AutomatonCommandType.WAIT, ("acq_mngr", "_camera", "_led_mngr"))
            self._led_mngr.set_led(led_type=channel, brightness=brightness)
            self.set_cam_live_mode(status=True)
        while time.perf_counter() < end and not self.stopped() and not self.has_shutdown():
            self.gui_process_requests()
            if self.strategy_has_started() and self.strategy_has_stopped():
                break
            time.sleep(min(0.01, max(0.0, end - time.perf_counter())))
        if set_live_mode:
            self._led_mngr.disable_led()
            self.set_cam_live_mode(status=False)

    def save_state(self, filename_suffix: str = "") -> None:
        """
        Placeholder for future state persistence.

        Parameters
        ----------
        filename_suffix
            Requested filename suffix.

        Returns
        -------
        None
        """
        logger.warning("Automaton.save_state: state persistence is not refactored yet.")

    def act_on_halt(self) -> None:
        """
        Stop active peripherals after a halt request.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        actions = [("acquisition manager", self.acq_mngr.stop)]
        if self._camera is not None and self._camera.is_initialised():
            actions.insert(
                0,
                ("camera live mode", lambda: self.acq_mngr.set_camera_live_mode(status=False)),
            )
        if self._swfocus is not None and callable(getattr(self._swfocus, "stop", None)):
            actions.append(("software focus", self._swfocus.stop))
        navigator_focus = getattr(self.focus_nav, "software_focus", None)
        if navigator_focus is not None and navigator_focus is not self._swfocus:
            actions.append(("navigator software focus", navigator_focus.stop))
        if (
                self._autofocus is not None
                and self._autofocus.is_initialised()
                and callable(getattr(self._autofocus, "unlock", None))
        ):
            actions.append(("autofocus", self._autofocus.unlock))

        errors: list[str] = []
        for name, action in actions:
            try:
                action()
            except Exception as error:
                logger.exception("Automaton.act_on_halt: failed to halt %s.", name)
                errors.append(f"{name}: {type(error).__name__}: {error}")
        if errors:
            raise RuntimeError(
                "Automaton halt completed with errors: " + "; ".join(errors)
            )

    def _cleanup_strategy_hardware(self) -> None:
        """Make strategy-controlled peripherals safe exactly once per run."""
        if self._strategy_cleanup_done:
            return
        try:
            self.act_on_halt()
        finally:
            finish_run = getattr(self.focus_nav, "finish_run", None)
            if callable(finish_run):
                finish_run()
        self._strategy_cleanup_done = True
        logger.info(
            "Strategy hardware cleanup completed: LEDs and live mode disabled; "
            "software focus stopped; hardware autofocus unlocked."
        )

    def _fail_safe_abort(
        self,
        error: BaseException,
        *,
        section: LifecycleSection,
    ) -> None:
        """Record an unexpected failure and attempt an idempotent emergency halt."""
        already_recorded = any(
            failure is error
            or (
                isinstance(failure, UnexpectedRuntimeError)
                and failure.original_error is error
            )
            for failure in self._runtime_failure_history
        )
        if not already_recorded:
            self._runtime_failure_history.append(
                UnexpectedRuntimeError(
                    lifecycle_section=section,
                    original_error=error,
                )
            )

        already_stopped = self.strategy_has_stopped() and self.stopped()
        self.stop_strategy(reason=f"execution failure during {section}")
        if already_stopped:
            return
        try:
            self.stop()
        except Exception as halt_error:
            self._runtime_failure_history.append(
                UnexpectedRuntimeError(
                    lifecycle_section=section,
                    original_error=halt_error,
                )
            )

    def shutdown(self) -> None:
        """
        Stop and finalise peripherals, then set shutdown events.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        errors: list[str] = []
        try:
            try:
                self.act_on_halt()
            except Exception as error:
                errors.append(f"halt: {type(error).__name__}: {error}")
            for device in reversed(self._iter_peripherals()):
                finalise = getattr(device, "finalise", None)
                if not callable(finalise):
                    continue
                device_name = getattr(device, "name", type(device).__name__)
                try:
                    finalise()
                except Exception as error:
                    logger.exception("Automaton.shutdown: failed to finalise %s.", device_name)
                    errors.append(f"{device_name}: {type(error).__name__}: {error}")
        finally:
            self._stop_strategy_event.set()
            self._start_strategy_event.set()
            self._stop_event.set()
            self._shutdown_event.set()
            self.focus_nav.finish_run()
        if errors:
            raise RuntimeError("Automaton shutdown completed with errors: " + "; ".join(errors))

    def start_strategy(self) -> None:
        """
        Set the strategy-start event.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self.has_shutdown():
            raise RuntimeError("Cannot start a strategy after shutdown.")
        if self.strategy_has_started() or self.strategy_has_stopped():
            raise RuntimeError("Set Strategy again to prepare a fresh run before starting.")
        if self._strategy is None:
            raise RuntimeError("Automaton.start_strategy: strategy is required.")
        if not self._strategy_is_initialised:
            raise RuntimeError("Automaton.start_strategy: strategy is not initialised.")
        focus_config = getattr(self.focus_nav, "config", None)
        if focus_config is not None:
            self.focus_nav.validate_ready()
        self._validate_strategy_command_requirements()
        preparation_errors: list[str] = []
        try:
            self._led_mngr.disable_led()
            logger.info("All LEDs disabled before strategy start.")
        except Exception as error:
            logger.exception("Failed to disable all LEDs before strategy start.")
            preparation_errors.append(f"LED shutdown: {type(error).__name__}: {error}")
        try:
            self.acq_mngr.set_camera_live_mode(status=False)
            logger.info("Camera live mode disabled before strategy start.")
        except Exception as error:
            logger.exception("Failed to disable camera live mode before strategy start.")
            preparation_errors.append(f"live-mode shutdown: {type(error).__name__}: {error}")
        if preparation_errors:
            raise RuntimeError(
                "Cannot start strategy because hardware safety preparation failed: "
                + "; ".join(preparation_errors)
            )
        focus_config = getattr(self.focus_nav, "config", None)
        if (
                self._autofocus is not None
                and focus_config is not None
                and not focus_config.use_autofocus
                and not any(self.focus_nav.effective_config(fov_id).use_autofocus
                            for fov_id in self._fovs)
        ):
            try:
                self._autofocus.unlock()
                self._autofocus.disable()
                logger.info("Hardware autofocus disabled because strategy focus management is off.")
            except Exception as error:
                raise RuntimeError(
                    "Cannot start strategy because autofocus could not be disabled: "
                    f"{type(error).__name__}: {error}"
                ) from error
        if focus_config is not None:
            self.focus_nav.prepare_run()
        self._stop_event.clear()
        self._strategy_cleanup_done = False
        self._start_strategy_event.set()
        logger.info("Strategy started: %s.", self._strategy.name())

    def strategy_has_started(self) -> bool:
        """
        Return whether the strategy-start event is set.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when strategy execution has been requested.
        """
        return self._start_strategy_event.is_set()

    def stop_strategy(self, *, reason: str = "user request") -> None:
        """
        Set the strategy-stop event.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if reason == "user request":
            logger.info("Strategy stop requested by user.")
        else:
            logger.info("Strategy stop requested: %s.", reason)
        self._stop_strategy_event.set()
        if self.strategy_has_started():
            self._cleanup_strategy_hardware()

    def strategy_has_stopped(self) -> bool:
        """
        Return whether the strategy-stop event is set.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when strategy execution should stop.
        """
        return self._stop_strategy_event.is_set()

    def stop(self) -> None:
        """
        Set the stop event and immediately halt active peripherals.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._stop_event.set()
        if any(device.is_initialised() for device in self._iter_peripherals()):
            self.act_on_halt()

    def stopped(self) -> bool:
        """
        Return whether the stop event is set.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when execution is halted.
        """
        return self._stop_event.is_set()

    def restart(self) -> None:
        """
        Clear the stop event.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._stop_event.clear()

    def has_shutdown(self) -> bool:
        """
        Return whether shutdown has been requested.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when shutdown event is set.
        """
        return self._shutdown_event.is_set()

    def is_initialised(self) -> bool:
        """
        Return whether automaton runtime state is ready for strategy execution.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when devices, fovs, and strategy are initialised.
        """
        return (
            self.devices_is_initialised()
            and self._strategy is not None
            and self._strategy_is_initialised
            and self._fov_list_is_initialised
            and all(self._fov_processors_is_initialised.values())
        )

    def get_channel_to_index(self) -> dict[LEDType, int]:
        """
        Return a copy of the LED channel index mapping.

        Parameters
        ----------
        None

        Returns
        -------
        dict[LEDType, int]
            Channel-to-index mapping.
        """
        return dict(self._channel_to_index)

    def get_next_fov_id(self, current_fov: int) -> int:
        """
        Return the next fov ID using FocusNavigator ordering.

        Parameters
        ----------
        current_fov
            Current fov ID.

        Returns
        -------
        int
            Next fov ID.
        """
        return self.focus_nav.get_next_fov_id(fov_id=current_fov)

    def get_fov_id(self) -> int:
        """
        Return the current fov ID known by FocusNavigator.

        Parameters
        ----------
        None

        Returns
        -------
        int
            Current fov ID.
        """
        return self.focus_nav.get_current_fov_id()

    def get_frame(self, fov_id: int, channel: LEDType, time_id: int = 0) -> np.ndarray:
        """
        Return one normalised frame for one fov, LED channel, and time index.

        Parameters
        ----------
        fov_id
            FoV ID.
        channel
            LED channel.
        time_id
            Frame history index. 0 is the most recent frame and 1 is the
            previous frame.

        Returns
        -------
        np.ndarray
            Normalised frame.
        """
        if fov_id not in self._all_frames:
            raise KeyError(f"Automaton.get_frame: unknown fov ID {fov_id}.")
        if not isinstance(time_id, int) or isinstance(time_id, bool):
            raise TypeError(f"Automaton.get_frame: time_id must be int, received {type(time_id)}.")
        if time_id < 0:
            raise IndexError(f"Automaton.get_frame: time_id {time_id} is out of range.")
        matching_frames = [
            frame_array
            for frame in self._all_frames[fov_id]
            for frame_array in self._frame_channel_arrays(frame=frame, channel=channel)
        ]
        if time_id >= len(matching_frames):
            raise IndexError(f"Automaton.get_frame: time_id {time_id} is out of range.")
        return normalise_frame(matching_frames[time_id])

    def get_strategy_name(self) -> str | None:
        """
        Return the current strategy class name.

        Parameters
        ----------
        None

        Returns
        -------
        str | None
            Strategy name, or None when no strategy is set.
        """
        if self._strategy is None:
            return None
        return self._strategy.name()
