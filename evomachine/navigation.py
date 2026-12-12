from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import math
import threading
import time
from typing import Any

from evomachine.coordinates import Coordinate
from evomachine.config import get_logger
from evomachine.softwarefocus import FocusCancelled, ReferenceProfile, SoftwareFocus, SoftwareFocusConfig
from evomachine.peripherals.autofocus import Autofocus
from evomachine.peripherals.stage import Stage, StageMovementCancelled
from evomachine.types import AutoFocusStatusType, FocusMode, FocusStatusType, UNKNOWN_FOV_ID
from evomachine.utils import validate_dataclass_fields

logger = get_logger(name=__name__)


class _FocusNavigationCancelled(RuntimeError):
    """Internal control flow used to leave a cancelled focus workflow safely."""


@dataclass
class FovConfig:
    """Focus policy and optional focus configs for one field of view."""

    lock_autofocus_during_arrival_move: bool = True
    "If True, keep autofocus locked while moving to this fov."
    lock_autofocus_on_fov: bool = True
    "If True, lock autofocus after arriving and any requested focus setup."
    lock_autofocus_during_departure_move: bool = True
    "If True, keep autofocus locked while moving away from this fov."
    run_software_focus_on_arrival: bool = False
    "If True, run software focus after arriving and before autofocus locking."
    software_focus_config: SoftwareFocusConfig | None = None
    "Optional fov-specific SoftwareFocusConfig."
    autofocus_initialise_config: Any | None = None
    "Optional binding-specific autofocus config for this fov."

    focus_mode: FocusMode | None = None
    navigator_config: FocusNavigatorConfig | None = None

    def __post_init__(self) -> None:
        validate_dataclass_fields(
            dataclass_name="FovConfig",
            checks=[
                (self.lock_autofocus_during_arrival_move, bool),
                (self.lock_autofocus_on_fov, bool),
                (self.lock_autofocus_during_departure_move, bool),
                (self.run_software_focus_on_arrival, bool),
                (self.software_focus_config, [SoftwareFocusConfig, None]),
            ],
        )


@dataclass
class FocusNavigatorConfig:
    """Runtime configuration for FocusNavigator movement and recovery behavior."""

    use_autofocus: bool = False
    "If True, manage autofocus lock state during movement and focus checks."
    refocus: bool = True
    "If True, attempt focus recovery after autofocus lock loss."
    refocus_using_software_focus: bool = True
    "If True, use SoftwareFocus before reinitialising autofocus during recovery."
    refocus_on_all_fovs: bool = False
    "If True, try software focus recovery across all registered fovs."
    max_refocus_trials: int = 10
    "Maximum number of lock-loss recovery attempts before raising."
    out_of_focus_wait_s: float = 60
    "Maximum seconds to poll OUT_OF_FOCUS before warning and continuing."
    out_of_focus_poll_interval_s: float = 2
    "Seconds between autofocus status polls while outside focus tolerance."
    post_autofocus_wait_s: float = 3
    "Seconds to wait after autofocus initialisation/lock commands."
    post_move_wait_s: float = 1
    "Seconds to wait after move-time software focus before reinitialising autofocus."
    toggle_autofocus_on_channel_change: bool = True
    "If True, unlock/refocus when moving between fovs with different channel IDs."
    autofocus_initialise_config: Any | None = None
    "Optional binding-specific autofocus config passed to Autofocus.initialise_autofocus."
    default_fov_config: FovConfig = field(default_factory=FovConfig)
    "Default per-fov focus policy used when no fov-specific override is provided."
    initialise_from_first_fov_z: bool = False
    focus_mode: FocusMode = FocusMode.STANDARD
    "Select existing focus policies or software-only reference-profile registration."

    def __post_init__(self) -> None:
        validate_dataclass_fields(
            dataclass_name="FocusNavigatorConfig",
            checks=[
                (self.use_autofocus, bool),
                (self.refocus, bool),
                (self.refocus_using_software_focus, bool),
                (self.refocus_on_all_fovs, bool),
                (self.toggle_autofocus_on_channel_change, bool),
                (self.default_fov_config, FovConfig),
                (self.focus_mode, FocusMode),
                (self.initialise_from_first_fov_z, bool),
            ],
        )
        if self.focus_mode == FocusMode.REFERENCE_PROFILE and self.use_autofocus:
            raise ValueError("Reference-profile mode requires use_autofocus=False.")
        if not isinstance(self.max_refocus_trials, int) or isinstance(self.max_refocus_trials, bool):
            raise TypeError(
                f"FocusNavigatorConfig: max_refocus_trials must be int, received {type(self.max_refocus_trials)}."
            )
        if self.max_refocus_trials < 1:
            raise ValueError(
                f"FocusNavigatorConfig: max_refocus_trials must be positive, received {self.max_refocus_trials}."
            )
        for field_name in ("out_of_focus_wait_s", "out_of_focus_poll_interval_s",
                           "post_autofocus_wait_s", "post_move_wait_s"):
            value = getattr(self, field_name)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise TypeError(f"FocusNavigatorConfig: {field_name} must be numeric, received {type(value)}.")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"FocusNavigatorConfig: {field_name} must be finite and non-negative, received {value}.")
            if field_name == "out_of_focus_poll_interval_s" and value == 0:
                raise ValueError("FocusNavigatorConfig: out_of_focus_poll_interval_s must be positive.")
            setattr(self, field_name, float(value))


@dataclass(frozen=True)
class NavigationPositionRecord:
    """Measured position and focus state at a strategy navigation event."""

    timestamp: float
    fov_id: int
    coordinate: Coordinate
    autofocus_status: AutoFocusStatusType | None
    is_locked: bool
    reason: str


@dataclass
class _StrategyFocusRun:
    """Run-local bookkeeping, separate from saved global and FoV settings."""

    reuse_startup_lock: bool
    retain_startup_settings: bool
    global_autofocus_config: Any
    first_move: bool = True


@dataclass
class FocusNavigatorFovRecord:
    """Tracked focus/navigation state and latest outcome for one fov ID."""

    fov_id: int
    "FoV ID for the navigation record."
    coordinate: Coordinate
    "Last full coordinate known for this fov."
    fov_config: FovConfig
    "Per-fov focus policy and optional configs."
    is_locked: bool = False
    "Whether autofocus is locked after the latest operation."
    refocusing: bool = False
    "Whether focus recovery was attempted during the latest operation."
    software_focus_status: FocusStatusType = FocusStatusType.UNKNOWN
    "Software focus status from the latest operation, or UNKNOWN when not run."
    skipped: bool = False
    "True when this fov should be skipped by experiment execution."
    skip_reason: str | None = None
    "Human-readable reason for skipping this fov."
    max_refocus_trials_reached: bool = False
    "True when recovery failed because the configured trial limit was reached."
    z_time_series: list[tuple[float | int | None, float, bool]] = field(default_factory=list)
    "History of recorded Z coordinate, timestamp, and autofocus locked state."
    position_history: list[NavigationPositionRecord] = field(default_factory=list)
    "Full measured coordinates recorded during the latest strategy run."

    def __post_init__(self) -> None:
        validate_dataclass_fields(
            dataclass_name="FocusNavigatorFovRecord",
            checks=[
                (self.coordinate, Coordinate),
                (self.fov_config, FovConfig),
                (self.is_locked, bool),
                (self.refocusing, bool),
                (self.software_focus_status, FocusStatusType),
                (self.skipped, bool),
                (self.skip_reason, [str, None]),
                (self.max_refocus_trials_reached, bool),
                (self.z_time_series, list),
                (self.position_history, list),
            ],
        )
        if not isinstance(self.fov_id, int) or isinstance(self.fov_id, bool):
            raise TypeError("FocusNavigatorFovRecord: fov_id must be int.")


class FocusNavigator:
    """Coordinate fov movement, autofocus state, and software focus recovery."""

    def __init__(
            self,
            stage: Stage,
            autofocus: Autofocus | None = None,
            software_focus: SoftwareFocus | None = None,
            config: FocusNavigatorConfig | None = None,
            sleep_func: Callable[[float], None] = time.sleep,
            time_func: Callable[[], float] = time.time,
            monotonic_func: Callable[[], float] = time.monotonic,
    ):
        """
        Initialise a focus navigator.

        Parameters
        ----------
        stage
            Stage used for fov movement and coordinate readback.
        autofocus
            Optional autofocus peripheral used when config.use_autofocus is True.
        software_focus
            Optional SoftwareFocus object used for focus recovery scans.
        config
            Optional FocusNavigatorConfig. Defaults are used when omitted.
        sleep_func
            Function used for wait periods, injected for tests.
        time_func
            Function used to timestamp Z records, injected for tests.
        monotonic_func
            Monotonic clock used to bound autofocus settling waits.

        Returns
        -------
        None
        """
        if not isinstance(stage, Stage):
            raise TypeError(f"FocusNavigator.__init__: stage must be Stage, received {type(stage)}.")
        if autofocus is not None and not isinstance(autofocus, Autofocus):
            raise TypeError(
                f"FocusNavigator.__init__: autofocus must be Autofocus or None, received {type(autofocus)}."
            )
        self.stage: Stage = stage
        self.autofocus: Autofocus | None = autofocus
        self.software_focus: SoftwareFocus | None = software_focus
        focus_acquisition = getattr(software_focus, "acquisition_manager", None)
        if focus_acquisition is not None and focus_acquisition.stage is not stage:
            raise ValueError("FocusNavigator and software_focus must share the same stage.")
        self.config: FocusNavigatorConfig = config if config is not None else FocusNavigatorConfig()
        if not isinstance(self.config, FocusNavigatorConfig):
            raise TypeError(
                f"FocusNavigator.__init__: config must be FocusNavigatorConfig or None, received {type(config)}."
            )
        if not callable(sleep_func):
            raise TypeError(f"FocusNavigator.__init__: sleep_func must be callable, received {type(sleep_func)}.")
        if not callable(time_func):
            raise TypeError(f"FocusNavigator.__init__: time_func must be callable, received {type(time_func)}.")
        if not callable(monotonic_func):
            raise TypeError("FocusNavigator.__init__: monotonic_func must be callable.")
        self._sleep_func = sleep_func
        self._time_func = time_func
        self._monotonic_func = monotonic_func
        self._fov_states: dict[int, FocusNavigatorFovRecord] = {}
        self._fov_order: list[int] = []
        self._current_fov_id: int | None = None
        self._num_refocus: int = 0
        self._active_autofocus_initialise_config: Any | None = None
        self.standard_config: FocusNavigatorConfig | None = None
        self._execution_config: FocusNavigatorConfig | None = None
        self._initial_focus_prepared = False
        self.review_reference: Callable | None = None
        self.last_software_focus: SoftwareFocus | None = None
        self._strategy_run: _StrategyFocusRun | None = None
        self.last_coordinate: Coordinate | None = None

    def update_config(self, config: FocusNavigatorConfig) -> None:
        if not isinstance(config, FocusNavigatorConfig):
            raise TypeError("config must be FocusNavigatorConfig.")
        previous = self.config
        self.config = config
        try:
            if self._fov_states:
                self._register_stage_fovs()
        except Exception:
            self.config = previous
            raise

    def effective_config(self, fov_id: int) -> FocusNavigatorConfig:
        fov = self._fov_states[fov_id].fov_config
        mode = fov.focus_mode if fov.focus_mode is not None else self.config.focus_mode
        base = fov.navigator_config or (self.standard_config if mode == FocusMode.STANDARD else None) or self.config
        return replace(base, focus_mode=mode,
                       use_autofocus=False if mode == FocusMode.REFERENCE_PROFILE else base.use_autofocus)

    @property
    def _workflow_config(self) -> FocusNavigatorConfig:
        return self._execution_config or self.config

    @contextmanager
    def _for_fov(self, fov_id: int):
        previous = self._execution_config
        self._execution_config = self.effective_config(fov_id)
        try:
            yield
        finally:
            self._execution_config = previous

    def _register_stage_fovs(self) -> None:
        owns_z = any(self.effective_config(fov_id).use_autofocus or
                     self.effective_config(fov_id).focus_mode == FocusMode.REFERENCE_PROFILE
                     for fov_id in self._fov_states)
        coordinates = {fov_id: self._stage_registration_coordinate(state.coordinate, owns_z)
                       for fov_id, state in self._fov_states.items()}
        if not self.stage.set_fov_id_to_coordinate(coordinates, use_autofocus=owns_z):
            raise RuntimeError("Stage rejected coordinates for the selected focus modes.")

    def prepare_run(self) -> None:
        """Start strategy recording and adopt an existing lock without recalibration."""
        self._initial_focus_prepared = False
        self._active_autofocus_initialise_config = None
        uses_hardware_focus = any(self.effective_config(fov_id).use_autofocus
                                  for fov_id in self._fov_states)
        reuse_lock = bool(uses_hardware_focus and self.autofocus is not None
                          and self.autofocus.is_locked())
        global_config = (self.standard_config or self.config).autofocus_initialise_config
        if global_config is None:
            global_config = getattr(self.autofocus, "tiger_config", None)
        self._strategy_run = _StrategyFocusRun(reuse_lock, reuse_lock, deepcopy(global_config))
        self.last_coordinate = None
        for state in self._fov_states.values():
            state.position_history.clear()
        if self.review_reference is not None:
            if self.software_focus is not None:
                self.software_focus.clear_reference()
                self.software_focus.clear_fov_references()

    def finish_run(self) -> None:
        """End strategy-only recording while retaining the completed history."""
        self._strategy_run = None

    def reference_for_fov(self, fov_id: int) -> SoftwareFocus:
        base = self._require_reference_focus()
        config = self._fov_states[fov_id].fov_config.software_focus_config
        return base.reference_for_fov(fov_id, config=config)

    def stop_reference_focus(self) -> None:
        for focus in (self.software_focus, self.last_software_focus):
            if focus is not None:
                focus.stop()

    def _require_reference_focus(self) -> SoftwareFocus:
        if self.software_focus is None:
            raise RuntimeError("Reference-profile mode requires a software_focus component.")
        return self.software_focus

    def validate_ready(self) -> None:
        ids = [fov_id for fov_id in self._fov_states
               if self.effective_config(fov_id).focus_mode == FocusMode.REFERENCE_PROFILE]
        if not ids and self.config.focus_mode == FocusMode.REFERENCE_PROFILE:
            if self._require_reference_focus().reference is None and self.review_reference is None:
                raise RuntimeError("Capture, inspect and accept a reference before starting.")
        for fov_id in ids:
            focus = self.reference_for_fov(fov_id)
            if focus.reference is None and self.review_reference is None:
                raise RuntimeError("Capture, inspect and accept a reference before starting.")
            if focus.reference is None and self._fov_states[fov_id].coordinate.z is None:
                raise RuntimeError(f"FoV {fov_id} needs a saved initial focal Z.")

    def invalidate_hardware_focus(self) -> None:
        self._active_autofocus_initialise_config = object()

    def _disable_reference_autofocus(self) -> None:
        if self.autofocus is not None:
            if self.autofocus.is_locked():
                self.autofocus.unlock()
            self.autofocus.disable()
            self._active_autofocus_initialise_config = None

    def calibrate_reference(self, stop_event: threading.Event | None = None) -> ReferenceProfile:
        """Capture a candidate reference at the manually selected Z for plot review."""
        if self.config.focus_mode != FocusMode.REFERENCE_PROFILE:
            raise RuntimeError("Select reference-profile mode before calibrating.")
        focus = self._require_reference_focus()
        self._check_cancelled(stop_event)
        self._disable_reference_autofocus()
        return focus.calibrate(stop_event=stop_event)

    def accept_reference(self) -> ReferenceProfile:
        """Accept the candidate after the caller has inspected its plot."""
        return self._require_reference_focus().accept_reference()

    def initialise_fovs(
            self,
            fov_id_to_coordinate: dict[int, Coordinate],
            use_autofocus: bool | None = None,
            fov_configs: dict[int, FovConfig] | None = None,
    ) -> None:
        """
        Store full fov coordinates and register stage movement coordinates.

        Parameters
        ----------
        fov_id_to_coordinate
            Mapping from fov ID to full or XY-only Coordinate.
        use_autofocus
            Optional override for whether stage registrations omit Z values.
        fov_configs
            Optional per-fov focus policy overrides. Omitted fovs use the
            navigator default fov config.

        Returns
        -------
        None
        """
        if not isinstance(fov_id_to_coordinate, dict) or not fov_id_to_coordinate:
            raise TypeError("FocusNavigator.initialise_fovs: fov_id_to_coordinate must be a non-empty dict.")
        autofocus_enabled = self.config.use_autofocus if use_autofocus is None else self._validate_bool(
            value=use_autofocus,
            name="use_autofocus",
        )
        if autofocus_enabled != self.config.use_autofocus:
            self.config = replace(self.config, use_autofocus=autofocus_enabled)
        focus_controls_z = autofocus_enabled or self.config.focus_mode == FocusMode.REFERENCE_PROFILE
        if fov_configs:
            focus_controls_z = focus_controls_z or any(
                f.focus_mode == FocusMode.REFERENCE_PROFILE or
                (f.navigator_config is not None and f.navigator_config.use_autofocus)
                for f in fov_configs.values())
        if fov_configs is not None and not isinstance(fov_configs, dict):
            raise TypeError("FocusNavigator.initialise_fovs: fov_configs must be dict[int, FovConfig] or None.")
        states: dict[int, FocusNavigatorFovRecord] = {}
        stage_fovs: dict[int, Coordinate] = {}
        software_focus_configs: dict[int, SoftwareFocusConfig] = {}
        for fov_id, coordinate in fov_id_to_coordinate.items():
            if not isinstance(fov_id, int) or isinstance(fov_id, bool):
                raise TypeError("FocusNavigator.initialise_fovs: every fov ID must be int.")
            if not isinstance(coordinate, Coordinate):
                raise TypeError("FocusNavigator.initialise_fovs: every coordinate must be Coordinate.")
            fov_config = self._fov_config_for_id(fov_id=fov_id, fov_configs=fov_configs)
            states[fov_id] = FocusNavigatorFovRecord(
                fov_id=fov_id,
                coordinate=coordinate.copy(),
                fov_config=fov_config,
            )
            if fov_config.software_focus_config is not None:
                software_focus_configs[fov_id] = fov_config.software_focus_config
            stage_fovs[fov_id] = self._stage_registration_coordinate(
                coordinate=coordinate,
                use_autofocus=focus_controls_z,
            )
        if fov_configs is not None:
            unknown_fov_ids = [fov_id for fov_id in fov_configs if fov_id not in fov_id_to_coordinate]
            if unknown_fov_ids:
                raise KeyError(f"FocusNavigator.initialise_fovs: unknown config fov IDs {unknown_fov_ids}.")
        if not self.stage.set_fov_id_to_coordinate(
                fov_id_to_coordinate=stage_fovs,
                use_autofocus=focus_controls_z,
        ):
            raise RuntimeError("FocusNavigator.initialise_fovs: stage rejected fov coordinates.")
        self._fov_states = states
        self._fov_order = list(fov_id_to_coordinate)
        self._current_fov_id = None
        self._num_refocus = 0
        self._active_autofocus_initialise_config = None
        self._initial_focus_prepared = False
        clear_fov_references = getattr(self.software_focus, "clear_fov_references", None)
        if callable(clear_fov_references):
            clear_fov_references()
        if self.software_focus is not None:
            initialise_fovs = getattr(self.software_focus, "initialise_fovs", None)
            if callable(initialise_fovs):
                initialise_fovs(
                    fov_ids=list(self._fov_order),
                    fov_configs=software_focus_configs or None,
                )

    def move(self, fov_id: int, manage_focus: bool = True,
             stop_event: threading.Event | None = None) -> FocusNavigatorFovRecord:
        self._require_fov(fov_id)
        with self._for_fov(fov_id):
            if self._strategy_run is not None:
                with self.stage.motion_only_wait(stop_event):
                    return self._move_configured(fov_id, manage_focus, stop_event)
            return self._move_configured(fov_id, manage_focus, stop_event)

    def _move_configured(
            self,
            fov_id: int,
            manage_focus: bool = True,
            stop_event: threading.Event | None = None,
    ) -> FocusNavigatorFovRecord:
        """
        Move to a registered fov and optionally manage focus afterwards.

        Parameters
        ----------
        fov_id
            Registered fov ID to move to.
        manage_focus
            If True, run manage_focus after movement.
        stop_event
            Optional cancellation event checked at safe workflow boundaries.

        Returns
        -------
        FocusNavigatorFovRecord
            Navigation result after movement and optional focus management.
        """
        self._require_fov(fov_id=fov_id)
        if not isinstance(manage_focus, bool):
            raise TypeError(f"FocusNavigator.move: manage_focus must be bool, received {type(manage_focus)}.")
        try:
            self._check_cancelled(stop_event)
            run = self._strategy_run
            if run is not None and run.first_move:
                run.first_move = False
                if run.reuse_startup_lock and self._workflow_config.use_autofocus:
                    self._initial_focus_prepared = True
                    policy = self._fov_states[fov_id].fov_config
                    conflicts = (
                        self._workflow_config.initialise_from_first_fov_z
                        or policy.run_software_focus_on_arrival
                        or not policy.lock_autofocus_during_arrival_move
                        or not policy.lock_autofocus_on_fov
                        or self._autofocus_initialise_config_for_fov(fov_id) is not None
                    )
                    log = logger.warning if conflicts else logger.info
                    log("First strategy FoV %s: preserving the existing CRISP lock and settings; "
                        "bypassing first-arrival focus setup and saved Z.", fov_id)
                    self._move_stage(
                        self._stage_registration_coordinate(self._fov_states[fov_id].coordinate, True),
                        fov_id,
                    )
                    self._current_fov_id = fov_id
                    self._check_cancelled(stop_event)
                    if manage_focus:
                        return self.manage_focus(fov_id, stop_event=stop_event)
                    return self._result(fov_id, self._autofocus_is_locked(default=False), False, FocusStatusType.UNKNOWN)
                run.retain_startup_settings = False
            if self._workflow_config.focus_mode == FocusMode.REFERENCE_PROFILE:
                focus = self.reference_for_fov(fov_id)
                if manage_focus and focus.reference is None:
                    if self.review_reference is None:
                        self.validate_ready()
                    self._disable_reference_autofocus()
                    target = self._fov_states[fov_id].coordinate.copy()
                    if target.z is None:
                        raise RuntimeError("Initial reference calibration needs a saved focal Z.")
                    self._move_stage(target, fov_id)
                    self._current_fov_id = fov_id
                    profile = focus.calibrate(stop_event=stop_event)
                    if not self.review_reference(profile, fov_id, stop_event):
                        raise FocusCancelled("Reference rejected.")
                    focus.accept_reference()
                self._disable_reference_autofocus()
                self._move_stage(
                    self._stage_registration_coordinate(self._fov_states[fov_id].coordinate, True), fov_id,
                )
                self._current_fov_id = fov_id
                self._initial_focus_prepared = True
                self._check_cancelled(stop_event)
                if manage_focus:
                    return self.manage_focus(fov_id=fov_id, stop_event=stop_event)
                return self._result(fov_id, False, False, FocusStatusType.UNKNOWN)
            if not self._workflow_config.use_autofocus:
                self._disable_reference_autofocus()
            if not self._initial_focus_prepared:
                if self._workflow_config.initialise_from_first_fov_z:
                    self._disable_reference_autofocus()
                    self._move_stage(self._fov_states[fov_id].coordinate.copy(), fov_id)
                    self.invalidate_hardware_focus()
                self._initial_focus_prepared = True
            self._prepare_for_departure(target_fov_id=fov_id)
            self._check_cancelled(stop_event)
            if self._should_toggle_autofocus(target_fov_id=fov_id):
                arrival_status = self._move_with_autofocus_toggle(fov_id=fov_id, stop_event=stop_event)
            else:
                target = self._stage_registration_coordinate(
                    self._fov_states[fov_id].coordinate, self._workflow_config.use_autofocus)
                self._move_stage(target, fov_id)
                self._current_fov_id = fov_id
                self._check_cancelled(stop_event)
                arrival_status = self._handle_arrival(fov_id=fov_id, stop_event=stop_event)
            self._check_cancelled(stop_event)
            self._current_fov_id = fov_id
            if manage_focus:
                result = self.manage_focus(fov_id=fov_id, stop_event=stop_event)
                if result.software_focus_status == FocusStatusType.UNKNOWN:
                    result.software_focus_status = arrival_status
                return result
            return self._result(
                fov_id=fov_id,
                is_locked=self._autofocus_is_locked(default=False),
                refocusing=False,
                software_focus_status=arrival_status,
            )
        except (_FocusNavigationCancelled, FocusCancelled):
            current_fov_id = (
                fov_id if self._current_fov_id is None else self._current_fov_id
            )
            return self._result(
                fov_id=current_fov_id,
                is_locked=self._autofocus_is_locked(default=False),
                refocusing=False,
                software_focus_status=FocusStatusType.UNKNOWN,
                skipped=True,
                skip_reason="Focus navigation cancelled.",
            )

    def manage_focus(self, fov_id: int, refocus_on_all_fovs: bool | None = None,
                     stop_event: threading.Event | None = None) -> FocusNavigatorFovRecord:
        self._require_fov(fov_id)
        with self._for_fov(fov_id):
            return self._manage_focus_configured(fov_id, refocus_on_all_fovs, stop_event)

    def _manage_focus_configured(
            self,
            fov_id: int,
            refocus_on_all_fovs: bool | None = None,
            stop_event: threading.Event | None = None,
    ) -> FocusNavigatorFovRecord:
        """
        Check autofocus state and recover focus when configured to do so.

        Parameters
        ----------
        fov_id
            Current registered fov ID.
        refocus_on_all_fovs
            Optional override for config.refocus_on_all_fovs.
        stop_event
            Optional cancellation event checked at safe workflow boundaries.

        Returns
        -------
        FocusNavigatorFovRecord
            Focus management result.
        """
        self._require_fov(fov_id=fov_id)
        self._check_cancelled(stop_event)
        if refocus_on_all_fovs is not None:
            refocus_on_all_fovs = self._validate_bool(
                value=refocus_on_all_fovs,
                name="refocus_on_all_fovs",
            )
        self._current_fov_id = fov_id
        if self._workflow_config.focus_mode == FocusMode.REFERENCE_PROFILE:
            focus = self.reference_for_fov(fov_id)
            if focus.reference is None:
                raise RuntimeError("Accept the reference before focusing.")
            self._disable_reference_autofocus()
            shared = focus is self.software_focus
            if shared and focus.reference_config.allow_peak_reset:
                local = SoftwareFocus(focus.acquisition_manager, focus.config)
                local.reference = focus.reference
                local.process_events = focus.process_events
                focus = local
            self.last_software_focus = focus
            result = focus.run(fov_id=fov_id, stop_event=stop_event)
            if shared and result.reference_reset:
                self.software_focus.set_reference_for_fov(fov_id, focus)
            self.last_software_focus = focus
            self._check_cancelled(stop_event)
            succeeded = result.focus_status == FocusStatusType.IN_FOCUS
            if succeeded:
                self._record_current_z(fov_id=fov_id, is_locked=False)
            return self._result(
                fov_id, False, result.recovery_attempted, result.focus_status,
                skipped=not succeeded, skip_reason=result.failure_reason,
            )
        if not self._workflow_config.use_autofocus:
            self._record_current_z(fov_id=fov_id, is_locked=False)
            return self._result(
                fov_id=fov_id,
                is_locked=False,
                refocusing=False,
                software_focus_status=FocusStatusType.UNKNOWN,
            )
        self._require_autofocus()
        status = self._wait_for_focus(fov_id, stop_event)
        if self.autofocus.is_locked():
            self._record_current_z(fov_id=fov_id, is_locked=True, status=status)
            return self._result(
                fov_id=fov_id,
                is_locked=True,
                refocusing=False,
                software_focus_status=FocusStatusType.UNKNOWN,
            )
        if not self._workflow_config.refocus:
            raise RuntimeError("FocusNavigator.manage_focus: autofocus lock lost and refocus is disabled.")
        if self._num_refocus >= self._workflow_config.max_refocus_trials:
            self._record_current_z(fov_id=fov_id, is_locked=False)
            return self._result(
                fov_id=fov_id,
                is_locked=False,
                refocusing=True,
                software_focus_status=FocusStatusType.UNKNOWN,
                skipped=True,
                skip_reason=(
                    "FocusNavigator.manage_focus: maximum refocus trials reached "
                    f"({self._workflow_config.max_refocus_trials})."
                ),
                max_refocus_trials_reached=True,
            )
        self._num_refocus += 1
        self.autofocus.unlock()
        try:
            if self._workflow_config.refocus_using_software_focus:
                software_focus_status = self._recover_with_software_focus(
                    original_fov_id=fov_id,
                    refocus_on_all_fovs=(
                        self._workflow_config.refocus_on_all_fovs
                        if refocus_on_all_fovs is None
                        else refocus_on_all_fovs
                    ),
                    stop_event=stop_event,
                )
            else:
                software_focus_status = FocusStatusType.UNKNOWN
                self._recover_with_previous_fov(
                    original_fov_id=fov_id,
                    stop_event=stop_event,
                )
        except _FocusNavigationCancelled:
            raise
        except RuntimeError as exc:
            self._record_current_z(fov_id=fov_id, is_locked=False)
            if self._num_refocus >= self._workflow_config.max_refocus_trials:
                return self._result(
                    fov_id=fov_id,
                    is_locked=False,
                    refocusing=True,
                    software_focus_status=FocusStatusType.UNKNOWN,
                    skipped=True,
                    skip_reason=str(exc),
                    max_refocus_trials_reached=True,
                )
            raise
        status = self._wait_for_focus(fov_id, stop_event)
        self._record_current_z(fov_id=fov_id, is_locked=self._autofocus_is_locked(default=False), status=status)
        return self._result(
            fov_id=fov_id,
            is_locked=self._autofocus_is_locked(default=False),
            refocusing=True,
            software_focus_status=software_focus_status,
        )

    def reset_refocus_count(self) -> None:
        """
        Reset the refocus trial counter.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._num_refocus = 0

    def get_fov_state(self, fov_id: int) -> FocusNavigatorFovRecord:
        """
        Return tracked state for one fov.

        Parameters
        ----------
        fov_id
            Registered fov ID to retrieve.

        Returns
        -------
        FocusNavigatorFovRecord
            Tracked fov state.
        """
        self._require_fov(fov_id=fov_id)
        return self._fov_states[fov_id]

    def update_fov_config(self, fov_id: int, fov_config: FovConfig) -> FocusNavigatorFovRecord:
        """
        Replace the focus policy for one registered fov.

        Parameters
        ----------
        fov_id
            Registered FoV ID to update.
        fov_config
            Replacement focus policy.

        Returns
        -------
        FocusNavigatorFovRecord
            Updated FoV record.
        """
        self._require_fov(fov_id=fov_id)
        if not isinstance(fov_config, FovConfig):
            raise TypeError(f"FocusNavigator.update_fov_config: fov_config must be FovConfig, received {type(fov_config)}.")
        self._fov_states[fov_id].fov_config = fov_config
        remove_reference = getattr(self.software_focus, "remove_reference_for_fov", None)
        if callable(remove_reference):
            remove_reference(fov_id)
        self._register_stage_fovs()
        if fov_config.software_focus_config is not None and self.software_focus is not None:
            update_config = getattr(self.software_focus, "update_config", None)
            if callable(update_config):
                update_config(config=fov_config.software_focus_config, fov_id=fov_id)
        return self._fov_states[fov_id]

    def get_next_fov_id(self, fov_id: int) -> int:
        """
        Return the next registered fov ID, wrapping at the end.

        Parameters
        ----------
        fov_id
            Current registered fov ID.

        Returns
        -------
        int
            Next registered fov ID.
        """
        self._require_fov(fov_id=fov_id)
        index = self._fov_order.index(fov_id)
        return self._fov_order[(index + 1) % len(self._fov_order)]

    def get_current_fov_id(self) -> int:
        """
        Return the current registered fov ID, or UNKNOWN_FOV_ID before movement.

        Parameters
        ----------
        None

        Returns
        -------
        int
            Current fov ID, or UNKNOWN_FOV_ID when no fov has been established.
        """
        if self._current_fov_id is None:
            return UNKNOWN_FOV_ID
        return self._current_fov_id

    @staticmethod
    def _validate_bool(value: bool, name: str) -> bool:
        """
        Return a validated boolean value.

        Parameters
        ----------
        value
            Candidate boolean value.
        name
            Field name used in error messages.

        Returns
        -------
        bool
            Validated value.
        """
        if not isinstance(value, bool):
            raise TypeError(f"FocusNavigator: {name} must be bool, received {type(value)}.")
        return value

    def _fov_config_for_id(
            self,
            fov_id: int,
            fov_configs: dict[int, FovConfig] | None,
    ) -> FovConfig:
        """
        Return the focus policy for one fov.

        Parameters
        ----------
        fov_id
            Registered fov ID.
        fov_configs
            Optional per-fov focus policies.

        Returns
        -------
        FovConfig
            Per-fov override or navigator default.
        """
        if fov_configs is None or fov_id not in fov_configs:
            return self._workflow_config.default_fov_config
        fov_config = fov_configs[fov_id]
        if not isinstance(fov_config, FovConfig):
            raise TypeError("FocusNavigator.initialise_fovs: every fov config must be FovConfig.")
        return fov_config

    @staticmethod
    def _stage_registration_coordinate(coordinate: Coordinate, use_autofocus: bool) -> Coordinate:
        """
        Return the coordinate registered with Stage for one navigator fov.

        Parameters
        ----------
        coordinate
            Full coordinate stored by the navigator.
        use_autofocus
            If True, omit Z because autofocus owns focus height.

        Returns
        -------
        Coordinate
            Coordinate passed to Stage.set_fov_id_to_coordinate.
        """
        if use_autofocus:
            return Coordinate(
                x=coordinate.x,
                y=coordinate.y,
                z=None,
                channel_id=coordinate.get_channel_id(),
            )
        return coordinate.copy()

    def _require_fov(self, fov_id: int) -> None:
        """
        Raise if a fov ID is not registered.

        Parameters
        ----------
        fov_id
            FoV ID to validate.

        Returns
        -------
        None
        """
        if not isinstance(fov_id, int) or isinstance(fov_id, bool):
            raise TypeError(f"FocusNavigator: fov_id must be int, received {type(fov_id)}.")
        if fov_id not in self._fov_states:
            raise KeyError(f"FocusNavigator: unknown fov ID {fov_id}.")

    def _require_autofocus(self) -> Autofocus:
        """
        Return the configured autofocus peripheral or raise.

        Parameters
        ----------
        None

        Returns
        -------
        Autofocus
            Configured autofocus peripheral.
        """
        if self.autofocus is None:
            raise RuntimeError("FocusNavigator: autofocus is required when use_autofocus is True.")
        return self.autofocus

    def _require_software_focus(self) -> SoftwareFocus:
        """
        Return the configured software focus object or raise.

        Parameters
        ----------
        None

        Returns
        -------
        SoftwareFocus
            SoftwareFocus object exposing run(fov_id=...).
        """
        if self.software_focus is None:
            raise RuntimeError("FocusNavigator: software_focus is required for software focus recovery.")
        run = getattr(self.software_focus, "run", None)
        if not callable(run):
            raise RuntimeError("FocusNavigator: software_focus must expose a callable run method.")
        return self.software_focus

    def _prepare_for_departure(self, target_fov_id: int) -> None:
        """
        Apply the current fov departure focus policy before movement.

        Parameters
        ----------
        target_fov_id
            Registered fov ID that will be moved to.

        Returns
        -------
        None
        """
        if self._current_fov_id is None or self._current_fov_id == target_fov_id:
            return
        if not self._workflow_config.use_autofocus or self.autofocus is None:
            return
        current_config = self._fov_states[self._current_fov_id].fov_config
        if not current_config.lock_autofocus_during_departure_move and self.autofocus.is_locked():
            self.autofocus.unlock()

    def _handle_arrival(
            self,
            fov_id: int,
            stop_event: threading.Event | None = None,
    ) -> FocusStatusType:
        """
        Apply target fov arrival focus policy after movement.

        Parameters
        ----------
        fov_id
            Registered fov ID that has just been reached.
        stop_event
            Optional cancellation event checked between arrival actions.

        Returns
        -------
        FocusStatusType
            Software focus status from arrival focus, or UNKNOWN when not run.
        """
        fov_config = self._fov_states[fov_id].fov_config
        self._check_cancelled(stop_event)
        if (
                self._workflow_config.use_autofocus
                and self.autofocus is not None
                and not fov_config.lock_autofocus_during_arrival_move
                and self.autofocus.is_locked()
        ):
            self.autofocus.unlock()
        software_focus_status = FocusStatusType.UNKNOWN
        if fov_config.run_software_focus_on_arrival:
            if self.autofocus is not None and self.autofocus.is_locked():
                self.autofocus.unlock()
            software_focus_status = self._run_software_focus(
                fov_id=fov_id,
                stop_event=stop_event,
            )
            self._check_cancelled(stop_event)
            if software_focus_status != FocusStatusType.IN_FOCUS:
                raise RuntimeError(
                    f"FocusNavigator.move: software focus failed with status {software_focus_status}."
                )
            self._update_recorded_z(fov_id=fov_id)
            self._wait(self._workflow_config.post_move_wait_s, stop_event=stop_event)
        reinitialised = False
        if self._workflow_config.use_autofocus:
            if software_focus_status == FocusStatusType.IN_FOCUS:
                self._active_autofocus_initialise_config = object()
                if self._strategy_run is not None:
                    self._strategy_run.retain_startup_settings = False
            reinitialised = self._ensure_autofocus_config(
                fov_id=fov_id,
                stop_event=stop_event,
            )
            if fov_config.lock_autofocus_on_fov and (
                    reinitialised
                    or software_focus_status == FocusStatusType.IN_FOCUS
            ):
                self._require_autofocus().lock()
        return software_focus_status

    def _ensure_autofocus_config(
            self,
            fov_id: int,
            stop_event: threading.Event | None = None,
    ) -> bool:
        """
        Reinitialise autofocus when the target fov config differs from active config.

        Parameters
        ----------
        fov_id
            Registered fov ID whose autofocus config should be active.
        stop_event
            Optional cancellation event checked around autofocus setup.

        Returns
        -------
        bool
            True when autofocus was reinitialised.
        """
        autofocus = self._require_autofocus()
        self._check_cancelled(stop_event)
        target_config = self._autofocus_initialise_config_for_fov(fov_id=fov_id)
        if (self._strategy_run is not None and self._strategy_run.retain_startup_settings
                and self._explicit_autofocus_config(fov_id) is None):
            return False
        if target_config == self._active_autofocus_initialise_config:
            return False
        if autofocus.is_locked():
            autofocus.unlock()
        self._initialise_and_lock_autofocus(
            config=target_config,
            lock_after_initialise=False,
            stop_event=stop_event,
        )
        self._wait(self._workflow_config.post_autofocus_wait_s, stop_event=stop_event)
        self._active_autofocus_initialise_config = target_config
        return True

    def _autofocus_initialise_config_for_fov(self, fov_id: int) -> Any | None:
        """
        Return the autofocus initialise config for one fov.

        Parameters
        ----------
        fov_id
            Registered fov ID.

        Returns
        -------
        Any | None
            Per-fov autofocus config, global fallback config, or None.
        """
        explicit = self._explicit_autofocus_config(fov_id)
        if explicit is not None:
            return explicit
        if self._strategy_run is not None:
            return self._strategy_run.global_autofocus_config
        return self._workflow_config.autofocus_initialise_config

    def _explicit_autofocus_config(self, fov_id: int) -> Any | None:
        """Return a FoV CRISP override, excluding inherited global settings."""
        policy = self._fov_states[fov_id].fov_config
        if policy.autofocus_initialise_config is not None:
            return policy.autofocus_initialise_config
        return None if policy.navigator_config is None else policy.navigator_config.autofocus_initialise_config

    def _recovery_autofocus_config(self, fov_id: int) -> Any | None:
        """Use global CRISP settings for strategy lock-loss recovery."""
        if self._strategy_run is not None:
            return self._strategy_run.global_autofocus_config
        return self._autofocus_initialise_config_for_fov(fov_id)

    def _should_toggle_autofocus(self, target_fov_id: int) -> bool:
        """
        Return whether a move should use autofocus toggle/refocus behavior.

        Parameters
        ----------
        target_fov_id
            Registered target fov ID.

        Returns
        -------
        bool
            True when channel IDs differ and toggle behavior is enabled.
        """
        if not (
                self._workflow_config.use_autofocus
                and self._workflow_config.toggle_autofocus_on_channel_change
                and self._current_fov_id is not None
        ):
            return False
        current_coordinate = self._fov_states[self._current_fov_id].coordinate
        target_coordinate = self._fov_states[target_fov_id].coordinate
        current_channel_id = current_coordinate.get_channel_id()
        target_channel_id = target_coordinate.get_channel_id()
        return (
            current_channel_id is not None
            and target_channel_id is not None
            and current_channel_id != target_channel_id
        )

    def _move_with_autofocus_toggle(
            self,
            fov_id: int,
            stop_event: threading.Event | None = None,
    ) -> FocusStatusType:
        """
        Move using software focus and autofocus reinitialisation for channel changes.

        Parameters
        ----------
        fov_id
            Registered target fov ID.
        stop_event
            Optional cancellation event checked between workflow steps.

        Returns
        -------
        FocusStatusType
            Status of software focus performed during the move.
        """
        autofocus = self._require_autofocus()
        self._check_cancelled(stop_event)
        autofocus.unlock()
        self._move_stage(self._fov_states[fov_id].coordinate.copy(), fov_id)
        self._current_fov_id = fov_id
        self._check_cancelled(stop_event)
        fov_config = self._fov_states[fov_id].fov_config
        software_focus_status = (
            self._run_software_focus(fov_id=fov_id, stop_event=stop_event)
            if fov_config.run_software_focus_on_arrival or self._workflow_config.refocus_using_software_focus
            else FocusStatusType.UNKNOWN
        )
        if software_focus_status != FocusStatusType.IN_FOCUS:
            raise RuntimeError(
                f"FocusNavigator.move: software focus failed with status {software_focus_status}."
            )
        self._wait(self._workflow_config.post_move_wait_s, stop_event=stop_event)
        target_config = self._autofocus_initialise_config_for_fov(fov_id=fov_id)
        self._initialise_and_lock_autofocus(
            config=target_config,
            lock_after_initialise=fov_config.lock_autofocus_on_fov,
            stop_event=stop_event,
        )
        self._active_autofocus_initialise_config = target_config
        self._wait(self._workflow_config.post_autofocus_wait_s, stop_event=stop_event)
        self._record_current_z(fov_id=fov_id, is_locked=autofocus.is_locked())
        return software_focus_status

    def _recover_with_previous_fov(
            self,
            original_fov_id: int,
            stop_event: threading.Event | None = None,
    ) -> None:
        """
        Recover autofocus by reinitialising at the previous registered fov.

        Parameters
        ----------
        original_fov_id
            FoV ID where lock loss was detected.
        stop_event
            Optional cancellation event checked between recovery steps.

        Returns
        -------
        None
        """
        previous_fov_id = self._previous_fov_id(fov_id=original_fov_id)
        self._check_cancelled(stop_event)
        self._move_stage(self._fov_states[previous_fov_id].coordinate.copy(), previous_fov_id)
        self._current_fov_id = previous_fov_id
        self._check_cancelled(stop_event)
        self._initialise_and_lock_autofocus(
            config=self._recovery_autofocus_config(fov_id=previous_fov_id),
            lock_after_initialise=True,
            stop_event=stop_event,
        )
        self._active_autofocus_initialise_config = self._recovery_autofocus_config(fov_id=previous_fov_id)
        self._wait(self._workflow_config.post_autofocus_wait_s, stop_event=stop_event)
        self._move_stage(original_fov_id, original_fov_id)
        self._current_fov_id = original_fov_id
        self._check_cancelled(stop_event)
        self._update_recorded_z(fov_id=original_fov_id)

    def _recover_with_software_focus(
            self,
            original_fov_id: int,
            refocus_on_all_fovs: bool,
            stop_event: threading.Event | None = None,
    ) -> FocusStatusType:
        """
        Recover focus by running software focus on one or more fovs.

        Parameters
        ----------
        original_fov_id
            FoV ID where lock loss was detected.
        refocus_on_all_fovs
            If True, try each registered fov until software focus succeeds.
        stop_event
            Optional cancellation event checked between recovery steps.

        Returns
        -------
        FocusStatusType
            Software focus status from the successful recovery run.
        """
        candidate_fov_id = original_fov_id
        attempts = len(self._fov_order) if refocus_on_all_fovs else 1
        last_status = FocusStatusType.UNKNOWN
        for _ in range(attempts):
            self._check_cancelled(stop_event)
            self._move_stage(self._fov_states[candidate_fov_id].coordinate.copy(), candidate_fov_id)
            self._current_fov_id = candidate_fov_id
            self._check_cancelled(stop_event)
            last_status = self._run_software_focus(
                fov_id=candidate_fov_id,
                stop_event=stop_event,
            )
            self._check_cancelled(stop_event)
            if last_status == FocusStatusType.IN_FOCUS:
                target_config = self._recovery_autofocus_config(fov_id=candidate_fov_id)
                self._initialise_and_lock_autofocus(
                    config=target_config,
                    lock_after_initialise=True,
                    stop_event=stop_event,
                )
                self._active_autofocus_initialise_config = target_config
                self._update_recorded_z(fov_id=candidate_fov_id)
                if candidate_fov_id != original_fov_id:
                    self._move_stage(original_fov_id, original_fov_id)
                    self._current_fov_id = original_fov_id
                    self._check_cancelled(stop_event)
                return last_status
            candidate_fov_id = self.get_next_fov_id(fov_id=candidate_fov_id)
        raise RuntimeError(
            f"FocusNavigator.manage_focus: software focus failed with status {last_status}."
        )

    def _run_software_focus(
            self,
            fov_id: int,
            stop_event: threading.Event | None = None,
    ) -> FocusStatusType:
        """
        Run software focus for one fov and return its status.

        Parameters
        ----------
        fov_id
            Registered fov ID passed to SoftwareFocus.run.
        stop_event
            Optional cancellation event forwarded to SoftwareFocus.run.

        Returns
        -------
        FocusStatusType
            Focus status from the software focus result.
        """
        software_focus = self._require_software_focus()
        self._check_cancelled(stop_event)
        result = software_focus.run(fov_id=fov_id, stop_event=stop_event)
        self._check_cancelled(stop_event)
        focus_status = getattr(result, "focus_status", None)
        if not isinstance(focus_status, FocusStatusType):
            raise RuntimeError("FocusNavigator: software_focus.run result must expose focus_status.")
        return focus_status

    def _initialise_and_lock_autofocus(
            self,
            config: Any | None = None,
            lock_after_initialise: bool = True,
            stop_event: threading.Event | None = None,
    ) -> None:
        """
        Initialise autofocus and optionally lock it, raising if initialisation fails.

        Parameters
        ----------
        config
            Optional binding-specific autofocus initialise config.
        lock_after_initialise
            If True, lock autofocus after successful initialisation.
        stop_event
            Optional cancellation event checked around hardware calls.

        Returns
        -------
        None
        """
        autofocus = self._require_autofocus()
        self._check_cancelled(stop_event)
        if self._strategy_run is not None:
            self._strategy_run.retain_startup_settings = False
        is_success = autofocus.initialise_autofocus(
            config=config,
            lock_after_initialise=False,
        )
        if not is_success:
            raise RuntimeError("FocusNavigator: autofocus initialisation failed.")
        self._check_cancelled(stop_event)
        if lock_after_initialise:
            autofocus.lock()

    def _wait(
            self,
            duration: float,
            stop_event: threading.Event | None,
    ) -> None:
        """Wait for a focus settling period while remaining cancellable."""
        self._check_cancelled(stop_event)
        if stop_event is None:
            self._sleep_func(duration)
            return
        if stop_event.wait(timeout=duration):
            raise _FocusNavigationCancelled("Focus navigation cancelled.")

    @staticmethod
    def _check_cancelled(stop_event: threading.Event | None) -> None:
        """Raise internal cancellation control flow when requested."""
        if stop_event is not None and stop_event.is_set():
            raise _FocusNavigationCancelled("Focus navigation cancelled.")

    def _previous_fov_id(self, fov_id: int) -> int:
        """
        Return the previous registered fov ID, wrapping at the start.

        Parameters
        ----------
        fov_id
            Current registered fov ID.

        Returns
        -------
        int
            Previous registered fov ID.
        """
        self._require_fov(fov_id=fov_id)
        index = self._fov_order.index(fov_id)
        return self._fov_order[index - 1]

    def _autofocus_is_locked(self, default: bool) -> bool:
        """
        Return autofocus lock state or a default when no autofocus is configured.

        Parameters
        ----------
        default
            Value returned when autofocus is None.

        Returns
        -------
        bool
            Current lock state or default.
        """
        if self.autofocus is None:
            return default
        return self.autofocus.is_locked()

    def _move_stage(self, target: Coordinate | int, fov_id: int) -> None:
        """Move and retain measured strategy positions without changing XY targets."""
        try:
            self.stage.move(target=target, block=True)
        except StageMovementCancelled as error:
            raise _FocusNavigationCancelled(str(error)) from error
        self._record_position(fov_id, "move_complete")

    def _record_position(self, fov_id: int, reason: str, *,
                         coordinate: Coordinate | None = None,
                         status: AutoFocusStatusType | None = None,
                         is_locked: bool | None = None) -> Coordinate | None:
        """Append a strategy-only position snapshot and persist it via normal logging."""
        if self._strategy_run is None:
            return coordinate
        if coordinate is None:
            coordinate = self.stage.get_coordinates(query_hardware=True)
        self.last_coordinate = coordinate.copy()
        if status is None and self._workflow_config.use_autofocus and self.autofocus is not None:
            status = self.autofocus.get_status()
        if is_locked is None:
            is_locked = status in {AutoFocusStatusType.IN_FOCUS, AutoFocusStatusType.OUT_OF_FOCUS}
        entry = NavigationPositionRecord(
            self._time_func(), fov_id, coordinate.copy(), status, is_locked, reason,
        )
        self._fov_states[fov_id].position_history.append(entry)
        logger.info("Navigator position: %s", json.dumps({
            "timestamp": entry.timestamp, "fov_id": fov_id,
            "coordinate": entry.coordinate.to_dict(),
            "autofocus_status": None if status is None else status.value,
            "is_locked": is_locked, "reason": reason,
        }))
        return coordinate

    def _wait_for_focus(self, fov_id: int, stop_event: threading.Event | None) -> AutoFocusStatusType:
        """Poll correcting CRISP states, warning at each poll and on timeout."""
        autofocus = self._require_autofocus()
        started = self._monotonic_func()
        maximum = self._workflow_config.out_of_focus_wait_s
        while True:
            self._check_cancelled(stop_event)
            status = autofocus.get_status()
            if status is not AutoFocusStatusType.OUT_OF_FOCUS:
                return status
            coordinate = self.stage.get_coordinates(query_hardware=True)
            self.last_coordinate = coordinate.copy()
            elapsed = self._monotonic_func() - started
            self._record_position(fov_id, "focus_wait", coordinate=coordinate, status=status)
            logger.warning("CRISP K: FoV %s XYZ=%s; outside focus tolerance after %.1fs "
                           "(maximum %.1fs).", fov_id, coordinate, elapsed, maximum)
            if elapsed >= maximum:
                self._record_position(fov_id, "focus_wait_timeout", coordinate=coordinate, status=status)
                logger.warning("CRISP focus wait timed out: FoV %s XYZ=%s after %.1fs; "
                               "continuing acquisition without confirmed focus.",
                               fov_id, coordinate, elapsed)
                return status
            self._wait(min(self._workflow_config.out_of_focus_poll_interval_s,
                           maximum - elapsed), stop_event)

    def _record_current_z(self, fov_id: int, is_locked: bool,
                          status: AutoFocusStatusType | None = None) -> None:
        """
        Read current Z, update stored coordinate, and append time-series state.

        Parameters
        ----------
        fov_id
            Registered fov ID to update.
        is_locked
            Autofocus lock state to store with the Z record.

        Returns
        -------
        None
        """
        coordinate = self._update_recorded_z(fov_id=fov_id)
        self._fov_states[fov_id].z_time_series.append(
            (coordinate.z, self._time_func(), is_locked)
        )
        self._fov_states[fov_id].is_locked = is_locked
        self._record_position(fov_id, "focus_outcome", coordinate=coordinate,
                              status=status, is_locked=is_locked)

    def _update_recorded_z(self, fov_id: int) -> Coordinate:
        """
        Update one stored fov coordinate from the stage's current Z.

        Parameters
        ----------
        fov_id
            Registered fov ID to update.

        Returns
        -------
        Coordinate
            Full measured coordinate; only Z is copied into the saved FoV target.
        """
        current_coordinate = self.stage.get_coordinates(query_hardware=True)
        state_coordinate = self._fov_states[fov_id].coordinate.copy()
        state_coordinate.z = current_coordinate.z
        self._fov_states[fov_id].coordinate = state_coordinate
        self.last_coordinate = current_coordinate.copy()
        return current_coordinate

    def _result(
            self,
            fov_id: int,
            is_locked: bool,
            refocusing: bool,
            software_focus_status: FocusStatusType,
            skipped: bool = False,
            skip_reason: str | None = None,
            max_refocus_trials_reached: bool = False,
    ) -> FocusNavigatorFovRecord:
        """
        Update and return a FocusNavigatorFovRecord for the current stored fov state.

        Parameters
        ----------
        fov_id
            Registered fov ID for the result.
        is_locked
            Current autofocus lock state.
        refocusing
            Whether recovery was attempted.
        software_focus_status
            Software focus status associated with the result.
        skipped
            Whether this fov should be skipped by experiment execution.
        skip_reason
            Optional human-readable reason for skipping this fov.
        max_refocus_trials_reached
            Whether the refocus trial limit was reached.

        Returns
        -------
        FocusNavigatorFovRecord
            Updated fov record.
        """
        record = self._fov_states[fov_id]
        record.is_locked = is_locked
        record.refocusing = refocusing
        record.software_focus_status = software_focus_status
        record.skipped = skipped
        record.skip_reason = skip_reason
        record.max_refocus_trials_reached = max_refocus_trials_reached
        return record
