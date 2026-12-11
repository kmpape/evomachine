from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import threading
from typing import Any

from evomachine.bindings.binding_types import BindingType
from evomachine.config_models import EvoConfig
from evomachine.config import get_logger
from evomachine.peripherals.peripheralcontrollers import PeripheralController, get_peripheral_controller
from evomachine.peripherals.peripherals import Peripheral, PeripheralConfig
from evomachine.types import AutoFocusStatusType

logger = get_logger(name=__name__, is_peripheral=True)


class AutofocusConfig(PeripheralConfig):
    """Configuration object used by AutofocusFactory to create autofocus peripherals."""

    def model_post_init(self, __context) -> None:
        """
        Validate autofocus factory configuration after construction.

        Parameters
        ----------
        None

        Returns
        -------
        None
            The dataclass fields are validated in place.
        """
        super().model_post_init(__context)


class AutofocusCalibrationConfig(EvoConfig):
    """Base class for binding-specific autofocus configuration/calibration settings."""


@dataclass(frozen=True, slots=True)
class AutofocusCalibrationResult:
    """Outcome and measurements from one autofocus calibration attempt."""

    success: bool
    measurements: dict[str, float] = field(default_factory=dict)
    failure_reason: str | None = None
    cancelled: bool = False

    def __bool__(self) -> bool:
        """Preserve the previous Boolean success contract for existing callers."""
        return self.success


class Autofocus(Peripheral):
    """
    Base class for autofocus peripherals.

    The class owns lifecycle state and readiness checks. Binding implementations
    provide device-specific configuration, status, and lock commands.
    """

    def __init__(
            self,
            name: str,
            check_initialised: bool = True,
            check_alive: bool = True,
    ):
        """
        Initialise shared autofocus state.

        Parameters
        ----------
        name
            Human-readable autofocus peripheral name.
        check_initialised
            If True, public hardware methods raise RuntimeError before
            initialise() succeeds.
        check_alive
            If True, public hardware methods raise RuntimeError when the device
            does not report alive.

        Returns
        -------
        None
        """
        self.name: str = name
        self._is_initialised: bool = False
        self._is_alive: bool = False
        self._last_known_locked: bool | None = None
        self._check_initialised: bool = check_initialised
        self._check_alive: bool = check_alive
        self.config: AutofocusConfig | None = None
        self._last_calibration_result: AutofocusCalibrationResult | None = None
        self._calibration_result_lock = threading.Lock()
        self._calibration_prepared = False
        self._calibration_cancel_requested = False

    def _require_ready(self, action: str) -> None:
        """
        Raise when an autofocus action is not allowed by readiness checks.

        Parameters
        ----------
        action
            Human-readable action name used in exception messages.

        Returns
        -------
        None
        """
        if self._check_initialised and not self._is_initialised:
            logger.warning("Autofocus.%s: %s is not initialised.", action, self.name)
            raise RuntimeError(f"Autofocus.{action}: autofocus is not initialised.")
        if self._check_alive and not self.is_alive():
            logger.warning("Autofocus.%s: %s is not alive.", action, self.name)
            raise RuntimeError(f"Autofocus.{action}: autofocus is not alive.")

    def initialise(self, force: bool = False) -> None:
        """
        Initialise the autofocus peripheral.

        Parameters
        ----------
        force
            If True, run initialisation even when already initialised.

        Returns
        -------
        None
        """
        if self._is_initialised and not force:
            logger.debug("Autofocus.initialise: %s already initialised; skipping.", self.name)
            return
        logger.debug("Autofocus.initialise: initialising %s with force=%s.", self.name, force)
        self._is_initialised = self._initialise(force=force)
        if self._check_initialised and not self._is_initialised:
            logger.warning("Autofocus.initialise: %s failed to initialise.", self.name)
            raise RuntimeError("Autofocus.initialise: autofocus failed to initialise.")
        self._is_alive = self._check_is_alive()
        if self._check_alive and not self._is_alive:
            logger.warning("Autofocus.initialise: %s is not alive after initialisation.", self.name)
            raise RuntimeError("Autofocus.initialise: autofocus is not alive after initialisation.")
        logger.debug("Autofocus.initialise: %s initialised.", self.name)

    def finalise(self, force: bool = False) -> None:
        """
        Finalise the autofocus peripheral and clear lifecycle flags.

        Parameters
        ----------
        force
            If True, subclass implementations may force cleanup.

        Returns
        -------
        None
        """
        logger.debug("Autofocus.finalise: finalising %s with force=%s.", self.name, force)
        self._finalise(force=force)
        self._is_initialised = False
        self._is_alive = False

    def is_alive(self) -> bool:
        """
        Query whether the autofocus peripheral is alive.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when the subclass reports the peripheral is alive.
        """
        self._is_alive = self._check_is_alive()
        return self._is_alive

    def is_initialised(self) -> bool:
        """
        Return whether initialise has succeeded.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when the autofocus peripheral is marked initialised.
        """
        return self._is_initialised

    def stop(self) -> None:
        """
        Stop autofocus activity by disabling the autofocus peripheral.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        logger.debug("Autofocus.stop: stopping %s.", self.name)
        self.disable()

    def apply_config(self, config: AutofocusCalibrationConfig | None = None) -> bool:
        """
        Apply binding-specific autofocus parameters without running calibration.

        Parameters
        ----------
        config
            Optional binding-specific configuration object. If None, the
            binding uses its current or default configuration.

        Returns
        -------
        bool
            True when configuration was accepted by the binding.
        """
        self._require_ready(action="apply_config")
        logger.debug("Autofocus.apply_config: applying config to %s with %s.", self.name, config)
        return self._apply_config(config=config)

    def configure(self, config: AutofocusCalibrationConfig | None = None) -> bool:
        """
        Backwards-compatible alias for apply_config().

        Parameters
        ----------
        config
            Optional binding-specific configuration object.

        Returns
        -------
        bool
            True when configuration was accepted by the binding.
        """
        return self.apply_config(config=config)

    def run_calibration(
            self,
            config: AutofocusCalibrationConfig | None = None,
            lock_after_calibration: bool = False,
            stop_event: threading.Event | None = None,
            progress_callback: Callable[[float, str], None] | None = None,
    ) -> AutofocusCalibrationResult:
        """
        Run the binding-specific autofocus setup/calibration sequence.

        Parameters
        ----------
        config
            Optional binding-specific configuration object. If None, the
            binding uses its current or default configuration.
        lock_after_calibration
            If True, lock autofocus after a successful setup sequence.

        Returns
        -------
        AutofocusCalibrationResult
            Calibration outcome, measurements, and any failure reason.
        """
        self._require_ready(action="run_calibration")
        logger.debug(
            "Autofocus.run_calibration: calibrating %s with lock_after_calibration=%s.",
            self.name,
            lock_after_calibration,
        )
        with self._calibration_result_lock:
            if self._calibration_prepared:
                self._calibration_prepared = False
            else:
                self._calibration_cancel_requested = False
                self._last_calibration_result = None
        try:
            result = self._run_calibration(
                config=config,
                lock_after_calibration=lock_after_calibration,
                stop_event=stop_event,
                progress_callback=progress_callback,
            )
        except Exception as error:
            with self._calibration_result_lock:
                cancelled = self._calibration_cancel_requested or (
                    stop_event is not None and stop_event.is_set()
                )
                self._last_calibration_result = AutofocusCalibrationResult(
                    success=False,
                    failure_reason=(
                        "Calibration cancelled."
                        if cancelled
                        else f"{type(error).__name__}: {error}"
                    ),
                    cancelled=cancelled,
                )
            raise
        with self._calibration_result_lock:
            if self._calibration_cancel_requested or (
                stop_event is not None and stop_event.is_set()
            ):
                result = AutofocusCalibrationResult(
                    success=False,
                    measurements=dict(result.measurements),
                    failure_reason="Calibration cancelled.",
                    cancelled=True,
                )
            self._last_calibration_result = result
        return result

    def prepare_calibration(self) -> None:
        """Clear stale results before a background calibration worker starts."""
        with self._calibration_result_lock:
            self._calibration_prepared = True
            self._calibration_cancel_requested = False
            self._last_calibration_result = None

    def mark_calibration_cancelled(self) -> None:
        """Make cancellation authoritative over an earlier successful result."""
        with self._calibration_result_lock:
            self._calibration_cancel_requested = True
            measurements = (
                {}
                if self._last_calibration_result is None
                else dict(self._last_calibration_result.measurements)
            )
            self._last_calibration_result = AutofocusCalibrationResult(
                success=False,
                measurements=measurements,
                failure_reason="Calibration cancelled.",
                cancelled=True,
            )

    def initialise_autofocus(
            self,
            config: AutofocusCalibrationConfig | None = None,
            lock_after_initialise: bool = False,
    ) -> bool:
        """
        Backwards-compatible alias for run_calibration().

        Parameters
        ----------
        config
            Optional binding-specific configuration object.
        lock_after_initialise
            If True, lock autofocus after a successful setup sequence.

        Returns
        -------
        bool
            True when calibration succeeded, preserving the legacy API.
        """
        return bool(self.run_calibration(config=config, lock_after_calibration=lock_after_initialise))

    @property
    def last_calibration_result(self) -> AutofocusCalibrationResult | None:
        """Return the most recent calibration outcome, if calibration has run."""
        with self._calibration_result_lock:
            return self._last_calibration_result

    def lock(self) -> None:
        """
        Lock the autofocus peripheral.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._require_ready(action="lock")
        logger.debug("Autofocus.lock: locking %s.", self.name)
        self._lock()
        self._last_known_locked = True

    def unlock(self) -> None:
        """
        Unlock the autofocus peripheral.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._require_ready(action="unlock")
        logger.debug("Autofocus.unlock: unlocking %s.", self.name)
        self._unlock()
        self._last_known_locked = False

    def reset_offset(self) -> Any:
        """Reset the autofocus lock reference at the current focal position."""
        self._require_ready(action="reset_offset")
        if self.is_locked():
            raise RuntimeError("Autofocus.reset_offset: unlock autofocus before resetting its offset.")
        status = self.get_status()
        calibration_result = self.last_calibration_result
        if (
            status != AutoFocusStatusType.READY
            or calibration_result is None
            or not calibration_result.success
        ):
            raise RuntimeError(
                "Autofocus.reset_offset: autofocus must be calibrated and Ready before "
                "resetting its offset."
            )
        logger.info("Autofocus.reset_offset: resetting %s at the current focus.", self.name)
        response = self._reset_offset()
        logger.info(
            "Autofocus.reset_offset: %s offset reset completed; controller response=%r.",
            self.name,
            response,
        )
        return response

    def get_error(self) -> float | None:
        """Return the current binding-specific focus error, when available."""
        self._require_ready(action="get_error")
        return self._get_error()

    def disable(self) -> None:
        """
        Disable autofocus activity.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._require_ready(action="disable")
        logger.debug("Autofocus.disable: disabling %s.", self.name)
        self._disable()
        self._last_known_locked = False

    def get_status(self) -> AutoFocusStatusType:
        """
        Return the current autofocus status.

        Parameters
        ----------
        None

        Returns
        -------
        AutoFocusStatusType
            Current autofocus status reported by the binding.
        """
        self._require_ready(action="get_status")
        return self._get_status()

    def is_locked(self) -> bool:
        """
        Return whether autofocus is currently locked or actively locking.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True when the binding reports a locked autofocus state.
        """
        self._require_ready(action="is_locked")
        self._last_known_locked = self._is_locked()
        return self._last_known_locked

    @property
    def last_known_locked(self) -> bool | None:
        """Return the last successful lock action/query without contacting hardware."""
        return self._last_known_locked

    @abstractmethod
    def _initialise(self, force: bool = False) -> bool:
        """Initialise binding-specific autofocus resources."""
        raise NotImplementedError

    @abstractmethod
    def _finalise(self, force: bool = False) -> None:
        """Finalise binding-specific autofocus resources."""
        raise NotImplementedError

    @abstractmethod
    def _check_is_alive(self) -> bool:
        """Return whether binding-specific autofocus resources are alive."""
        raise NotImplementedError

    @abstractmethod
    def _apply_config(self, config: AutofocusCalibrationConfig | None = None) -> bool:
        """Configure binding-specific autofocus settings."""
        raise NotImplementedError

    @abstractmethod
    def _run_calibration(
            self,
            config: AutofocusCalibrationConfig | None = None,
            lock_after_calibration: bool = False,
            stop_event: threading.Event | None = None,
            progress_callback: Callable[[float, str], None] | None = None,
    ) -> AutofocusCalibrationResult:
        """Run binding-specific autofocus calibration/setup."""
        raise NotImplementedError

    @abstractmethod
    def _lock(self) -> None:
        """Lock binding-specific autofocus."""
        raise NotImplementedError

    @abstractmethod
    def _unlock(self) -> None:
        """Unlock binding-specific autofocus."""
        raise NotImplementedError

    def _reset_offset(self) -> Any:
        """Reset the binding-specific focus offset at the current position."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support resetting the autofocus offset."
        )

    def _get_error(self) -> float | None:
        """Return the current binding-specific focus error, when available."""
        return None

    @abstractmethod
    def _disable(self) -> None:
        """Disable binding-specific autofocus."""
        raise NotImplementedError

    @abstractmethod
    def _get_status(self) -> AutoFocusStatusType:
        """Return binding-specific autofocus status."""
        raise NotImplementedError

    @abstractmethod
    def _is_locked(self) -> bool:
        """Return whether binding-specific autofocus is locked."""
        raise NotImplementedError


class AutofocusFactory:
    """Factory for creating Autofocus instances from typed configs."""

    @staticmethod
    def create(
            config: AutofocusConfig,
            peripheral_controllers: PeripheralController | list[PeripheralController] | None = None,
            **binding_options: Any,
    ) -> Autofocus:
        """
        Create an Autofocus peripheral from an AutofocusConfig.

        Parameters
        ----------
        config
            Typed autofocus configuration describing the desired binding and
            shared construction options.
        peripheral_controllers
            One PeripheralController or a list of available controllers. The
            selected binding determines which controller type is required.
        binding_options
            Extra binding-specific constructor options.

        Returns
        -------
        Autofocus
            Autofocus peripheral for the requested binding.
        """
        if not isinstance(config, AutofocusConfig):
            raise TypeError(f"AutofocusFactory.create: expected AutofocusConfig, received {type(config)}.")

        if config.binding == BindingType.VIRTUAL:
            from evomachine.bindings.virtual.autofocus import VirtualAutofocus
            from evomachine.bindings.virtual.peripheralcontroller import VirtualPeripheralController

            peripheral_ctrl = get_peripheral_controller(
                peripheral_controllers=peripheral_controllers,
                controller_type=VirtualPeripheralController,
                action="AutofocusFactory.create",
            )
            autofocus = VirtualAutofocus(
                peripheral_ctrl=peripheral_ctrl,
                name=config.name or VirtualAutofocus.DEFAULT_NAME,
                check_initialised=config.check_initialised,
                check_alive=config.check_alive,
                **binding_options,
            )
            autofocus.config = config.copy()
            return autofocus

        if config.binding == BindingType.ASI_TIGER:
            from evomachine.bindings.asitiger.autofocus import TigerAutofocus
            from evomachine.bindings.asitiger.peripheralcontroller import TigerPeripheralController

            peripheral_ctrl = get_peripheral_controller(
                peripheral_controllers=peripheral_controllers,
                controller_type=TigerPeripheralController,
                action="AutofocusFactory.create",
            )
            autofocus = TigerAutofocus(
                peripheral_ctrl=peripheral_ctrl,
                name=config.name or TigerAutofocus.DEFAULT_NAME,
                check_initialised=config.check_initialised,
                check_alive=config.check_alive,
                **binding_options,
            )
            autofocus.config = config.copy()
            return autofocus

        raise ValueError(f"AutofocusFactory.create: unsupported autofocus binding {config.binding}.")
