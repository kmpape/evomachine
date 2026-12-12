"""Typed, best-effort lifecycle results shared by Automaton and GUI."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InitialisationResult:
    name: str
    state: str
    error: str | None = None


def invalidate_device(device: Any) -> None:
    """Forget readiness without issuing commands on a failed connection."""
    for name in ("_is_initialised", "_is_alive"):
        if hasattr(device, name):
            setattr(device, name, False)
    if hasattr(device, "_current_exposure"):
        device._current_exposure = None


def lifecycle_devices(devices: list[Any]) -> list[Any]:
    """Expand LED managers into independent sources and deduplicate shared devices."""
    result = []
    seen = set()
    for device in devices:
        for item in getattr(device, "led_sources", [device]):
            if id(item) not in seen:
                seen.add(id(item))
                result.append(item)
    return result


def initialise_devices(devices: list[Any], cancelled: Callable[[], bool] = lambda: False,
                       progress: Callable[[float, str], None] = lambda *_: None) -> list[InitialisationResult]:
    results = []
    devices = lifecycle_devices(devices)
    for index, device in enumerate(devices):
        name = getattr(device, "name", type(device).__name__)
        progress(index / max(1, len(devices)), name)
        if cancelled():
            results.append(InitialisationResult(name, "blocked", "Initialization cancelled"))
            continue
        controller = getattr(device, "peripheral_ctrl", None)
        if controller is not None and not (controller.is_initialised() and getattr(controller, "_is_alive", False)):
            invalidate_device(device)
            results.append(InitialisationResult(name, "blocked", f"{controller.name} is not ready"))
            continue
        try:
            if not device.is_initialised() or not device.is_alive():
                invalidate_device(device)
                device.initialise()
            if not device.is_initialised() or not device.is_alive():
                raise RuntimeError("Device did not become ready")
            results.append(InitialisationResult(name, "ready"))
        except Exception as error:
            invalidate_device(device)
            if isinstance(error, TimeoutError):
                logger.warning("Initialization timed out for %s: %s", name, error)
            else:
                logger.exception("Initialization failed for %s", name)
            results.append(InitialisationResult(name, "failed", f"{type(error).__name__}: {error}"))
    return results
