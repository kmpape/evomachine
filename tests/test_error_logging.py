"""Fallback paths retain original exceptions in the application log."""
import logging

import pytest

from evomachine.acquisition import FrameAcquisitionManager
from evomachine.gui.operations import GuiOperationManager


def test_stop_readiness_fallback_logs_original_exception(caplog, monkeypatch):
    class Device:
        def is_initialised(self):
            raise ValueError("invalid readiness response")

    logger = logging.getLogger("evomachine.acquisition")
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.ERROR, logger=logger.name):
        assert FrameAcquisitionManager._device_is_initialised(Device()) is True
    record = next(record for record in caplog.records if record.name == logger.name)
    assert record.exc_info[0] is ValueError
    assert "ValueError: invalid readiness response" in caplog.text


@pytest.mark.parametrize("cancelled", [False, True])
def test_background_failure_logs_traceback_even_when_cancellation_requested(caplog, monkeypatch, cancelled):
    logger = logging.getLogger("evomachine.gui.operations")
    monkeypatch.setattr(logger, "propagate", True)
    manager = GuiOperationManager()

    def runner(cancel, report):
        if cancelled:
            cancel.set()
        raise ValueError("invalid operation response")

    with caplog.at_level(logging.ERROR, logger=logger.name):
        manager.start("test_operation", runner)
        assert manager.wait_for_completion("test_operation", timeout=2)
    status = manager.status("test_operation")
    assert status["state"] == ("cancelled" if cancelled else "failed")
    assert status["error"] == (None if cancelled else "ValueError: invalid operation response")
    record = next(record for record in caplog.records if record.name == logger.name)
    assert record.exc_info[0] is ValueError
    assert "test_operation" in record.getMessage()
    assert "ValueError: invalid operation response" in caplog.text


def test_background_timeout_is_a_warning_with_failed_result(caplog, monkeypatch):
    logger = logging.getLogger("evomachine.gui.operations")
    monkeypatch.setattr(logger, "propagate", True)
    manager = GuiOperationManager()

    def runner(cancel, report):
        raise TimeoutError("No reply on /dev/ttyUSB0 within 1 second")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        manager.start("stage_movement", runner)
        assert manager.wait_for_completion("stage_movement", timeout=2)
    status = manager.status("stage_movement")
    assert status["state"] == "failed"
    assert status["error"].startswith("TimeoutError: No reply on /dev/ttyUSB0")
    record = next(record for record in caplog.records if record.name == logger.name)
    assert record.levelno == logging.WARNING and record.exc_info is None
    assert "stage_movement" in record.getMessage()
