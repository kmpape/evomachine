"""GUI failures use the same handlers as backend application records."""

from types import SimpleNamespace

from evomachine.config import file_handler, gui_log_handler
from evomachine.gui.error_logging import log_gui_notification, logger


def test_callback_exception_retains_traceback_in_normal_logging():
    sequence = gui_log_handler.latest_sequence
    try:
        raise ValueError("test callback failure")
    except ValueError as error:
        log_gui_notification(SimpleNamespace(exception=error))
    record, = gui_log_handler.records_after(sequence)
    assert record["level"] == "ERROR"
    assert "ValueError: test callback failure" in record["formatted"]
    assert "Traceback" in record["formatted"]
    assert file_handler in logger.handlers
    file_handler.flush()
    with open(file_handler.baseFilename) as stream:
        assert "GUI callback failed: test callback failure" in stream.read()
