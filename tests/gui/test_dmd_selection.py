"""DMD pattern highlights reflect backend state, including Stop cleanup."""

import os

import pytest

if os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1":
    pytest.skip("Qt widget tests are opt-in in headless environments.", allow_module_level=True)

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import QApplication

from evomachine.gui.panels.dmd import DmdPanel
from evomachine.gui.protocol import GuiCommandType


class Controller(QObject):
    dmd_status_received = pyqtSignal(dict)
    dmd_calibration_points_received = pyqtSignal(dict)
    operation_status_received = pyqtSignal(dict)
    lifecycle_status_received = pyqtSignal(dict)
    strategy_status_received = pyqtSignal(dict)
    response_error = pyqtSignal(str)
    request_error = pyqtSignal(object, str)

    def __init__(self):
        super().__init__()
        self.calls = []

    def cancel_dmd_calibration(self):
        self.calls.append("cancel")

    def refresh_dmd_calibration_operation(self):
        self.calls.append("calibration_status")

    def refresh_dmd(self):
        self.calls.append("refresh")

    def display_dmd_pattern(self, **payload):
        self.calls.append(payload)

    def display_loaded_dmd_pattern(self):
        self.calls.append("custom")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(app):
    controller = Controller()
    widget = DmdPanel(controller)
    controller.dmd_status_received.emit({
        "is_initialised": True,
        "is_alive": True,
        "is_calibrated": True,
        "calibration_file": "/tmp/calibration.pkl",
        "last_pattern": "full",
    })
    yield widget
    widget.close()


def test_highlight_changes_only_after_confirmed_display_and_allows_retry(panel):
    assert panel.pattern_buttons["full"].isChecked()
    panel.pattern_buttons["full_dmd"].click()
    assert panel.controller.calls == [{"pattern": "full", "warp": False}]
    assert panel.pattern_buttons["full"].isChecked()
    assert not panel.pattern_buttons["full_dmd"].isChecked()
    panel.controller.request_error.emit(GuiCommandType.DMD_DISPLAY_PATTERN, "DMD display failed")
    assert panel.pattern_buttons["full"].isChecked()

    panel.controller.dmd_status_received.emit({"last_pattern": "full_dmd", "cached": True})
    assert panel.pattern_buttons["full_dmd"].isChecked()
    assert not panel.pattern_buttons["full"].isChecked()
    panel.pattern_buttons["full_dmd"].click()
    assert panel.pattern_buttons["full_dmd"].isChecked()
    assert len(panel.controller.calls) == 2


def test_cached_stop_selects_empty_without_resetting_static_status_or_sending_commands(panel):
    panel.controller.dmd_status_received.emit({"last_pattern": "empty", "cached": True})
    assert panel.pattern_buttons["empty"].isChecked()
    assert sum(button.isChecked() for button in panel.pattern_buttons.values()) == 1
    assert "calibrated: True" in panel.status_label.text()
    assert "calibration.pkl" in panel.status_label.text()
    assert not panel.controller.calls


def test_custom_and_unknown_patterns_keep_highlights_exclusive(panel):
    panel.controller.dmd_status_received.emit({
        "custom_pattern": {"filename": "/tmp/custom.png", "coordinate_space": "camera"},
        "last_pattern": "custom",
    })
    assert panel.display_custom_pattern_button.isChecked()
    assert not any(button.isChecked() for button in panel.pattern_buttons.values())
    panel.display_custom_pattern_button.click()
    assert panel.controller.calls == ["custom"]
    assert panel.display_custom_pattern_button.isChecked()

    panel.controller.dmd_status_received.emit({"last_pattern": None, "cached": True})
    assert not panel.display_custom_pattern_button.isChecked()
    assert not any(button.isChecked() for button in panel.pattern_buttons.values())


def test_partial_cached_health_keeps_selection_and_disables_unavailable_controls(panel):
    panel.controller.dmd_status_received.emit({"is_initialised": True, "is_alive": False, "cached": True})
    assert panel.pattern_buttons["full"].isChecked()
    assert not any(button.isEnabled() for button in panel.pattern_buttons.values())
    assert not panel.controller.calls
