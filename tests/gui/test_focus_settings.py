"""Widget regression checks for optional focus scoring settings."""

import os

import pytest

if os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1":
    pytest.skip("Qt widget tests are opt-in in headless environments.", allow_module_level=True)

from PyQt5.QtWidgets import QApplication

from evomachine.gui.panels.focus_settings import FocusSettingsDialog, MetricEditor


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("scoring_config", [{}, {"threshold": None}, {"threshold": 0.0}, {"threshold": 12.5}])
def test_metric_editor_preserves_optional_threshold(app, scoring_config):
    editor = MetricEditor(dict(scoring_type="SQUARED_GRAD_AVG", scoring_config=scoring_config))
    form = editor.forms["SQUARED_GRAD_AVG"]
    use_default = form._widgets["use_default_threshold"]
    threshold = form._widgets["threshold"]
    expected = scoring_config.get("threshold")
    assert use_default.isChecked() == (expected is None)
    assert threshold.isEnabled() == (expected is not None)
    assert editor.values() == dict(scoring_type="SQUARED_GRAD_AVG", scoring_config={"threshold": expected})

    use_default.setChecked(False)
    assert threshold.isEnabled()
    threshold.setValue(7.5)
    assert editor.values()["scoring_config"] == {"threshold": 7.5}
    use_default.setChecked(True)
    assert not threshold.isEnabled()
    assert editor.values()["scoring_config"] == {"threshold": None}
    use_default.setChecked(False)
    assert editor.values()["scoring_config"] == {"threshold": 7.5}
    editor.close()


def test_focus_dialog_round_trips_default_threshold(app):
    config = {
        "software_focus": {"scoring_type": "SQUARED_GRAD_AVG", "scoring_config": {"threshold": None}},
    }
    dialog = FocusSettingsDialog("Global Strategy Focus Settings", config)
    values = dialog.values()
    assert values["software_focus"]["scoring_config"] == {"threshold": None}
    reopened = FocusSettingsDialog("Global Strategy Focus Settings", values)
    assert reopened.values() == values
    assert config["software_focus"]["scoring_config"] == {"threshold": None}
    reopened.close()
    dialog.close()


def test_focus_dialog_exposes_poll_interval_and_maximum_wait(app):
    dialog = FocusSettingsDialog("Global Strategy Focus Settings", {})
    navigation = dialog.standard.navigation
    assert navigation.values()["out_of_focus_wait_s"] == 60
    assert navigation.values()["out_of_focus_poll_interval_s"] == 2
    navigation._widgets["out_of_focus_wait_s"].setValue(45)
    navigation._widgets["out_of_focus_poll_interval_s"].setValue(1.5)
    values = dialog.values()
    assert values["out_of_focus_wait_s"] == 45
    assert values["out_of_focus_poll_interval_s"] == 1.5
    reopened = FocusSettingsDialog("Global Strategy Focus Settings", values)
    assert reopened.values() == values
    reopened.close()
    dialog.close()


def test_imaging_dialog_keeps_all_frames_and_checkbox_led_intensities(app):
    from copy import deepcopy
    from evomachine.gui.panels.focus_settings import FocusImagingDialog

    config = {
        "focus_frames": [
            {"exposure": 10.0, "filter_wheel": None,
             "leds": {"LED_450_NM": 12.5, "LED_515_NM": 20.0}},
            {"exposure": 800.0, "filter_wheel": "FILTER_527nm", "leds": None},
        ],
        "acquisition_settings": {"save": True, "normalise": False, "illuminate_dmd": False},
    }
    original = deepcopy(config)
    dialog = FocusImagingDialog(config)
    assert dialog.values()["focus_frames"] == config["focus_frames"]
    editor = dialog.frames.widget(0)
    editor._widgets["LED_450_NM"].setValue(33.0)
    editor._widgets["use_LED_515_NM"].setChecked(False)
    assert dialog.values()["focus_frames"][0]["leds"] == {"LED_450_NM": 33.0}
    assert not dialog.values()["acquisition_settings"]["illuminate_dmd"]
    dialog.add_button.click()
    assert dialog.frames.count() == 3
    dialog.remove_button.click()
    dialog.remove_button.click()
    dialog.remove_button.click()
    assert dialog.frames.count() == 1
    dialog.reject()
    assert config == original
    dialog.close()


def test_maximum_curve_and_latest_stack_button(app):
    from evomachine.gui.panels.software_focus import SoftwareFocusPanel
    from tests.gui.test_panels import FakeController

    controller = FakeController()
    panel = SoftwareFocusPanel(controller)
    scan = {"z": [100.0, 105.0, 110.0], "scores": [1.0, 3.0, 2.0], "selected_z": 105.0}
    panel.update_status({
        "config": {"selection_type": "MAXIMUM"},
        "has_latest_stack": True,
        "last_result": {"scan": scan, "focus_status": {"name": "IN_FOCUS"}},
    })
    axis = panel.maximum_curve.reference
    assert axis.get_xlabel() == "Stage Z (µm)"
    assert list(axis.lines[0].get_xdata()) == scan["z"]
    assert list(axis.lines[1].get_xdata()) == [105.0, 105.0]
    assert not panel.maximum_curve.isHidden()
    assert panel.curves.isHidden()
    assert panel.show_stack_button.isEnabled()  # Read-only viewing needs no hardware.
    panel.show_stack_button.click()
    assert controller.calls == [("show_latest_software_focus_stack",)]
    scan["selected_z"] = None
    panel.update_status({"config": {"selection_type": "MAXIMUM"},
                         "last_result": {"scan": scan, "focus_status": {"name": "BAD_FOCUS_CURVE"}}})
    assert len(axis.lines) == 1
    assert list(axis.lines[0].get_ydata()) == scan["scores"]
    panel.close()


def test_unrelated_rejection_does_not_stop_stack_polling(app):
    from evomachine.gui.panels.acquisition import ZStackSettingsPanel
    from evomachine.gui.panels.software_focus import SoftwareFocusPanel
    from evomachine.gui.protocol import GuiCommandType
    from tests.gui.test_panels import FakeController

    controller = FakeController()
    panel = ZStackSettingsPanel(controller)
    focus = SoftwareFocusPanel(controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    focus.update_lifecycle_status({"devices_initialised": True})
    panel.acquire_button.click()
    controller.operation_status_received.emit({"kind": "z_stack_acquisition", "state": "running"})
    assert not focus.configure_imaging_button.isEnabled()
    controller.request_error.emit(GuiCommandType.SOFTWARE_FOCUS_CONFIGURE,
                                  "software_focus.configure is not allowed while z_stack_acquisition is running.")
    assert panel.acquisition_running and panel.operation_poll_timer.isActive()
    controller.request_error.emit(GuiCommandType.ACQUISITION_Z_STACK_STATUS, "Temporary timeout")
    assert panel.operation_poll_timer.isActive()
    controller.operation_status_received.emit({"kind": "z_stack_acquisition", "state": "completed"})
    controller.frame_received.emit({"kind": "z_stack", "planes": 5, "stack_shape": [5, 4, 3]})
    assert panel.status_label.text().startswith("Last z-stack: 5")
    assert not panel.operation_poll_timer.isActive()
    assert focus.configure_imaging_button.isEnabled()
    panel.acquire_button.click()
    controller.request_error.emit(GuiCommandType.ACQUISITION_TAKE_Z_STACK, "Rejected start")
    assert not panel.acquisition_running and not panel.operation_poll_timer.isActive()
    panel.close()
    focus.close()


def test_log_panel_frontend_and_backend_have_independent_cursors(app, monkeypatch):
    import logging
    from evomachine.gui.log_buffer import GuiLogBufferHandler
    from evomachine.gui.panels.logs import ApplicationLogPanel
    from tests.gui.test_panels import FakeController

    handler = GuiLogBufferHandler()
    logger = logging.Logger("frontend-test")
    logger.addHandler(handler)
    monkeypatch.setattr("evomachine.gui.panels.logs.gui_log_handler", handler)
    panel = ApplicationLogPanel(FakeController())
    panel.update_logs({"records": [{"sequence": 200, "message": "backend error", "level": "ERROR"}],
                       "latest_sequence": 200})
    logger.error("frontend error")
    panel.refresh()
    logger.error("frontend callback")
    panel.refresh()  # Local messages still appear while the backend request is pending.
    contents = panel.log_view.toPlainText()
    assert all(text in contents for text in ("backend error", "frontend error", "frontend callback"))
    assert panel.latest_sequence == 200
    assert panel._local_sequence == 2
    panel.refresh()
    assert panel.log_view.toPlainText() == contents
    panel.poll_timer.stop()
    panel.close()
