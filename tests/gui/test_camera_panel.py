"""Focused camera controls checks without hardware or a Napari viewer."""

import os

import pytest

if os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1":
    pytest.skip("Qt widget tests are opt-in in headless environments.", allow_module_level=True)

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import QApplication

from evomachine.gui.panels.camera import CameraPanel


class CameraController(QObject):
    camera_status_received = pyqtSignal(dict)
    frame_received = pyqtSignal(dict)
    lifecycle_status_received = pyqtSignal(dict)
    strategy_status_received = pyqtSignal(dict)
    response_error = pyqtSignal(str)
    request_error = pyqtSignal(object, str)

    def __init__(self):
        super().__init__()
        self.exposures = []

    def refresh_camera(self):
        pass

    def set_camera_exposure(self, exposure):
        self.exposures.append(exposure)

    def acquire_frame(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_camera_exposure_is_visible_and_only_set_submits(app):
    controller = CameraController()
    panel = CameraPanel(controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.show()
    assert panel.exposure_input.isVisible()
    assert panel.set_exposure_button.isVisible()
    row = panel.layout().itemAt(1).layout()
    assert row.itemAt(1).widget() is panel.exposure_input
    assert row.itemAt(2).widget() is panel.set_exposure_button
    assert panel.set_exposure_button.text() == "Set"
    panel.exposure_input.setValue(150.0)
    assert not controller.exposures
    panel.set_exposure_button.click()
    assert controller.exposures == [150.0]
    assert "exposure" not in {field.key for field in panel._config_fields()}
    panel.update_strategy_status({"running": True})
    assert not panel.exposure_input.isEnabled()
    assert not panel.set_exposure_button.isEnabled()
    panel.close()


def test_camera_cached_status_preserves_unsent_exposure_edit_and_static_details(app):
    controller = CameraController()
    panel = CameraPanel(controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_status({
        "is_initialised": True,
        "is_alive": True,
        "exposure": 200.0,
        "default_exposure": 200.0,
        "image_shape": [20, 30],
        "dtype": "uint16",
        "readout_mode": "fast",
    })
    panel.exposure_input.setValue(150.0)
    panel.update_status({"cached": True, "exposure": 200.0, "is_alive": True})
    assert panel.exposure_input.value() == 150.0
    assert "200.0 ms" in panel.exposure_label.text()
    assert panel.image_label.text() == "image: [20, 30], dtype: uint16"
    assert panel.readout_label.text() == "readout: fast"
    assert not controller.exposures
    panel.set_exposure_button.click()
    panel.update_status({"cached": True, "exposure": 150.0})
    assert panel.exposure_input.value() == 150.0
    panel.update_status({"cached": True, "exposure": 250.0})
    assert panel.exposure_input.value() == 250.0
    assert controller.exposures == [150.0]
    panel.close()
