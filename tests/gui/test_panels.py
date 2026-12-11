from __future__ import annotations

import os

import numpy as np
import pytest

if os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1":
    pytest.skip("Qt widget tests are opt-in in headless environments.", allow_module_level=True)

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from evomachine.filemanager import FileNameField
from evomachine.gui.central_workspace import (
    CentralVisualWorkspace,
    DMD_FRAME_THICKNESS,
    DMD_LAYER,
    MICROSCOPE_LAYER,
)
from evomachine.gui.docks.controller_status import PeripheralControllerStatusDock
from evomachine.gui.docks import controls as controls_module
from evomachine.gui.docks.controls import EvoMachineControlsDock
from evomachine.gui.image_payloads import array_to_preview_payload, stack_to_preview_payload
from evomachine.gui.panels.acquisition import (
    ACQUISITION_LED_TYPES,
    AcquisitionConfigurationDialog,
    FilenamePatternDialog,
    FrameAcquisitionSettingsPanel,
    ManualAcquisitionPanel,
    ManualAcquisitionSaveConfig,
    OutputConfigurationPanel,
    SavedImageLoaderPanel,
    ZStackSettingsPanel,
)
from evomachine.gui.panels.autofocus import AutofocusPanel
from evomachine.gui.panels.camera import CameraPanel
from evomachine.gui.panels.common import (
    NoWheelComboBox,
    NoWheelDoubleSpinBox,
    NoWheelSpinBox,
)
from evomachine.gui.panels.config_dialog import ConfigDialog, ConfigFieldSpec, ConfigForm
from evomachine.gui.panels.dmd import DmdPanel
from evomachine.gui.panels.filterwheel import FilterWheelPanel
from evomachine.gui.panels.leds import LedManagerPanel
from evomachine.gui.panels.logs import ApplicationLogPanel
from evomachine.gui.panels.software_focus import FocusCropDialog, SoftwareFocusPanel
from evomachine.gui.panels.stage import StagePanel
from evomachine.gui.panels.strategy import FovSetupPanel, StrategySetupPanel
from evomachine.gui.protocol import GuiCommandType
from evomachine.types import FilterWheelType, LEDType


_QT_APP: QApplication | None = None


class FakeWheelEvent:
    def __init__(self):
        self.ignored = False

    def ignore(self) -> None:
        self.ignored = True


class FakeController(QObject):
    controller_status_received = pyqtSignal(dict)
    stage_coordinates_received = pyqtSignal(dict)
    stage_status_received = pyqtSignal(dict)
    camera_status_received = pyqtSignal(dict)
    virtual_image_source_received = pyqtSignal(dict)
    acquisition_files_received = pyqtSignal(list)
    acquisition_directory_received = pyqtSignal(dict)
    output_configuration_received = pyqtSignal(dict)
    acquisition_loading_directory_received = pyqtSignal(str)
    frame_received = pyqtSignal(dict)
    filter_wheel_status_received = pyqtSignal(dict)
    led_list_received = pyqtSignal(list)
    led_state_received = pyqtSignal(dict)
    dmd_status_received = pyqtSignal(dict)
    dmd_calibration_points_received = pyqtSignal(dict)
    autofocus_status_received = pyqtSignal(dict)
    software_focus_status_received = pyqtSignal(dict)
    focus_defaults_received = pyqtSignal(dict)
    strategy_focus_received = pyqtSignal(dict)
    reference_focus_received = pyqtSignal(dict)
    operation_status_received = pyqtSignal(dict)
    logs_received = pyqtSignal(dict)
    strategies_received = pyqtSignal(list)
    strategy_status_received = pyqtSignal(dict)
    strategy_generation_received = pyqtSignal(dict)
    autostrat_strategies_received = pyqtSignal(list)
    autostrat_strategy_received = pyqtSignal(dict)
    autostrat_validation_received = pyqtSignal(dict)
    autostrat_configuration_received = pyqtSignal(dict)
    lifecycle_status_received = pyqtSignal(dict)
    response_error = pyqtSignal(str)
    request_error = pyqtSignal(object, str)
    fovs_received = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.calls = []

    def ping(self):
        """Record one combined lifecycle and peripheral status refresh."""
        self.calls.append(("ping",))

    def initialise_devices(self):
        """Record an Automaton device-initialisation request."""
        self.calls.append(("initialise_devices",))

    def stop(self):
        """Record an Automaton stop request."""
        self.calls.append(("stop",))

    def shutdown_automaton(self):
        """Record an Automaton shutdown request."""
        self.calls.append(("shutdown_automaton",))

    def refresh_focus_defaults(self):
        pass

    def show_latest_software_focus_stack(self):
        self.calls.append(("show_latest_software_focus_stack",))

    def refresh_reference_focus(self):
        pass

    def configure_reference_focus(self, config):
        self.calls.append(("configure_reference_focus", config))

    def run_reference_focus(self, action="run"):
        self.calls.append(("run_reference_focus", action))

    def edit_reference_focus(self, action, smoothing=None):
        self.calls.append(("edit_reference_focus", action, smoothing))

    def cancel_reference_focus(self):
        self.calls.append(("cancel_reference_focus",))

    def refresh_reference_operation(self):
        self.calls.append(("refresh_reference_operation",))

    def decide_strategy_reference(self, identifier, accepted):
        self.calls.append(("decide_strategy_reference", identifier, accepted))

    def refresh_stage(self):
        self.calls.append(("refresh_stage",))

    def refresh_logs(self, after_sequence=0):
        self.calls.append(("refresh_logs", after_sequence))

    def initialise_fovs(self, fovs, use_autofocus=False, focus_config=None):
        self.calls.append(("initialise_fovs", fovs, use_autofocus, focus_config))

    def move_to_fov(self, fov_id):
        self.calls.append(("move_to_fov", fov_id))

    def refresh_fov_movement_operation(self):
        self.calls.append(("refresh_fov_movement_operation",))

    def move_stage_relative(self, dx, dy, dz):
        self.calls.append(("move_stage_relative", dx, dy, dz))

    def move_stage_absolute(self, x, y, z):
        self.calls.append(("move_stage_absolute", x, y, z))

    def move_stage_fov(self, direction, multiplier=1.0):
        self.calls.append(("move_stage_fov", direction, multiplier))

    def stop_stage(self):
        self.calls.append(("stop_stage",))

    def refresh_stage_movement_operation(self):
        self.calls.append(("refresh_stage_movement_operation",))

    def return_stage_to_origin(self):
        self.calls.append(("return_stage_to_origin",))

    def zero_stage_coordinates(self):
        self.calls.append(("zero_stage_coordinates",))

    def refresh_cached_controller_status(self):
        self.calls.append(("refresh_cached_controller_status",))

    def refresh_camera(self):
        self.calls.append(("refresh_camera",))

    def set_camera_exposure(self, exposure):
        self.calls.append(("set_camera_exposure", exposure))

    def refresh_virtual_image_source(self):
        self.calls.append(("refresh_virtual_image_source",))

    def set_virtual_image_source(self, mode, directory, filename_glob):
        self.calls.append(("set_virtual_image_source", mode, directory, filename_glob))

    def acquire_frame(self, payload=None):
        self.calls.append(("acquire_frame", payload))

    def acquire_z_stack(self, payload=None):
        self.calls.append(("acquire_z_stack", payload))

    def refresh_z_stack_operation(self):
        self.calls.append(("refresh_z_stack_operation",))

    def refresh_acquisition_files(self, directory=None):
        self.calls.append(("refresh_acquisition_files", directory))

    def set_acquisition_directory(self, directory):
        self.calls.append(("set_acquisition_directory", directory))

    def set_acquisition_filename_pattern(self, filename_pattern):
        self.calls.append(("set_acquisition_filename_pattern", filename_pattern))

    def load_acquisition_frame(self, filename, image_transport=None):
        self.calls.append(("load_acquisition_frame", filename, image_transport))

    def refresh_filter_wheel(self):
        self.calls.append(("refresh_filter_wheel",))

    def set_filter_wheel(self, filter_wheel):
        self.calls.append(("set_filter_wheel", filter_wheel))

    def refresh_leds(self):
        self.calls.append(("refresh_leds",))

    def refresh_led_state(self, led):
        self.calls.append(("refresh_led_state", led))

    def set_led(self, led, brightness, duration=None):
        self.calls.append(("set_led", led, brightness, duration))

    def disable_led(self, led):
        self.calls.append(("disable_led", led))

    def disable_all_leds(self):
        self.calls.append(("disable_all_leds",))

    def refresh_dmd(self):
        self.calls.append(("refresh_dmd",))

    def display_dmd_pattern(self, pattern, config=None, warp=True):
        self.calls.append(("display_dmd_pattern", pattern, config, warp))

    def load_dmd_pattern(self, filename):
        self.calls.append(("load_dmd_pattern", filename))

    def display_loaded_dmd_pattern(self):
        self.calls.append(("display_loaded_dmd_pattern",))

    def calibrate_dmd(self):
        self.calls.append(("calibrate_dmd",))

    def refresh_dmd_calibration_operation(self):
        self.calls.append(("refresh_dmd_calibration_operation",))

    def cancel_dmd_calibration(self):
        self.calls.append(("cancel_dmd_calibration",))

    def load_dmd_calibration(self, filename):
        self.calls.append(("load_dmd_calibration", filename))

    def request_dmd_calibration_points(self):
        self.calls.append(("request_dmd_calibration_points",))

    def refresh_autofocus(self):
        self.calls.append(("refresh_autofocus",))

    def configure_autofocus(self, config=None):
        self.calls.append(("configure_autofocus", config))

    def initialise_autofocus(self, lock_after_initialise=False, config=None):
        self.calls.append(("initialise_autofocus", lock_after_initialise, config))

    def refresh_autofocus_calibration_operation(self):
        self.calls.append(("refresh_autofocus_calibration_operation",))

    def cancel_autofocus_calibration(self):
        self.calls.append(("cancel_autofocus_calibration",))

    def lock_autofocus(self):
        self.calls.append(("lock_autofocus",))

    def unlock_autofocus(self):
        self.calls.append(("unlock_autofocus",))

    def reset_autofocus_offset(self):
        self.calls.append(("reset_autofocus_offset",))

    def disable_autofocus(self):
        self.calls.append(("disable_autofocus",))

    def refresh_software_focus(self):
        self.calls.append(("refresh_software_focus",))

    def configure_software_focus(self, config):
        self.calls.append(("configure_software_focus", config))

    def run_software_focus(self, action="run"):
        """Record a unified software-focus action."""
        self.calls.append(("run_software_focus", action))

    def edit_software_focus(self, action, smoothing=None):
        """Record a unified reference-profile edit."""
        self.calls.append(("edit_software_focus", action, smoothing))

    def cancel_software_focus(self):
        """Record cancellation of the unified focus operation."""
        self.calls.append(("cancel_software_focus",))

    def refresh_software_focus_operation(self):
        self.calls.append(("refresh_software_focus_operation",))

    def refresh_strategies(self):
        self.calls.append(("refresh_strategies",))

    def refresh_strategy_status(self):
        self.calls.append(("refresh_strategy_status",))

    def set_strategy(self, name, file_path=None):
        self.calls.append(("set_strategy", name, file_path))

    def generate_strategy(self, prompt):
        self.calls.append(("generate_strategy", prompt))

    def cancel_strategy_generation(self):
        self.calls.append(("cancel_strategy_generation",))

    def configure_autostrat(
            self, *, api_key, provider, model, base_url, preset
    ):
        self.calls.append(
            ("configure_autostrat", api_key, provider, model, base_url, preset)
        )

    def refresh_strategy_generation(self):
        self.calls.append(("refresh_strategy_generation",))

    def refresh_autostrat_strategies(self):
        self.calls.append(("refresh_autostrat_strategies",))

    def load_autostrat_strategy(self, name):
        self.calls.append(("load_autostrat_strategy", name))

    def save_autostrat_strategy(self, name, source, *, overwrite=False):
        self.calls.append(("save_autostrat_strategy", name, source, overwrite))

    def validate_autostrat_strategy(self, source):
        self.calls.append(("validate_autostrat_strategy", source))

    def set_generated_strategy(self, generation_id):
        self.calls.append(("set_generated_strategy", generation_id))

    def set_autostrat_strategy(self, name, source):
        self.calls.append(("set_autostrat_strategy", name, source))

    def start_strategy(self):
        self.calls.append(("start_strategy",))

    def stop_strategy(self):
        self.calls.append(("stop_strategy",))


def _app():
    global _QT_APP
    _QT_APP = QApplication.instance() or _QT_APP or QApplication([])
    return _QT_APP


def test_config_inputs_ignore_wheel_events() -> None:
    _app()
    dialog = ConfigDialog(
        title="Wheel-safe inputs",
        fields=[
            ConfigFieldSpec("Integer", "integer", 3, kind="int"),
            ConfigFieldSpec("Float", "float", 2.5, kind="float"),
            ConfigFieldSpec(
                "Choice",
                "choice",
                "second",
                kind="choice",
                choices=("first", "second"),
            ),
        ],
    )
    expected_types = {
        "integer": NoWheelSpinBox,
        "float": NoWheelDoubleSpinBox,
        "choice": NoWheelComboBox,
    }

    for key, expected_type in expected_types.items():
        widget = dialog._widgets[key]
        event = FakeWheelEvent()
        value_before = ConfigDialog._widget_value(widget)

        assert isinstance(widget, expected_type)
        widget.wheelEvent(event)
        assert event.ignored
        assert ConfigDialog._widget_value(widget) == value_before


def test_config_help_is_available_on_labels_and_disabled_inputs() -> None:
    """Configuration help remains visible on both labels and read-only widgets."""
    _app()
    field = ConfigFieldSpec(
        "Reported value",
        "reported_value",
        12,
        editable=False,
        help_text="Read-only value reported by the connected device.",
    )
    form = ConfigForm([field])
    label = next(label for label in form.findChildren(QLabel) if label.text() == field.label)

    assert label.toolTip() == field.help_text
    assert form._widgets[field.key].toolTip() == field.help_text
    assert not form._widgets[field.key].isEnabled()


def test_config_fields_always_supply_meaningful_hover_help() -> None:
    """Every configuration field supplies non-empty help, including legacy fields."""
    fields = [
        ConfigFieldSpec("Exposure", "exposure", 100, minimum=1, maximum=1000),
        ConfigFieldSpec("Status", "status", "ready", editable=False),
        ConfigFieldSpec("Mode", "mode", "a", kind="choice", choices=("a", "b")),
    ]

    assert all(field.help_text.strip() for field in fields)
    assert "1 to 1000" in fields[0].help_text
    assert "Read-only" in fields[1].help_text
    assert "a, b" in fields[2].help_text


def test_controls_dock_keeps_main_controls_beside_workflow_tabs(monkeypatch) -> None:
    _app()

    class StubController(QObject):
        strategy_focus_received = pyqtSignal(dict)
        def close(self) -> None:
            pass

        def probe_image_transport(self) -> None:
            pass

    seen_controllers = []

    class StubDevicePanel(QWidget):
        """Record the controller supplied to a device tab."""

        def __init__(self, controller):
            super().__init__()
            seen_controllers.append(controller)

    for panel_name in ("StagePanel", "LedManagerPanel", "CameraPanel", "DmdPanel", "FilterWheelPanel"):
        monkeypatch.setattr(controls_module, panel_name, StubDevicePanel)

    class StubControlsDock(EvoMachineControlsDock):
        def _placeholder(self) -> QWidget:
            seen_controllers.append(self.controller)
            return QWidget()

        def _build_acquisition_tab(self) -> QWidget:
            return self._placeholder()

        def _build_strategy_tab(self) -> QWidget:
            return self._placeholder()

        def _build_focus_tab(self) -> QWidget:
            return self._placeholder()

    monkeypatch.setattr(controls_module, "EvoMachineGuiController", StubController)

    dock = StubControlsDock()

    assert dock.controls_splitter.count() == 2
    assert dock.controls_splitter.widget(0) is dock.main_controls
    assert dock.controls_splitter.widget(1) is dock.workflow_tabs
    assert dock.sizePolicy().verticalPolicy() == QSizePolicy.Expanding
    assert dock.controls_splitter.sizePolicy().verticalPolicy() == QSizePolicy.Expanding
    assert dock.main_controls.sizePolicy().verticalPolicy() == QSizePolicy.Expanding
    assert all(
        scroll_area.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        for scroll_area in dock.findChildren(QScrollArea)
    )
    assert dock.main_controls.title() == "Device Controls"
    assert [dock.device_tabs.tabText(index) for index in range(dock.device_tabs.count())] == [
        "Stage",
        "LEDs/FW",
        "Camera",
        "DMD",
    ]
    assert [dock.workflow_tabs.tabText(index) for index in range(dock.workflow_tabs.count())] == [
        "Acquisition",
        "Strategy",
        "Focus",
    ]
    assert seen_controllers == [dock.controller] * 8
    combined = dock.device_tabs.widget(1).widget()
    assert isinstance(combined.layout().itemAt(0).widget(), StubDevicePanel)
    assert combined.layout().itemAt(1).widget().text() == "Filter Wheel"
    assert isinstance(combined.layout().itemAt(2).widget(), StubDevicePanel)


def test_controller_status_is_flat_and_uses_one_refresh_action() -> None:
    """The status dock exposes flat lifecycle and controller status with one refresh."""
    _app()

    class StubController(QObject):
        """Record status and lifecycle actions from the flat panel."""

        lifecycle_status_received = pyqtSignal(dict)
        controller_status_received = pyqtSignal(dict)
        request_error = pyqtSignal(object, str)

        def __init__(self):
            super().__init__()
            self.calls = []

        def ping(self) -> None:
            self.calls.append("ping")

        def refresh_cached_controller_status(self) -> None:
            self.calls.append("cached_status")

        def initialise_devices(self) -> None:
            self.calls.append("initialise")

        def stop(self) -> None:
            self.calls.append("stop")

        def shutdown_automaton(self) -> None:
            self.calls.append("shutdown")

    controller = StubController()
    dock = PeripheralControllerStatusDock(controller=controller)
    panel = dock.controller_status_panel
    labels = [label.text() for label in panel.findChildren(QLabel)]

    assert not hasattr(dock, "automaton_panel")
    assert "Peripheral Controllers" not in labels
    assert not any(text.startswith("Key:") for text in labels)
    assert panel.refresh_button.text() == "Refresh Status"
    assert panel.layout().itemAt(0).layout().itemAt(0).widget() is panel.initialise_button
    assert panel.layout().itemAt(1).widget() is panel.automaton_row
    assert panel.layout().itemAt(2).layout() is panel.rows_layout
    assert panel.automaton_row.dot.accessibleName() == "Disconnected"
    panel.refresh_button.click()
    assert controller.calls == ["ping"]
    panel.refresh_timer.timeout.emit()
    assert controller.calls == ["ping", "cached_status"]
    assert panel.refresh_timer.interval() == 1000
    controller.lifecycle_status_received.emit({
        "devices_initialised": True,
        "strategy_active": True,
        "stopped": False,
        "shutdown": False,
    })
    assert panel.automaton_row.dot.accessibleName() == "Connected"
    assert "strategy running: True" in panel.automaton_row.description_label.text()
    controller.controller_status_received.emit({
        "controllers": [
            {
                "name": "Virtual controller",
                "connected": True,
                "is_initialised": True,
                "is_alive": True,
                "owners": ["camera"],
            }
        ],
        "checked_at": "2026-11-24T10:20:30+00:00",
    })
    peripheral_row = panel.rows_layout.itemAt(0).widget()
    assert peripheral_row.dot.accessibleName() == "Connected"
    assert peripheral_row.frameShape() == peripheral_row.NoFrame

    panel.initialise_button.click()
    panel.stop_button.click()
    panel.shutdown_button.click()
    assert controller.calls[-3:] == ["initialise", "stop", "shutdown"]

    controller.request_error.emit(GuiCommandType.PING, "connection failed")
    assert panel.automaton_row.dot.accessibleName() == "Disconnected"
    assert panel.refresh_button.isEnabled()


def test_central_workspace_uses_two_exclusive_layers_and_plane_metadata(monkeypatch) -> None:
    """Camera stacks and DMD previews remain separate and metadata follows the plane."""
    _app()
    import napari

    controller = FakeController()
    viewer = napari.Viewer(show=False)
    fit_calls = []
    monkeypatch.setattr(
        "evomachine.gui.central_workspace.fit_central_viewer",
        lambda selected_viewer: fit_calls.append(selected_viewer),
    )
    try:
        workspace = CentralVisualWorkspace(viewer, controller)
        assert [layer.name for layer in viewer.layers] == [
            MICROSCOPE_LAYER,
            DMD_LAYER,
            "Focus crops",
        ]
        assert workspace.microscope_layer.visible
        assert not workspace.dmd_layer.visible
        assert workspace.microscope_layer.bounding_box.visible
        assert workspace.microscope_layer.bounding_box.lines
        assert not workspace.microscope_layer.bounding_box.points
        assert workspace.microscope_layer.bounding_box.line_thickness == DMD_FRAME_THICKNESS
        assert np.allclose(
            workspace.microscope_layer.bounding_box.line_color,
            np.array([1.0, 48 / 255, 48 / 255, 1.0]),
        )
        assert workspace.dmd_layer.bounding_box.visible
        assert workspace.dmd_layer.bounding_box.lines
        assert not workspace.dmd_layer.bounding_box.points
        assert workspace.dmd_layer.bounding_box.line_thickness == DMD_FRAME_THICKNESS
        assert np.allclose(
            workspace.dmd_layer.bounding_box.line_color,
            np.array([1.0, 48 / 255, 48 / 255, 1.0]),
        )
        workspace.update_focus_crops({
            "config": {
                "cropping_boxes": [
                    {"x_left": 2, "y_top": 3, "x_right": 12, "y_bottom": 13},
                    {"x_left": 20, "y_top": 30, "x_right": 40, "y_bottom": 50},
                ]
            }
        })
        assert len(workspace.focus_crop_layer.data) == 2
        assert workspace.focus_crop_layer.visible
        workspace.select_display(1)
        assert not workspace.focus_crop_layer.visible
        workspace.select_display(0)
        assert workspace.focus_crop_layer.visible

        stack = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
        workspace.update_frame({
            "kind": "z_stack",
            "stack_preview": stack_to_preview_payload(stack),
            "stack_shape": list(stack.shape),
            "dtype": "uint16",
            "fov_id": 7,
            "planes": 3,
            "z_positions": [1.0, 2.0, 3.0],
            "saved_paths": ["/tmp/p0.tiff", "/tmp/p1.tiff", "/tmp/p2.tiff"],
        })
        viewer.camera.zoom = 7.0
        workspace.update_last_stack(stack + 1)
        assert viewer.camera.zoom == 7.0
        viewer.dims.set_current_step(0, 1)
        workspace._on_dims_step_changed()
        assert "plane 2/3" in workspace.metadata_text.text()
        assert "Z 2.0" in workspace.metadata_text.text()
        assert "p1.tiff" in workspace.metadata_text.text()

        camera_data = np.asarray(workspace.microscope_layer.data)
        dmd = np.zeros((10, 20), dtype=np.uint8)
        workspace.update_dmd_status({
            "last_pattern": "test pattern",
            "width_height": [20, 10],
            "calibration_file": "/tmp/calibration.json",
            "preview": array_to_preview_payload(dmd),
        })
        assert np.array_equal(workspace.microscope_layer.data, camera_data)
        workspace.display_tabs.setCurrentIndex(1)
        assert not workspace.microscope_layer.visible
        assert workspace.dmd_layer.visible
        assert "test pattern" in workspace.metadata_text.text()
        assert fit_calls == [viewer, viewer, viewer, viewer, viewer]
    finally:
        viewer.close()


def test_scrollable_control_column_wraps_labels_and_sizes_buttons_for_font() -> None:
    _app()
    contents = QWidget()
    label = QLabel("A status message that must fit within the control column.")
    button = QPushButton("A long action label")
    layout = QVBoxLayout()
    layout.addWidget(label)
    layout.addWidget(button)
    contents.setLayout(layout)

    scroll_area = EvoMachineControlsDock._scrollable_tab(contents)

    assert label.wordWrap()
    assert label.minimumWidth() == 0
    assert label.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
    assert button.minimumWidth() == 0
    assert button.minimumHeight() >= button.fontMetrics().height() + 10
    assert button.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
    assert button.sizePolicy().verticalPolicy() == QSizePolicy.Fixed
    assert scroll_area.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff


def test_camera_led_and_filter_action_buttons_share_fixed_heights() -> None:
    """Frequently adjacent device actions use the central fixed-height policy."""
    _app()
    camera = CameraPanel(controller=FakeController())
    leds = LedManagerPanel(controller=FakeController())
    filter_wheel = FilterWheelPanel(controller=FakeController())
    panels_and_buttons = (
        (camera, (camera.refresh_button, camera.configure_button, camera.acquire_frame_button)),
        (leds, (leds.refresh_button, leds.configure_button)),
        (filter_wheel, (filter_wheel.refresh_button, filter_wheel.configure_button)),
    )

    for panel, buttons in panels_and_buttons:
        EvoMachineControlsDock._make_panel_contents_responsive(panel)
        minimum_heights = {button.minimumHeight() for button in buttons}
        assert len(minimum_heights) == 1
        assert all(
            button.sizePolicy().verticalPolicy() == QSizePolicy.Fixed
            for button in buttons
        )


def test_device_tabs_use_flat_top_aligned_panel_contents() -> None:
    """Device panels omit redundant outer boxes and keep their controls at the top."""
    _app()
    controller = FakeController()
    panels = (
        StagePanel(controller),
        LedManagerPanel(controller),
        CameraPanel(controller),
        DmdPanel(controller),
        FilterWheelPanel(controller),
    )

    assert all(not isinstance(panel, QGroupBox) for panel in panels)
    assert all(panel.layout().itemAt(panel.layout().count() - 1).spacerItem() for panel in panels)
    assert panels[2].layout().indexOf(panels[2].exposure_label) >= 0
    led_labels = {label.text() for label in panels[1].findChildren(QLabel)}
    dmd_labels = {label.text() for label in panels[3].findChildren(QLabel)}
    filter_labels = {label.text() for label in panels[4].findChildren(QLabel)}
    assert {"SyncBoard", "ASI Tiger", "KWR103"} <= led_labels
    assert {"Patterns", "Pattern config", "Custom pattern", "Calibration", "Utilities"} <= dmd_labels
    assert {"Positions", "Actions"} <= filter_labels


def test_stage_panel_sends_relative_delta_move_request() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.x_input.setValue(1)
    panel.y_input.setValue(2)
    panel.z_input.setValue(3)

    panel._move_delta()

    assert controller.calls == [("move_stage_relative", 1.0, 2.0, 3.0)]


def test_stage_panel_sends_absolute_target_move_request() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.absolute_x_input.setValue(10)
    panel.absolute_y_input.setValue(20)
    panel.absolute_z_input.setValue(30)

    panel._move_absolute()

    assert controller.calls == [("move_stage_absolute", 10.0, 20.0, 30.0)]
    assert panel.relative_movement_group.title() == "Relative movement"
    assert panel.absolute_movement_group.title() == "Absolute movement"


def test_stage_panel_blocks_only_z_movement_while_autofocus_is_locked() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.x_input.setValue(1)
    panel.y_input.setValue(2)
    panel.z_input.setValue(3)

    controller.autofocus_status_received.emit({"is_locked": True})

    assert panel.x_input.isEnabled()
    assert panel.y_input.isEnabled()
    assert panel.move_button.isEnabled()
    assert panel.absolute_move_button.isEnabled()
    assert all(button.isEnabled() for button in panel.fov_buttons)
    assert not panel.z_input.isEnabled()
    assert not panel.absolute_z_input.isEnabled()
    assert not panel.origin_button.isEnabled()

    panel._move_delta()
    assert controller.calls == [("move_stage_relative", 1.0, 2.0, None)]

    panel.update_operation_status({"kind": "stage_movement", "state": "completed"})
    panel.absolute_x_input.setValue(10)
    panel.absolute_y_input.setValue(20)
    panel.absolute_z_input.setValue(30)
    panel._move_absolute()
    assert controller.calls[-1] == ("move_stage_absolute", 10.0, 20.0, None)

    panel.update_operation_status({"kind": "stage_movement", "state": "completed"})
    controller.autofocus_status_received.emit({"is_locked": False})
    assert panel.z_input.isEnabled()
    assert panel.absolute_z_input.isEnabled()
    assert panel.origin_button.isEnabled()


def test_stage_movement_sections_align_coordinate_fields_with_equal_spacing() -> None:
    _app()
    panel = StagePanel(controller=FakeController())
    panel.resize(360, 900)
    panel.show()
    QApplication.processEvents()

    relative_inputs = (panel.x_input, panel.y_input, panel.z_input)
    absolute_inputs = (
        panel.absolute_x_input,
        panel.absolute_y_input,
        panel.absolute_z_input,
    )

    assert [field.prefix() for field in relative_inputs] == [
        "ΔX (µm): ",
        "ΔY (µm): ",
        "ΔZ (µm): ",
    ]
    assert [field.prefix() for field in absolute_inputs] == [
        "X (µm): ",
        "Y (µm): ",
        "Z (µm): ",
    ]
    assert all(field.alignment() == Qt.AlignCenter for field in (*relative_inputs, *absolute_inputs))
    assert panel.relative_movement_group.layout().spacing() == 8
    assert panel.absolute_movement_group.layout().spacing() == 8
    assert len({field.geometry().center().x() for field in relative_inputs}) == 1
    assert len({field.geometry().center().x() for field in absolute_inputs}) == 1
    assert relative_inputs[1].y() - relative_inputs[0].y() == (
        absolute_inputs[1].y() - absolute_inputs[0].y()
    )
    assert relative_inputs[2].y() - relative_inputs[1].y() == (
        absolute_inputs[2].y() - absolute_inputs[1].y()
    )


def test_stage_panel_updates_absolute_position_and_targets_from_movement_result() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)

    controller.stage_coordinates_received.emit(
        {"coordinate": {"x": 10.5, "y": -20.25, "z": 30.0}}
    )

    assert panel.coordinate_label.text() == (
        "Current absolute position: x: 11, y: -20, z: 30"
    )
    assert panel.absolute_x_input.decimals() == 0
    assert panel.absolute_x_input.value() == 11
    assert panel.absolute_y_input.value() == -20
    assert panel.absolute_z_input.value() == 30.0


def test_stage_panel_disables_all_movement_controls_until_operation_finishes() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel._move_delta()
    panel._move_camera_fov("RIGHT")
    panel._return_to_origin()

    assert controller.calls == [("move_stage_relative", 0.0, 0.0, 0.0)]
    assert not panel.move_button.isEnabled()
    assert not panel.absolute_move_button.isEnabled()
    assert not panel.origin_button.isEnabled()
    assert all(not button.isEnabled() for button in panel.fov_buttons)
    assert panel.stop_button.isEnabled()

    panel.update_operation_status({"kind": "stage_movement", "state": "completed"})
    assert panel.move_button.isEnabled()
    assert panel.absolute_move_button.isEnabled()
    assert panel.origin_button.isEnabled()
    assert all(button.isEnabled() for button in panel.fov_buttons)


def test_narrow_control_columns_use_compact_action_labels() -> None:
    _app()
    controller = FakeController()
    stage = StagePanel(controller=controller)
    dmd = DmdPanel(controller=controller)
    autofocus = AutofocusPanel(controller=controller)
    fovs = FovSetupPanel(controller=controller)

    assert stage.move_button.text() == "Move Relative"
    assert stage.absolute_move_button.text() == "Move Absolute"
    assert dmd.select_custom_pattern_button.text() == "Choose File…"
    assert dmd.display_custom_pattern_button.text() == "Display"
    assert dmd.calibration_buttons["calibrate"].text() == "Calibrate"
    assert dmd.load_calibration_button.text() == "Load"
    assert dmd.show_calibration_plot_button.text() == "Show Plot"
    assert autofocus.run_calibration_button.text() == "Calibrate"
    assert not hasattr(autofocus, "lock_after_calibration_checkbox")
    assert fovs.add_button.text() == "Add current"
    assert fovs.remove_button.text() == "Remove Selected"
    assert not hasattr(fovs, "use_autofocus_checkbox")
    assert fovs.initialise_button.text() == "Initialise"


def test_stage_panel_displays_active_limits() -> None:
    _app()
    panel = StagePanel(controller=FakeController())

    panel.update_status(
        {
            "coordinate_bounds": {
                "low": {"x": -10, "y": -20, "z": -30},
                "high": {"x": 10, "y": 20, "z": 30},
            }
        }
    )

    assert panel.limits_label.text() == (
        "active limits (µm):\nX [-10, 10]\nY [-20, 20]\nZ [-30, 30]"
    )


def test_stage_panel_sends_return_to_origin_request() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.origin_button.click()

    assert controller.calls == [("return_stage_to_origin",)]


def test_stage_panel_zero_button_is_above_configure_and_disabled_during_movement() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    assert not panel.zero_button.isEnabled()
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.zero_button.click()
    assert controller.calls == [("zero_stage_coordinates",)]
    buttons = panel.zero_button.parentWidget().layout().itemAt(6).layout()
    assert buttons.itemAtPosition(1, 0).widget() is panel.zero_button
    assert buttons.itemAtPosition(2, 0).widget() is panel.configure_button
    panel.update_strategy_status({"running": True})
    assert not panel.zero_button.isEnabled()
    panel.update_strategy_status({"running": False})
    panel.update_operation_status({"kind": "stage_movement", "state": "running"})
    assert not panel.zero_button.isEnabled()
    panel.update_operation_status({"kind": "stage_movement", "state": "completed"})
    assert panel.zero_button.isEnabled()


def test_stage_panel_sends_camera_fov_move_request() -> None:
    _app()
    controller = FakeController()
    panel = StagePanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel._move_camera_fov("RIGHT")

    assert controller.calls == [("move_stage_fov", "RIGHT", 1.0)]


def test_camera_panel_sends_set_exposure_request() -> None:
    _app()
    controller = FakeController()
    panel = CameraPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.exposure_input.setValue(150)

    panel._set_exposure()

    assert controller.calls == [("set_camera_exposure", 150.0)]


def test_camera_panel_sends_acquire_frame_request() -> None:
    _app()
    controller = FakeController()
    panel = CameraPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.acquire_frame_button.click()

    assert controller.calls == [("acquire_frame", None)]


def test_manual_acquisition_panel_sends_settings_payload() -> None:
    _app()
    controller = FakeController()
    settings_panel = FrameAcquisitionSettingsPanel()
    settings_panel.config_values["normalise"] = True
    panel = ManualAcquisitionPanel(controller=controller, settings_provider=settings_panel.payload)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.acquire_button.click()

    assert controller.calls == [
        (
            "acquire_frame",
            {
                "settings": {
                    "save": False,
                    "normalise": True,
                    "illuminate_dmd": False,
                    "clear_dmd_after": False,
                    "restore_leds_after": True,
                    "disable_leds_after": False,
                },
                "use_current_main_controls": True,
            },
        )
    ]


def test_acquisition_configuration_separates_general_and_device_fields() -> None:
    """General, LED, DMD, and filter settings have distinct configuration dialogs."""
    _app()
    panel = FrameAcquisitionSettingsPanel()

    assert panel.use_current_device_settings.text() == "Use current device settings"
    assert panel.use_current_device_settings.isChecked()
    assert not panel.leds_button.isEnabled()
    assert not panel.dmd_button.isEnabled()
    assert not panel.filter_wheel_button.isEnabled()
    assert {field.key for field in panel._config_fields()} == {
        "exposure",
        "normalise",
        "illuminate_dmd",
        "clear_dmd_after",
        "restore_leds_after",
        "disable_leds_after",
    }
    assert {field.key for field in panel._dmd_config_fields()} == {"dmd_pattern"}
    assert {field.key for field in panel._filter_config_fields()} == {"filter_wheel"}
    assert all(
        field.key.startswith("led_") for field in panel._led_config_fields()
    )

    panel.use_current_device_settings.setChecked(False)

    assert panel.leds_button.isEnabled()
    assert panel.dmd_button.isEnabled()
    assert panel.filter_wheel_button.isEnabled()
    assert "explicit acquisition config" in panel.summary_label.text()


def test_manual_save_state_is_shared_with_frame_and_z_stack_payloads() -> None:
    """The Output Configuration checkbox governs both workflow acquisition payloads."""
    _app()
    controller = FakeController()
    save_config = ManualAcquisitionSaveConfig()
    settings_panel = FrameAcquisitionSettingsPanel(save_config=save_config)
    output_panel = OutputConfigurationPanel(
        controller=controller,
        save_config=save_config,
    )
    controller.calls.clear()

    assert output_panel.save_checkbox is not None
    assert not settings_panel.payload()["settings"]["save"]
    output_panel.save_checkbox.setChecked(True)

    assert save_config.enabled
    assert settings_panel.payload()["settings"]["save"]
    assert any(
        "strategies control their own saving" in label.text()
        for label in output_panel.findChildren(QLabel)
    )
    assert controller.calls == []


def test_strategy_output_configuration_omits_manual_save_control() -> None:
    """Output Configuration instances without shared state do not expose manual saving."""
    _app()
    panel = OutputConfigurationPanel(controller=FakeController())

    assert panel.save_checkbox is None
    assert not any(
        checkbox.text() == "Save manual acquisitions"
        for checkbox in panel.findChildren(QCheckBox)
    )


def test_acquisition_configuration_dialog_shows_virtual_source_controls() -> None:
    """
    Check the virtual backend adds a populated image-source tab.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    source = {
        "supported": True,
        "mode": "folder",
        "directory": "/tmp/images",
        "filename_glob": "P0_*.tiff",
        "usable_count": 3,
        "skipped_count": 1,
        "skipped_files": [{"filename": "/tmp/images/bad.tiff", "reason": "wrong shape"}],
        "next_filename": "/tmp/images/P0_1.tiff",
    }
    dialog = AcquisitionConfigurationDialog(
        fields=[ConfigFieldSpec("Save", "save", False, kind="bool")],
        controller=controller,
        virtual_source=source,
    )

    assert [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())] == [
        "Acquisition Settings",
        "Virtual Image Source",
    ]
    assert dialog.source_mode.currentData() == "folder"
    assert dialog.source_directory.text() == "/tmp/images"
    assert dialog.source_glob.text() == "P0_*.tiff"
    assert "usable: 3" in dialog.source_status_label.text()
    assert "skipped: 1" in dialog.source_status_label.text()
    assert "P0_1.tiff" in dialog.source_status_label.text()


def test_acquisition_configuration_dialog_applies_source_after_server_accepts() -> None:
    """
    Check OK waits for an authoritative source response before accepting.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    source = {
        "supported": True,
        "mode": "random",
        "directory": None,
        "filename_glob": "*.tiff",
        "usable_count": 0,
        "skipped_count": 0,
        "skipped_files": [],
        "next_filename": None,
    }
    dialog = AcquisitionConfigurationDialog(
        fields=[],
        controller=controller,
        virtual_source=source,
    )
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("folder"))
    dialog.source_directory.setText("/tmp/images")
    dialog.source_glob.setText("P0_*.tiff")

    dialog._accept_configuration()

    assert controller.calls == [
        ("set_virtual_image_source", "folder", "/tmp/images", "P0_*.tiff")
    ]
    assert dialog.result() == QDialog.Rejected
    assert not dialog.button_box.isEnabled()

    accepted = dict(source)
    accepted.update({
        "mode": "folder",
        "directory": "/tmp/images",
        "filename_glob": "P0_*.tiff",
        "usable_count": 2,
        "next_filename": "/tmp/images/P0_1.tiff",
    })
    controller.virtual_image_source_received.emit(accepted)

    assert dialog.result() == QDialog.Accepted


def test_acquisition_configuration_dialog_keeps_invalid_source_open() -> None:
    """
    Check validation errors preserve the active dialog and source controls.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    source = {
        "supported": True,
        "mode": "random",
        "directory": None,
        "filename_glob": "*.tiff",
        "usable_count": 0,
        "skipped_count": 0,
        "skipped_files": [],
        "next_filename": None,
    }
    dialog = AcquisitionConfigurationDialog(fields=[], controller=controller, virtual_source=source)
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("folder"))
    dialog.source_directory.setText("/tmp/empty")

    dialog._accept_configuration()
    controller.request_error.emit(GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET, "no files match")

    assert dialog.result() == QDialog.Rejected
    assert dialog.button_box.isEnabled()
    assert "no files match" in dialog.source_status_label.text()


def test_acquisition_configuration_dialog_cancel_sends_no_source_update() -> None:
    """
    Check cancelling source edits leaves the controller untouched.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    source = {
        "supported": True,
        "mode": "random",
        "directory": None,
        "filename_glob": "*.tiff",
        "usable_count": 0,
        "skipped_count": 0,
        "skipped_files": [],
        "next_filename": None,
    }
    dialog = AcquisitionConfigurationDialog(fields=[], controller=controller, virtual_source=source)
    dialog.source_mode.setCurrentIndex(dialog.source_mode.findData("folder"))
    dialog.source_directory.setText("/tmp/images")

    dialog.reject()

    assert controller.calls == []


def test_acquisition_config_does_not_offer_unknown_filter_wheel() -> None:
    """The explicit acquisition filter dialog excludes the unknown sentinel."""
    _app()
    panel = FrameAcquisitionSettingsPanel()

    filter_field = panel._filter_config_fields()[0]

    assert FilterWheelType.UNKNOWN.name not in filter_field.choices


def test_led_controls_and_acquisition_channels_default_to_ten_percent() -> None:
    _app()
    led_panel = LedManagerPanel(controller=FakeController())
    acquisition_panel = FrameAcquisitionSettingsPanel()

    assert all(spin_box.value() == 10.0 for spin_box in led_panel.brightness_inputs.values())
    assert all(
        acquisition_panel.config_values[acquisition_panel._led_brightness_key(led_type)] == 10.0
        for led_type in ACQUISITION_LED_TYPES
    )


def test_z_stack_panel_sends_request() -> None:
    """Z-stack configuration is owned by and submitted from the Z-stack panel."""
    _app()
    controller = FakeController()
    settings_panel = FrameAcquisitionSettingsPanel()
    panel = ZStackSettingsPanel(
        controller=controller, settings_provider=settings_panel.payload
    )
    panel.start_z = -1.0
    panel.end_z = 1.0
    panel.step_z = 0.5
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.acquire_button.click()

    assert controller.calls == [
        (
            "acquire_z_stack",
            {
                "settings": {
                    "save": False,
                    "normalise": False,
                    "illuminate_dmd": False,
                    "clear_dmd_after": False,
                    "restore_leds_after": True,
                    "disable_leds_after": False,
                },
                "use_current_main_controls": True,
                "start_z": -1.0,
                "end_z": 1.0,
                "step_z": 0.5,
            },
        )
    ]


def test_z_stack_defaults_are_relative_ten_micrometres_around_origin() -> None:
    """The Z-stack panel retains the default relative range and step."""
    _app()
    panel = ZStackSettingsPanel(controller=FakeController())

    assert panel.start_z == -10.0
    assert panel.end_z == 10.0
    assert panel.step_z == 1.0


def test_z_stack_configuration_applies_only_after_acceptance(monkeypatch) -> None:
    """Z-stack configuration keeps old values on Cancel and applies accepted values."""
    _app()
    panel = ZStackSettingsPanel(controller=FakeController())
    monkeypatch.setattr(ConfigDialog, "exec_", lambda _dialog: QDialog.Rejected)

    panel.configure_button.click()

    assert (panel.start_z, panel.end_z, panel.step_z) == (-10.0, 10.0, 1.0)

    monkeypatch.setattr(ConfigDialog, "exec_", lambda _dialog: QDialog.Accepted)
    monkeypatch.setattr(
        ConfigDialog,
        "values",
        lambda _dialog: {"start_z": -3.0, "end_z": 4.0, "step_z": 0.5},
    )
    panel.configure_button.click()

    assert (panel.start_z, panel.end_z, panel.step_z) == (-3.0, 4.0, 0.5)
    assert "-3.000 → 4.000" in panel.summary_label.text()


def test_saved_image_loader_panel_sends_load_requests() -> None:
    _app()
    controller = FakeController()
    panel = SavedImageLoaderPanel(controller=controller)
    controller.calls.clear()
    panel.update_file_list([{"label": "test.tiff", "path": "/tmp/test.tiff"}])

    panel.load_button.click()
    panel.force_socket_transport = True
    panel.load_button.click()

    assert controller.calls == [
        ("load_acquisition_frame", "/tmp/test.tiff", None),
        ("load_acquisition_frame", "/tmp/test.tiff", "socket_tiff"),
    ]


def test_saved_image_loader_panel_refreshes_configured_directory() -> None:
    _app()
    controller = FakeController()
    panel = SavedImageLoaderPanel(controller=controller)
    controller.calls.clear()

    panel.refresh_button.click()

    assert controller.calls == [("refresh_acquisition_files", None)]


def test_saved_image_loader_panel_selects_and_displays_loading_directory(monkeypatch) -> None:
    _app()
    controller = FakeController()
    panel = SavedImageLoaderPanel(controller=controller)
    controller.calls.clear()
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        lambda *_args, **_kwargs: "/tmp/images",
    )

    panel.choose_directory_button.click()

    assert controller.calls == [("refresh_acquisition_files", "/tmp/images")]

    panel.update_loading_directory("/tmp/images")

    assert panel.loading_directory == "/tmp/images"
    assert panel.path_label.text() == "loading folder: /tmp/images"


def test_output_configuration_panel_controls_folder_and_pattern(monkeypatch) -> None:
    """
    Check output configuration displays server state and submits both controls.

    Parameters
    ----------
    monkeypatch
        Pytest fixture used to replace modal folder and pattern dialogs.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    panel = OutputConfigurationPanel(controller=controller)
    controller.calls.clear()
    assert panel.title() == "Output Configuration"
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        lambda *_args, **_kwargs: "/tmp/output",
    )

    panel.choose_directory_button.click()

    assert controller.calls == [("set_acquisition_directory", "/tmp/output")]
    panel.update_directory({"directory": "/tmp/output"})
    assert panel.path_label.text() == "folder: /tmp/output"

    panel.update_configuration({
        "directory": "/tmp/output",
        "filename_pattern": "{channel}_{frame_id}",
    })
    assert panel.pattern_label.text() == "pattern: {channel}_{frame_id}"
    monkeypatch.setattr(FilenamePatternDialog, "exec_", lambda _dialog: QDialog.Accepted)
    monkeypatch.setattr(FilenamePatternDialog, "pattern", lambda _dialog: "{timestamp}_{frame_id}")

    panel.modify_pattern_button.click()

    assert controller.calls[-1] == (
        "set_acquisition_filename_pattern",
        "{timestamp}_{frame_id}",
    )


def test_filename_pattern_dialog_validates_and_documents_supported_fields() -> None:
    """
    Check pattern help covers every field and invalid input cannot be accepted.

    Returns
    -------
    None
    """
    _app()
    dialog = FilenamePatternDialog(current_pattern="{frame_id}")

    for field in FileNameField:
        assert f"{{{field.value}}}" in dialog.help_label.text()
    dialog.pattern_input.setText("{experiment}")
    assert not dialog.validate_pattern()
    assert "unsupported fields" in dialog.validation_label.text()
    dialog.accept()
    assert dialog.result() != QDialog.Accepted

    dialog.pattern_input.setText("{{frame}}_{channel}_{frame_id:04d}")
    assert dialog.validation_label.text() == ""
    assert dialog.validate_pattern()
    assert dialog.validation_label.text() == "Pattern is valid."
    dialog.accept()
    assert dialog.result() == QDialog.Accepted


def test_output_configuration_pattern_dialog_cancel_sends_no_update(monkeypatch) -> None:
    """
    Check cancelling the pattern editor leaves server configuration untouched.

    Parameters
    ----------
    monkeypatch
        Pytest fixture used to cancel the modal pattern dialog.

    Returns
    -------
    None
    """
    _app()
    controller = FakeController()
    panel = OutputConfigurationPanel(controller=controller)
    controller.calls.clear()
    monkeypatch.setattr(FilenamePatternDialog, "exec_", lambda _dialog: QDialog.Rejected)

    panel.modify_pattern_button.click()

    assert controller.calls == []


def test_filter_wheel_panel_sends_set_request() -> None:
    """Clicking a filter position immediately sends the existing set request."""
    _app()
    controller = FakeController()
    panel = FilterWheelPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_status(
        {
            "available_filters": [
                {"name": "NO_FILTER", "value": 4},
                {"name": "BLOCKING", "value": 5},
            ],
            "current_filter": {"name": "NO_FILTER", "value": 4},
            "is_initialised": True,
            "is_alive": True,
        }
    )
    assert panel.filter_buttons["NO_FILTER"].isChecked()
    assert controller.calls == []
    panel.filter_buttons["BLOCKING"].click()

    assert controller.calls == [("set_filter_wheel", "BLOCKING")]
    assert panel.filter_buttons["NO_FILTER"].isChecked()
    panel.update_status(
        {
            "available_filters": [
                {"name": "NO_FILTER", "value": 4},
                {"name": "BLOCKING", "value": 5},
            ],
            "current_filter": {"name": "BLOCKING", "value": 5},
            "is_initialised": True,
            "is_alive": True,
        }
    )
    assert panel.filter_buttons["BLOCKING"].isChecked()
    assert not hasattr(panel, "filter_combo")
    assert not hasattr(panel, "set_button")


def test_filter_wheel_buttons_are_full_width_and_wavelength_coloured() -> None:
    """Filter positions use one full-width row and wavelength-matched styling."""
    _app()
    panel = FilterWheelPanel(controller=FakeController())
    names = (
        "BANDPASS_405_445_514_561_640nm",
        "FILTER_465nm",
        "FILTER_527nm",
        "FILTER_592nm",
        "NO_FILTER",
        "BLOCKING",
    )
    panel.update_status({
        "available_filters": [
            {"name": name, "value": index} for index, name in enumerate(names)
        ],
        "current_filter": {"name": names[0], "value": 0},
        "is_initialised": True,
        "is_alive": True,
    })

    assert panel.filter_buttons[names[0]].text() == "405/445/514/561/640 nm bandpass"
    assert "ZET405/445/514/561/640m" in panel.filter_buttons[names[0]].toolTip()
    for row, name in enumerate(names):
        layout_item = panel.positions_layout.itemAtPosition(row, 0)
        assert layout_item is not None
        assert layout_item.widget() is panel.filter_buttons[name]
        assert panel.filter_buttons[name].sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
        assert panel.positions_layout.itemAtPosition(row, 1) is None
    assert "qlineargradient" in panel.filter_buttons[names[0]].styleSheet()
    assert "#004cff" in panel.filter_buttons["FILTER_465nm"].styleSheet()
    assert "#00e65c" in panel.filter_buttons["FILTER_527nm"].styleSheet()
    assert "#ff9800" in panel.filter_buttons["FILTER_592nm"].styleSheet()


def test_led_panel_sends_set_request() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    panel.brightness_inputs[LEDType.LED_450_NM].setValue(12)
    panel.led_buttons[LEDType.LED_450_NM].setChecked(True)

    assert controller.calls == [("set_led", "LED_450_NM", 12.0, None)]


def test_led_panel_uses_compact_labels_for_overhead_controls() -> None:
    _app()
    panel = LedManagerPanel(controller=FakeController())

    tiger_button = panel.led_buttons[LEDType.LED_OVERHEAD_TIGER]
    kwr103_button = panel.led_buttons[LEDType.LED_OVERHEAD]
    assert tiger_button.text() == "Overhead"
    assert tiger_button.toolTip() == "Tiger overhead"
    assert kwr103_button.text() == "Overhead"
    assert kwr103_button.toolTip() == "KWR103 overhead"

    duration_field = next(
        field for field in panel._config_fields()
        if field.key == "high_brightness_duration_s"
    )
    assert duration_field.label == "Duration when above threshold (s)"
    assert duration_field.value == 3.0


def test_led_panel_sends_optional_high_brightness_duration_in_milliseconds() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    panel.high_brightness_duration_s = 4.5

    panel.brightness_inputs[LEDType.LED_450_NM].setValue(50)
    panel.led_buttons[LEDType.LED_450_NM].setChecked(True)

    assert controller.calls == [("set_led", "LED_450_NM", 50.0, 4500.0)]


def test_led_panel_updates_high_brightness_duration_from_config(monkeypatch) -> None:
    _app()
    panel = LedManagerPanel(controller=FakeController())
    panel.update_lifecycle_status({"devices_initialised": True})

    def edit_config(dialog):
        duration_widget = dialog._widgets["high_brightness_duration_s"]
        assert duration_widget.value() == 3.0
        duration_widget.setValue(4.5)
        return dialog.Accepted

    monkeypatch.setattr("evomachine.gui.panels.leds.ConfigDialog.exec_", edit_config)

    panel.configure_button.click()

    assert panel.high_brightness_duration_s == 4.5


def test_led_panel_omits_custom_duration_at_safe_continuous_brightness() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    panel.high_brightness_duration_s = 4.5

    panel.brightness_inputs[LEDType.LED_450_NM].setValue(29)
    panel.led_buttons[LEDType.LED_450_NM].setChecked(True)

    assert controller.calls == [("set_led", "LED_450_NM", 29.0, None)]


def test_led_panel_shows_timed_state_and_syncboard_wavelength_outlines() -> None:
    _app()
    panel = LedManagerPanel(controller=FakeController())

    panel.update_state({"led": "LED_450_NM", "brightness": 50, "is_on": True, "stop_time": 1003.0})

    assert "timed illumination active" in panel.state_label.text()
    expected_styles = {
        LEDType.LED_385_NM: ("#8f00ff", "385 nm wavelength"),
        LEDType.LED_450_NM: ("#004cff", "450 nm wavelength"),
        LEDType.LED_515_NM: ("#00e65c", "515 nm wavelength"),
        LEDType.LED_565_NM: ("#d6e600", "565 nm wavelength"),
        LEDType.LED_645_NM: ("#ff3030", "645 nm wavelength"),
    }
    for led_type, (colour, tooltip) in expected_styles.items():
        assert f"border: 2px solid {colour}" in panel.led_buttons[led_type].styleSheet()
        assert panel.led_buttons[led_type].toolTip() == tooltip

    assert panel.led_buttons[LEDType.LED_OVERHEAD_TIGER].styleSheet() == ""
    assert panel.led_buttons[LEDType.LED_OVERHEAD].styleSheet() == ""


def test_led_panel_allows_full_backend_brightness_range() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)

    assert panel.brightness_inputs[LEDType.LED_450_NM].maximum() == 100.0


def test_led_panel_toggles_one_led_off() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])

    panel.led_buttons[LEDType.LED_450_NM].setChecked(True)
    panel.led_buttons[LEDType.LED_450_NM].setChecked(False)

    assert controller.calls == [
        ("set_led", "LED_450_NM", 10.0, None),
        ("disable_led", "LED_450_NM"),
    ]


def test_led_panel_applies_backend_cleanup_without_sending_commands() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    controller.led_state_received.emit({"led": "LED_450_NM", "is_on": True, "brightness": 12})
    assert panel.led_buttons[LEDType.LED_450_NM].isChecked()
    panel.update_lifecycle_status({"devices_initialised": False})
    assert not panel.led_buttons[LEDType.LED_450_NM].isEnabled()
    assert panel.led_buttons[LEDType.LED_450_NM].isChecked()
    controller.led_state_received.emit({"led": "LED_450_NM", "is_on": False, "brightness": 0})
    assert not panel.led_buttons[LEDType.LED_450_NM].isChecked()
    assert not controller.calls


def test_led_panel_restores_confirmed_selection_after_failed_request() -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    button = panel.led_buttons[LEDType.LED_450_NM]
    panel.update_state({"led": "LED_450_NM", "is_on": False, "brightness": 0})
    button.click()
    controller.request_error.emit(GuiCommandType.LED_SET, "LED unavailable")
    assert not button.isChecked()
    panel.update_state({"led": "LED_450_NM", "is_on": True, "brightness": 12})
    button.click()
    controller.request_error.emit(GuiCommandType.LED_DISABLE, "LED unavailable")
    assert button.isChecked()
    assert len(controller.calls) == 2


def test_cached_autofocus_unlock_updates_controls_without_queries() -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    stage = StagePanel(controller=controller)
    controller.autofocus_status_received.emit({"cached": True, "is_locked": True})
    assert panel.autofocus_locked and stage.autofocus_locked
    controller.autofocus_status_received.emit({"cached": True, "is_locked": False})
    assert not panel.autofocus_locked and not stage.autofocus_locked
    assert panel.locked_label.text() == "locked: False"
    assert not controller.calls


def test_led_panel_refreshes_timed_state_after_stop_time(monkeypatch) -> None:
    _app()
    controller = FakeController()
    panel = LedManagerPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_leds(["LED_450_NM"])
    callbacks = []
    monkeypatch.setattr("evomachine.gui.panels.leds.time.time", lambda: 1000.0)
    monkeypatch.setattr(
        "evomachine.gui.panels.leds.QTimer.singleShot",
        lambda _delay, callback: callbacks.append(callback),
    )

    panel.update_state({"led": "LED_450_NM", "brightness": 50, "is_on": True, "stop_time": 1003.0})
    callbacks[0]()

    assert controller.calls == [("refresh_led_state", "LED_450_NM")]


def test_dmd_panel_sends_pattern_request() -> None:
    _app()
    controller = FakeController()
    panel = DmdPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    assert panel.pattern_buttons["full"].text() == "Full Camera Field"
    assert panel.pattern_buttons["full_dmd"].text() == "Full DMD"

    panel.pattern_buttons["checkerboard"].click()
    panel.pattern_buttons["full_dmd"].click()

    assert controller.calls == [
        ("display_dmd_pattern", "checkerboard", panel._shape_config_payload(), True),
        ("display_dmd_pattern", "full", None, False),
    ]


def test_dmd_pattern_configuration_uses_camera_dimensions() -> None:
    _app()
    panel = DmdPanel(controller=FakeController())

    panel.update_status(
        {
            "is_initialised": True,
            "is_alive": True,
            "camera_width_height": [100, 200],
        }
    )
    fields = {field.key: field for field in panel._shape_config_fields()}

    assert fields["rectangle_row"].maximum == 99
    assert fields["rectangle_col"].maximum == 199
    assert fields["rectangle_height"].maximum == 100
    assert fields["rectangle_width"].maximum == 200
    assert fields["circle_radius"].maximum == 200
    assert panel.config_values["rectangle_row"] + panel.config_values["rectangle_height"] <= 100
    assert panel.config_values["rectangle_col"] + panel.config_values["rectangle_width"] <= 200


def test_dmd_panel_loads_previews_and_displays_custom_pattern(monkeypatch) -> None:
    _app()
    controller = FakeController()
    panel = DmdPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: ("/tmp/custom.png", "Pattern images (*.png)"),
    )

    panel.select_custom_pattern_button.click()
    assert controller.calls == [("load_dmd_pattern", "/tmp/custom.png")]
    assert not panel.display_custom_pattern_button.isEnabled()

    panel.update_status(
        {
            "is_initialised": True,
            "is_alive": True,
            "custom_pattern": {
                "filename": "/tmp/custom.png",
                "source_shape": [100, 200],
                "coordinate_space": "camera",
            },
        }
    )
    assert panel.display_custom_pattern_button.isEnabled()
    assert "warped using loaded calibration" in panel.custom_pattern_space_label.text()

    panel.display_custom_pattern_button.click()
    assert controller.calls[-1] == ("display_loaded_dmd_pattern",)

    panel.status_label.setText("Loading custom DMD pattern invalid.png.")
    panel._request_error(GuiCommandType.DMD_LOAD_PATTERN,
                         "RuntimeError: img_to_dmd_array: no calibration data provided.")
    assert not panel.display_custom_pattern_button.isEnabled()
    assert panel.custom_pattern_space_label.text() == "coordinates: load failed"


def test_dmd_panel_sends_load_calibration_request() -> None:
    _app()
    controller = FakeController()
    panel = DmdPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_status(
        {
            "is_initialised": True,
            "is_alive": True,
            "is_calibrated": True,
            "calibration_file": "/tmp/current_calibration.pkl",
            "calibration_files": [
                {
                    "label": "current_calibration.pkl",
                    "path": "/tmp/current_calibration.pkl",
                    "is_current": True,
                }
            ],
        }
    )

    panel.load_calibration_button.click()

    assert controller.calls == [("load_dmd_calibration", "/tmp/current_calibration.pkl")]


def test_dmd_panel_sends_calibration_plot_request() -> None:
    _app()
    controller = FakeController()
    panel = DmdPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.show_calibration_plot_button.click()

    assert controller.calls == [("request_dmd_calibration_points",)]


def test_autofocus_panel_sends_lock_request() -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.lock_button.click()

    assert controller.calls == [("lock_autofocus",)]


def test_autofocus_panel_has_read_only_crisp_error_without_offset_reset_control() -> None:
    _app()
    panel = AutofocusPanel(controller=FakeController())
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.update_status({
        "is_initialised": True,
        "is_alive": True,
        "is_locked": False,
        "status": {"name": "READY", "value": "R"},
        "live_error": 42,
        "calibration_result": {"success": True},
    })
    assert not hasattr(panel, "reset_offset_button")
    assert panel.live_error_label.text() == "Current CRISP error (last refresh): 42"


def test_autofocus_panel_sends_config_request(monkeypatch) -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    def edit_config(dialog):
        na_widget = dialog._widgets["objective_na"]
        assert na_widget.isEnabled()
        assert na_widget.value() == 0.9
        na_widget.setValue(1.4)
        dialog._widgets["led_intensity"].setValue(80)
        return dialog.Accepted

    monkeypatch.setattr(
        "evomachine.gui.panels.autofocus.ConfigDialog.exec_", edit_config
    )
    panel.configure_button.click()

    assert controller.calls == [
        (
            "configure_autofocus",
            {
                "averaging": 5,
                "led_intensity": 80,
                "objective_na": 1.4,
                "lock_range": 0.1,
                "loop_gain": 10,
                "update_rate": 10,
                "min_error": 100,
                "min_snr": 2.0,
            },
        ),
    ]
def test_autofocus_panel_sends_calibration_request() -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.run_calibration_button.click()

    assert controller.calls == [
        (
            "initialise_autofocus",
            False,
            {
                "averaging": 5,
                "led_intensity": 70,
                "lock_range": 0.1,
                "loop_gain": 10,
                "update_rate": 10,
                "min_error": 100,
                "objective_na": 0.9,
                "min_snr": 2.0,
            },
        ),
    ]
    assert panel.state_label.text() == "status: Calibrating"
    assert panel.diagnostics_label.text() == "calibration: in progress"
    assert panel.calibration_stage_labels[0].text() == "● Apply configuration"

    panel.cancel_calibration_button.click()
    assert controller.calls[-1] == ("cancel_autofocus_calibration",)
    assert panel.state_label.text() == "status: Cancelling calibration"

    panel.update_operation_status({
        "kind": "autofocus_calibration",
        "state": "cancelled",
        "message": "Cancelled.",
    })
    assert panel.state_label.text() == "status: Calibration cancelled"
    assert panel.diagnostics_label.text() == "calibration: cancelled"
    assert panel.calibration_stage_labels[0].text() == "— Apply configuration"
    assert controller.calls[-1] == ("refresh_autofocus",)

    panel.update_status({
        "is_initialised": True,
        "is_alive": True,
        "is_locked": False,
        "status": {"name": "READY", "value": "R"},
        "calibration_result": {"success": True, "cancelled": False},
    })
    assert panel.state_label.text() == "status: Calibration cancelled"
    assert panel.diagnostics_label.text() == "calibration: cancelled"


def test_autofocus_panel_retries_status_timeout_without_marking_calibration_complete() -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.run_calibration_button.click()

    controller.request_error.emit(
        GuiCommandType.AUTOFOCUS_CALIBRATION_STATUS,
        "TimeoutError: timed out",
    )

    assert panel.calibration_running
    assert panel.calibration_poll_timer.isActive()
    assert "retrying" in panel.status_label.text()
    assert panel.calibration_stage_labels[0].text() != "✓ Apply configuration"


def test_autofocus_panel_keeps_tracking_after_start_response_timeout() -> None:
    _app()
    controller = FakeController()
    panel = AutofocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.run_calibration_button.click()

    controller.request_error.emit(
        GuiCommandType.AUTOFOCUS_INITIALISE,
        "TimeoutError: timed out",
    )

    assert panel.calibration_running
    assert panel.calibration_terminal_state is None
    assert panel.calibration_poll_timer.isActive()
    assert "checking backend state" in panel.status_label.text()
    assert not any(label.text().startswith("✓ ") for label in panel.calibration_stage_labels)


def test_autofocus_panel_does_not_turn_green_after_calibration_failure() -> None:
    _app()
    panel = AutofocusPanel(controller=FakeController())
    panel.update_operation_status({
        "kind": "autofocus_calibration",
        "state": "failed",
        "progress": 0.7,
        "message": "Failed.",
        "error": "TimeoutError: Tiger did not respond",
    })

    panel.update_status({
        "is_initialised": True,
        "is_alive": True,
        "is_locked": False,
        "status": {"name": "READY", "value": "R"},
        "calibration_result": {"success": True, "cancelled": False},
    })

    assert panel.state_label.text() == "status: Calibration failed"
    assert panel.diagnostics_label.text() == "calibration: failed"
    assert any(label.text().startswith("✕ ") for label in panel.calibration_stage_labels)
    assert not all(label.text().startswith("✓ ") for label in panel.calibration_stage_labels)


def test_autofocus_panel_maps_crisp_status_and_displays_calibration_diagnostics() -> None:
    _app()
    panel = AutofocusPanel(controller=FakeController())
    payload = {
        "is_initialised": True,
        "is_alive": True,
        "is_locked": False,
        "status": {"name": "READY", "value": "R"},
        "config": {"min_snr": 2.0, "min_error": 100},
        "calibration_result": {
            "success": True,
            "measurements": {"snr": 10.0, "error": 200.0},
            "failure_reason": None,
            "cancelled": False,
        },
    }

    panel.update_status(payload)
    assert panel.state_label.text() == "status: Calibrated"
    assert "SNR 10" in panel.diagnostics_label.text()
    assert "calibration measurement 200" in panel.diagnostics_label.text()

    payload["status"] = {"name": "ERROR", "value": "E"}
    panel.update_status(payload)
    assert panel.state_label.text() == "status: Out of range"

    payload["status"] = {"name": "OUT_OF_FOCUS", "value": "K"}
    panel.update_status(payload)
    assert panel.state_label.text() == "status: Out of focus"

    payload["status"] = {"name": "IN_FOCUS", "value": "F"}
    panel.update_status(payload)
    assert panel.state_label.text() == "status: Locked"

    payload["status"] = {"name": "READY", "value": "R"}
    payload["calibration_result"] = {
        "success": False,
        "measurements": {"snr": 1.0, "error": 200.0},
        "failure_reason": "SNR below minimum.",
        "cancelled": False,
    }
    panel.update_status(payload)
    assert panel.state_label.text() == "status: Calibration failed"
    assert "SNR below minimum" in panel.diagnostics_label.text()

    payload["status"] = {"name": "IN_FOCUS", "value": "F"}
    payload["calibration_result"] = {
        "success": False,
        "measurements": {},
        "failure_reason": "Calibration cancelled.",
        "cancelled": True,
    }
    panel.update_status(payload)
    assert panel.state_label.text() == "status: Calibration cancelled"
    assert panel.diagnostics_label.text().startswith("calibration: cancelled")


def test_software_focus_panel_sends_run_request() -> None:
    _app()
    controller = FakeController()
    panel = SoftwareFocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})

    panel.run_button.click()

    assert controller.calls == [("run_software_focus", "run")]


def test_software_focus_panel_updates_shared_defaults(monkeypatch) -> None:
    _app()
    controller = FakeController()
    panel = SoftwareFocusPanel(controller=controller)
    panel.update_lifecycle_status({"devices_initialised": True})
    panel.update_status({
        "available": True,
        "config": {
            "selection_type": "MAXIMUM",
            "selection_config": {"rel_range": 50, "step_size": 5},
            "scoring_type": "STEEL",
            "scoring_config": {"rowshift": 25, "colshift": 50, "normalise": False},
            "focus_frames": [],
            "acquisition_settings": {},
            "cropping_boxes": [],
        },
    })

    def edit_config(dialog):
        """Set revised maximum-selection values in the method dialog."""
        dialog._widgets["rel_range"].setValue(60)
        dialog._widgets["step_size"].setValue(6)
        return dialog.Accepted

    monkeypatch.setattr(
        "evomachine.gui.panels.software_focus.ConfigDialog.exec_", edit_config
    )
    panel.configure_selection_button.click()

    assert controller.calls == [(
        "configure_software_focus",
        {"selection_config": {"rel_range": 60.0, "step_size": 6.0}},
    )]


def test_focus_crop_dialog_applies_clears_and_preserves_cancelled_values() -> None:
    """The crop editor validates one rectangle and supports whole-image clearing."""
    _app()
    original = {"x_left": 1, "y_top": 2, "x_right": 30, "y_bottom": 40}
    dialog = FocusCropDialog(original, (48, 64))
    assert dialog.values() == original

    dialog.inputs["x_right"].setValue(1)
    dialog._validate_and_accept()
    assert dialog.result() == dialog.Rejected
    assert "must exceed" in dialog.message.text()

    cleared = FocusCropDialog(original, (48, 64))
    cleared._clear()
    assert cleared.values() is None
    assert cleared.result() == cleared.Accepted

    cancelled = FocusCropDialog(original, (48, 64))
    cancelled.reject()
    assert cancelled.values() == original


def test_application_log_panel_is_incremental_and_bounded() -> None:
    _app()
    controller = FakeController()
    panel = ApplicationLogPanel(controller=controller, history_limit=2)
    assert controller.calls[-1] == ("refresh_logs", 0)

    controller.logs_received.emit(
        {
            "records": [
                {
                    "sequence": 1,
                    "timestamp": "10:00:00",
                    "level": "INFO",
                    "logger": "a",
                    "message": "first",
                },
                {
                    "sequence": 2,
                    "timestamp": "10:00:01",
                    "level": "WARNING",
                    "logger": "b",
                    "message": "second",
                    "formatted": "10:00:01 - WARNING - b - second",
                },
                {
                    "sequence": 3,
                    "timestamp": "10:00:02",
                    "level": "ERROR",
                    "logger": "c",
                    "message": "third",
                },
            ],
            "latest_sequence": 3,
        }
    )
    controller.logs_received.emit(
        {
            "records": [
                {
                    "sequence": 3,
                    "timestamp": "10:00:02",
                    "level": "ERROR",
                    "logger": "c",
                    "message": "third",
                },
            ],
            "latest_sequence": 3,
        }
    )

    rendered = panel.log_view.toPlainText()
    assert "first" not in rendered
    assert rendered.count("second") == 1
    assert rendered.count("third") == 1
    assert "10:00:01 - WARNING - b - second" in rendered
    panel.refresh()
    assert controller.calls[-1] == ("refresh_logs", 3)


def test_long_operation_status_updates_controls_and_cancellation() -> None:
    _app()
    controller = FakeController()
    dmd = DmdPanel(controller=controller)
    autofocus = AutofocusPanel(controller=controller)
    for panel in (dmd, autofocus):
        panel.update_lifecycle_status({"devices_initialised": True})

    controller.operation_status_received.emit(
        {
            "kind": "dmd_calibration",
            "state": "running",
            "progress": 0.4,
            "message": "Scanning.",
        }
    )
    assert dmd.calibration_operation_label.text() == (
        "calibration status: running — Scanning."
    )
    assert dmd.cancel_calibration_button.isEnabled()
    assert not dmd.pattern_buttons["full"].isEnabled()
    dmd.cancel_calibration_button.click()
    assert controller.calls[-1] == ("cancel_dmd_calibration",)

    controller.operation_status_received.emit(
        {
            "kind": "autofocus_calibration",
            "state": "failed",
            "progress": 0.5,
            "message": "Failed.",
            "error": "RuntimeError: CRISP failed",
        }
    )
    assert autofocus.calibration_operation_label.text() == "operation: failed — Failed."
    assert "CRISP failed" in autofocus.status_label.text()


def test_peripheral_panels_lock_unsafe_controls_while_strategy_runs() -> None:
    _app()
    controller = FakeController()
    stage = StagePanel(controller=controller)
    camera = CameraPanel(controller=controller)
    filter_wheel = FilterWheelPanel(controller=controller)
    leds = LedManagerPanel(controller=controller)
    dmd = DmdPanel(controller=controller)
    autofocus = AutofocusPanel(controller=controller)
    software_focus = SoftwareFocusPanel(controller=controller)
    panels = (stage, camera, filter_wheel, leds, dmd, autofocus, software_focus)

    for panel in panels:
        panel.update_lifecycle_status({"devices_initialised": True})
    filter_wheel.update_status(
        {
            "available_filters": [{"name": "FILTER_465nm"}],
            "current_filter": {"name": "FILTER_465nm"},
        }
    )
    leds.update_leds(["LED_450_NM"])
    dmd.update_status(
        {
            "is_initialised": True,
            "is_alive": True,
            "custom_pattern": {
                "filename": "/tmp/custom.png",
                "source_shape": [10, 20],
                "coordinate_space": "dmd",
            },
        }
    )

    unsafe_controls = (
        stage.configure_button,
        stage.move_button,
        stage.stop_button,
        camera.configure_button,
        camera.acquire_frame_button,
        filter_wheel.configure_button,
        filter_wheel.filter_buttons["FILTER_465nm"],
        leds.configure_button,
        leds.led_buttons[LEDType.LED_450_NM],
        dmd.configure_pattern_button,
        dmd.pattern_buttons["full"],
        dmd.select_custom_pattern_button,
        dmd.display_custom_pattern_button,
        autofocus.configure_button,
        autofocus.lock_button,
        software_focus.configure_selection_button,
        software_focus.configure_scoring_button,
        software_focus.configure_imaging_button,
        software_focus.configure_crop_button,
        software_focus.run_button,
    )
    safe_controls = (
        stage.refresh_button,
        camera.refresh_button,
        filter_wheel.refresh_button,
        leds.refresh_button,
        dmd.utility_buttons["refresh"],
        autofocus.refresh_button,
        software_focus.refresh_button,
    )

    assert all(control.isEnabled() for control in (*unsafe_controls, *safe_controls))

    controller.strategy_status_received.emit({"running": True})

    assert not any(control.isEnabled() for control in unsafe_controls)
    assert all(control.isEnabled() for control in safe_controls)

    controller.strategy_status_received.emit({"running": False})

    assert all(control.isEnabled() for control in (*unsafe_controls, *safe_controls))


def test_strategy_panel_sends_lifecycle_requests() -> None:
    _app()
    controller = FakeController()
    panel = StrategySetupPanel(controller=controller)
    controller.calls.clear()
    panel.update_strategies(
        [
            {
                "name": "NoStrategy",
                "file_path": None,
                "commands": [],
                "built_in": True,
            },
            {
                "name": "SimpleImagingStrategy",
                "file_path": "/tmp/strategy_simple_imaging.py",
                "commands": ["IMAGE", "MOVE", "WAIT"],
                "built_in": False,
            },
        ]
    )
    panel.strategy_combo.setCurrentIndex(1)

    panel.set_button.click()
    panel.update_status(
        {
            "name": "SimpleImagingStrategy",
            "is_initialised": True,
            "running": False,
            "fovs_initialised": True,
        }
    )
    panel.start_button.click()
    panel.strategy_combo.setCurrentIndex(0)
    assert not panel.start_button.isEnabled()
    assert "Set Strategy to load NoStrategy" in panel.status_label.text()
    panel.strategy_combo.setCurrentIndex(1)
    panel.update_status(
        {
            "name": "SimpleImagingStrategy",
            "is_initialised": True,
            "running": True,
            "fovs_initialised": True,
        }
    )
    panel.stop_button.click()
    assert not hasattr(panel, "refresh_button")
    assert panel.status_timer.isActive()
    panel.update_status({"name": "SimpleImagingStrategy", "started": True, "running": False, "stopped": True})
    assert not panel.status_timer.isActive()
    assert panel.set_button.isEnabled()
    assert panel.strategy_combo.isEnabled()
    assert not panel.start_button.isEnabled()
    assert "fresh run" in panel.status_label.text()

    assert controller.calls == [
        ("set_strategy", "SimpleImagingStrategy", "/tmp/strategy_simple_imaging.py"),
        ("start_strategy",),
        ("stop_strategy",),
    ]


def test_fov_setup_panel_sends_initialise_request() -> None:
    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller=controller)
    panel.add_button.click()
    assert panel.table.rowCount() == 0
    controller.stage_coordinates_received.emit({"coordinate": {"x": 10, "y": 20, "z": 30}})
    panel.initialise_button.click()

    assert controller.calls == [
        ("refresh_stage",),
        (
            "initialise_fovs",
            [{"fov_id": 0, "x": 10.0, "y": 20.0, "z": 30.0, "channel_id": 0}],
            True,
            panel.global_focus_config,
        )
    ]


def test_fov_setup_only_moves_on_explicit_focus_preflight() -> None:
    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller=controller)
    panel.add_button.click()
    controller.stage_coordinates_received.emit({"coordinate": {"x": 10, "y": 20, "z": 30}})
    panel.table.selectRow(0)

    assert ("move_to_fov", 0) not in controller.calls
    assert panel.move_test_button.isEnabled()
    panel.move_test_button.click()
    assert ("move_to_fov", 0) not in controller.calls
    assert "Initialise" in panel.status_label.text()

    controller.fovs_received.emit(panel._fov_payload())
    assert panel.move_test_button.isEnabled()
    panel.move_test_button.click()

    assert controller.calls[-1] == ("move_to_fov", 0)
    assert not panel.move_test_button.isEnabled()
    controller.operation_status_received.emit({
        "kind": "focus_navigation",
        "state": "completed",
        "result": {
            "focus_navigation": {
                "fov_id": 0,
                "is_locked": True,
                "software_focus_status": "IN_FOCUS",
                "skipped": False,
            }
        },
    })
    assert "CRISP locked" in panel.status_label.text()
    assert controller.calls[-1] == ("acquire_frame", {"use_current_main_controls": True})
    assert panel.move_test_button.isEnabled()


def test_fov_setup_panel_generates_linear_fovs_from_stage_endpoints() -> None:
    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller=controller)

    panel.mode_combo.setCurrentText("Linear")
    assert panel.set_linear_start_button.text() == "Start"
    assert panel.set_linear_end_button.text() == "End"

    panel.set_linear_start_button.click()
    panel.update_current_coordinate(
        {
            "coordinate": {"x": 0, "y": 0, "z": 0},
            "stage": {"camera_fov_step_size": 10},
        }
    )
    panel.set_linear_end_button.click()
    panel.update_current_coordinate(
        {
            "coordinate": {"x": 15, "y": 7.5, "z": 3},
            "stage": {"camera_fov_step_size": 10},
        }
    )
    panel.generate_line_button.click()

    assert panel._fov_payload() == [
        {"fov_id": 0, "x": 0.0, "y": 0.0, "z": 0.0, "channel_id": 0},
        {"fov_id": 1, "x": 10.0, "y": 5.0, "z": 2.0, "channel_id": 0},
        {"fov_id": 2, "x": 20.0, "y": 10.0, "z": 4.0, "channel_id": 0},
    ]
    assert "Generated 3 linear FoV(s)" in panel.status_label.text()


def test_fov_setup_panel_requires_endpoints_and_camera_spacing() -> None:
    _app()
    panel = FovSetupPanel(controller=FakeController())

    assert panel.set_linear_start_button.isEnabled()
    assert not panel.generate_line_button.isEnabled()

    panel.set_linear_start_button.click()
    panel.update_current_coordinate({"coordinate": {"x": 1, "y": 2, "z": 3}})
    panel.set_linear_end_button.click()
    panel.update_current_coordinate({"coordinate": {"x": 1, "y": 2, "z": 3}})

    assert panel.linear_spacing_label.text() == "spacing: unavailable"
    assert not panel.generate_line_button.isEnabled()

    panel.add_button.click()
    panel.update_current_coordinate(
        {
            "coordinate": {"x": 1, "y": None, "z": 3},
            "stage": {"camera_fov_step_size": 10},
        }
    )

    assert panel.current_coordinate is None
    assert panel.table.rowCount() == 0
    assert panel.set_linear_start_button.isEnabled()


def test_fov_setup_explains_selected_and_physical_fov_identity() -> None:
    _app()
    panel = FovSetupPanel(controller=FakeController())

    assert "Selected FoV" in panel.fov_identity_hint.text()
    assert "does not move" in panel.fov_identity_hint.text()
    assert "physical position" in panel.fov_identity_hint.text()


def test_fov_setup_uses_append_remove_selected_and_read_only_rows() -> None:
    """Removing a selected FoV preserves order and renumbers focus overrides."""
    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller=controller)
    for x in (10, 20, 30):
        panel.add_button.click()
        controller.stage_coordinates_received.emit({"coordinate": {"x": x, "y": 0, "z": 0}})
    panel.fov_focus_configs = {0: {"mode": "first"}, 1: {"mode": "second"}, 2: {"mode": "third"}}
    panel.table.selectRow(1)
    panel.remove_button.click()
    assert [row["x"] for row in panel._fov_payload()] == [10, 30]
    assert [panel.table.item(row, 0).text() for row in range(2)] == ["0", "1"]
    assert panel.fov_focus_configs == {0: {"mode": "first"}, 1: {"mode": "third"}}
    assert panel.table.editTriggers() == panel.table.NoEditTriggers
    assert panel.layout().indexOf(panel.initialise_button) > panel.layout().indexOf(panel.table)
    controller.operation_status_received.emit({"kind": "stage_movement", "state": "running"})
    assert not panel.add_button.isEnabled()
    controller.operation_status_received.emit({"kind": "stage_movement", "state": "completed"})
    assert panel.add_button.isEnabled()
    controller.strategy_status_received.emit({"running": True})
    assert not panel.initialise_button.isEnabled()
    assert not panel.remove_button.isEnabled()


def test_linear_endpoint_rows_keep_their_height_after_capture() -> None:
    app = _app()
    controller = FakeController()
    panel = FovSetupPanel(controller=controller)
    panel.mode_combo.setCurrentText("Linear")
    EvoMachineControlsDock._make_panel_contents_responsive(panel)
    panel.resize(280, 650)
    panel.show()
    app.processEvents()
    widgets = (panel.linear_start_label, panel.linear_end_label,
               panel.set_linear_start_button, panel.set_linear_end_button)
    heights = [widget.height() for widget in widgets]
    assert panel.set_linear_start_button.height() == panel.generate_line_button.height()
    assert panel.set_linear_end_button.height() == panel.generate_line_button.height()
    for button in (panel.set_linear_start_button, panel.set_linear_end_button):
        button.click()
        controller.stage_coordinates_received.emit({
            "coordinate": {"x": -12345.678, "y": 98765.432, "z": 1000.123},
            "stage": {"camera_fov_step_size": 10},
        })
        app.processEvents()
        assert [widget.height() for widget in widgets] == heights
    assert panel.table.height() == 140
    panel.close()


def test_autostrat_panel_reviews_then_uses_shared_lifecycle_buttons() -> None:
    _app()
    controller = FakeController()
    panel = StrategySetupPanel(controller)
    panel.source_combo.setCurrentText("AutoStrat")
    assert panel.auto_group.isEnabled()
    assert not panel.generate_button.isEnabled()
    assert "AI generation is disabled" in panel.auth_label.text()
    controller.autostrat_configuration_received.emit({"enabled": True})
    panel.prompt_input.setPlainText("Image twice then terminate.")
    panel.generate_button.click()
    assert controller.calls[-1] == ("generate_strategy", "Image twice then terminate.")
    assert not panel.set_button.isEnabled()
    assert not panel.generate_button.isEnabled()
    controller.strategy_generation_received.emit({"state": "running", "operation_id": "a"})
    panel.cancel_generation_button.click()
    assert controller.calls[-1] == ("cancel_strategy_generation",)
    controller.response_error.emit("An unrelated stage request failed")
    assert panel.generation_timer.isActive()
    assert "unrelated stage" not in panel.status_label.text()
    controller.strategy_generation_received.emit({
        "state": "completed", "operation_id": "a", "accepted": True,
        "dsl": "initialise\nstep\n    terminate\nfinalise\n",
        "diagnostics": "Semantic candidates: 1\nSemantic revisions: 0",
    })
    assert not panel.generation_timer.isActive()
    assert not panel.dsl_output.isReadOnly()
    assert "terminate" in panel.dsl_output.toPlainText()
    assert "Semantic candidates: 1" in panel.diagnostics_output.toPlainText()
    assert panel.set_button.isEnabled() and not panel.start_button.isEnabled()
    panel.set_button.click()
    assert controller.calls[-1] == ("set_generated_strategy", "a")
    controller.strategy_status_received.emit({
        "name": "AutoStratStrategy", "generation_id": "a", "is_initialised": False,
    })
    assert not panel.start_button.isEnabled()
    controller.strategy_status_received.emit({
        "name": "AutoStratStrategy", "generation_id": "a", "is_initialised": True,
    })
    panel.start_button.click()
    assert controller.calls[-1] == ("start_strategy",)
    panel.prompt_input.setPlainText("A different request")
    assert not panel.set_button.isEnabled() and not panel.start_button.isEnabled()
    panel.generate_button.click()
    controller.strategy_generation_received.emit({
        "state": "failed", "error": "endpoint unavailable",
    })
    assert panel.dsl_output.toPlainText() == ""
    assert not panel.set_button.isEnabled()
    assert panel.generate_button.isEnabled()
    assert "endpoint unavailable" in panel.diagnostics_output.toPlainText()
    panel.close()


def test_autostrat_editor_is_clearly_present_when_empty() -> None:
    _app()
    panel = StrategySetupPanel(FakeController())
    panel.source_combo.setCurrentText("AutoStrat")
    panel.dsl_output.clear()

    assert panel.dsl_editor_label.text() == "Editable .strat strategy code"
    assert panel.dsl_editor_label.font().bold()
    assert "Type or paste" in panel.dsl_editor_hint.text()
    assert "Type or paste your .strat strategy code" in panel.dsl_output.placeholderText()
    assert not panel.dsl_output.isReadOnly()
    panel.close()


def test_autostrat_panel_loads_edits_validates_and_sets_saved_strategy() -> None:
    _app()
    controller = FakeController()
    panel = StrategySetupPanel(controller)
    panel.source_combo.setCurrentText("AutoStrat")
    controller.calls.clear()
    controller.autostrat_strategies_received.emit([{"name": "timelapse"}])
    panel.load_strategy_button.click()
    assert controller.calls[-1] == ("load_autostrat_strategy", "timelapse")

    source = "initialise\nstep\n    terminate\nfinalise\n"
    controller.autostrat_strategy_received.emit({"name": "timelapse", "source": source})
    assert panel.dsl_output.toPlainText() == source
    assert controller.calls[-1] == ("validate_autostrat_strategy", source)
    controller.autostrat_validation_received.emit({
        "valid": True,
        "source": source,
        "commands": ["TERMINATE_STRATEGY"],
        "message": "Strategy syntax and domain validation passed.",
    })
    assert panel.set_button.isEnabled()
    panel.set_button.click()
    assert controller.calls[-1] == ("set_autostrat_strategy", "timelapse", source)

    controller.strategy_status_received.emit({
        "name": "AutoStratStrategy",
        "autostrat_name": "timelapse",
        "is_initialised": True,
    })
    assert panel.start_button.isEnabled()
    panel.dsl_output.appendPlainText("# edited")
    assert not panel.set_button.isEnabled()
    assert not panel.start_button.isEnabled()
    panel.close()


def test_fov_capture_ignores_unrelated_request_errors() -> None:
    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller)
    panel.add_button.click()
    assert panel._pending_capture == "add"

    controller.request_error.emit(GuiCommandType.CAMERA_STATUS, "camera unavailable")
    assert panel._pending_capture == "add"
    assert "camera unavailable" not in panel.status_label.text()

    controller.request_error.emit(GuiCommandType.STAGE_GET_COORDINATES, "stage unavailable")
    assert panel._pending_capture is None
    assert panel.status_label.text() == "stage unavailable"
    panel.close()


def test_startup_autostrat_dialog_prefills_robin_and_masks_key() -> None:
    from PyQt5.QtWidgets import QLineEdit
    from evomachine.gui.autostrat_dialog import AutoStratConfigurationDialog

    _app()
    dialog = AutoStratConfigurationDialog()

    assert dialog.preset_combo.currentData() == "robin-office-2"
    assert dialog.provider_combo.currentData() == "openai-compatible"
    assert dialog.model_input.text() == "qwen3.6"
    assert dialog.base_url_input.text() == "https://robin-office-2.tail32bb7.ts.net/v1"
    assert dialog.api_key_input.echoMode() == QLineEdit.Password


def test_startup_autostrat_dialog_clears_robin_values_for_anthropic() -> None:
    from evomachine.gui.autostrat_dialog import AutoStratConfigurationDialog

    _app()
    dialog = AutoStratConfigurationDialog()

    dialog.provider_combo.setCurrentIndex(
        dialog.provider_combo.findData("anthropic")
    )

    assert dialog.preset_combo.currentData() == "custom"
    assert dialog.model_input.text() == ""
    assert dialog.base_url_input.text() == ""
    assert "Anthropic" in dialog.base_url_input.placeholderText()


@pytest.mark.parametrize("accepted,expected_key", [(True, "test-key"), (False, "")])
def test_startup_autostrat_dialog_sends_session_configuration(
        monkeypatch, accepted, expected_key
) -> None:
    from evomachine.gui.autostrat_dialog import (
        AutoStratConfigurationDialog,
        prompt_autostrat_configuration,
    )

    _app()
    controller = FakeController()

    def execute(dialog):
        dialog.api_key_input.setText(" test-key ")
        return dialog.Accepted if accepted else dialog.Rejected

    monkeypatch.setattr(AutoStratConfigurationDialog, "exec_", execute)
    prompt_autostrat_configuration(controller)

    assert controller.calls == [(
        "configure_autostrat",
        expected_key,
        "openai-compatible",
        "qwen3.6",
        "https://robin-office-2.tail32bb7.ts.net/v1",
        "robin-office-2",
    )]


def test_partial_readiness_enables_independent_controls():
    _app()
    controller = FakeController()
    camera = CameraPanel(controller=controller)
    stage = StagePanel(controller=controller)
    payload = {"devices_initialised": False,
               "operation_availability": {"camera": False, "stage": True, "acquisition": False}}
    camera.update_lifecycle_status(payload)
    stage.update_lifecycle_status(payload)
    assert not camera.configure_button.isEnabled()
    assert stage.move_button.isEnabled()
    payload["initialisation"] = {"state": "running"}
    stage.update_lifecycle_status(payload)
    assert not stage.move_button.isEnabled()


def test_controller_names_are_compact_and_retry_label_is_permanent():
    _app()
    dock = PeripheralControllerStatusDock(controller=FakeController())
    panel = dock.controller_status_panel
    assert panel.initialise_button.text() == "(Re)initialise"
    panel.update_status({"controllers": [{"name": "Micro-Manager Peripheral Controller",
                         "connected": False, "error": "Bridge closed"}]})
    labels = [label.text() for label in panel.rows_layout.itemAt(0).widget().findChildren(QLabel)]
    assert "Micro-Manager Controller" in labels
    assert any("Bridge closed" in text for text in labels)
    panel.update_lifecycle_status({"initialisation": {"state": "running", "message": "Connecting"}})
    assert not panel.initialise_button.isEnabled()
    panel.update_lifecycle_status({"devices_initialised": False, "initialisation": {"state": "completed"},
        "initialisation_results": [{"name": "Micro-Manager Peripheral Controller", "state": "failed", "error": "Bridge closed"}]})
    assert panel.initialise_button.isEnabled()
    assert panel.initialise_button.text() == "(Re)initialise"
    assert "Initialization incomplete" in panel.status_label.text()
    assert "Bridge closed" in panel.status_label.text()
    panel.refresh_timer.stop()
