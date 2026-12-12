from __future__ import annotations

from evomachine.gui.panels.common import hardware_available

from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from evomachine.gui.panels.config_dialog import ConfigDialog, ConfigFieldSpec
from evomachine.gui.panels.common import NoWheelDoubleSpinBox


class CameraPanel(QWidget):
    """Low-level camera controls."""

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self.acquisition_ready = False
        self.devices_initialised = False
        self.strategy_running = False
        self._latest_status: dict = {}
        self._exposure_dirty = False
        self.status_label = QLabel("Run Initialise Devices before using camera controls.")
        self.exposure_label = QLabel("exposure: -")
        self.image_label = QLabel("image: -")
        self.readout_label = QLabel("readout: -")
        self.exposure_input = self._exposure_input()

        self.refresh_button = QPushButton("Refresh")
        self.configure_button = QPushButton("Configure")
        self.set_exposure_button = QPushButton("Set")
        self.acquire_frame_button = QPushButton("Acquire Frame")

        buttons = QGridLayout()
        buttons.addWidget(self.refresh_button, 0, 0)
        buttons.addWidget(self.configure_button, 0, 1)
        buttons.addWidget(self.acquire_frame_button, 1, 0, 1, 2)

        exposure_row = QHBoxLayout()
        exposure_row.addWidget(QLabel("Exposure (ms)"))
        exposure_row.addWidget(self.exposure_input, stretch=1)
        exposure_row.addWidget(self.set_exposure_button)

        layout = QVBoxLayout()
        layout.addWidget(self.status_label)
        layout.addLayout(exposure_row)
        layout.addWidget(self.exposure_label)
        layout.addWidget(self.image_label)
        layout.addWidget(self.readout_label)
        layout.addLayout(buttons)
        layout.addStretch(1)
        self.setLayout(layout)

        self.refresh_button.clicked.connect(self.controller.refresh_camera)
        self.configure_button.clicked.connect(self._open_config_dialog)
        self.set_exposure_button.clicked.connect(self._set_exposure)
        self.exposure_input.valueChanged.connect(self._mark_exposure_edited)
        self.acquire_frame_button.clicked.connect(self._acquire_frame)
        self.controller.camera_status_received.connect(self.update_status)
        self.controller.frame_received.connect(self.update_frame_status)
        self.controller.lifecycle_status_received.connect(self.update_lifecycle_status)
        self.controller.strategy_status_received.connect(self.update_strategy_status)
        self.controller.request_error.connect(self._request_error)
        self._sync_controls_enabled()

    @staticmethod
    def _exposure_input() -> NoWheelDoubleSpinBox:
        box = NoWheelDoubleSpinBox()
        box.setRange(0.1, 600000.0)
        box.setDecimals(1)
        box.setSingleStep(10.0)
        box.setValue(200.0)
        return box

    def _set_exposure(self) -> None:
        if not self.devices_initialised:
            self.status_label.setText("Run Initialise Devices before using camera controls.")
            return
        self.controller.set_camera_exposure(exposure=self.exposure_input.value())

    def _mark_exposure_edited(self) -> None:
        """Keep an unsent exposure edit when cached status arrives."""
        self._exposure_dirty = True

    def _open_config_dialog(self) -> None:
        if not self.devices_initialised:
            self.status_label.setText("Run Initialise Devices before using camera controls.")
            return
        dialog = ConfigDialog(
            title="Camera Configuration",
            fields=self._config_fields(),
            parent=self,
        )
        dialog.exec_()

    def _acquire_frame(self) -> None:
        if not self.devices_initialised:
            self.status_label.setText("Run Initialise Devices before using camera controls.")
            return
        self.status_label.setText("Acquiring frame.")
        self.controller.acquire_frame()

    def update_status(self, payload: dict) -> None:
        self._latest_status.update(payload)
        status = self._latest_status
        self.status_label.setText(
            f"initialised: {status.get('is_initialised')}, alive: {status.get('is_alive')}"
        )
        exposure = status.get("exposure")
        default_exposure = status.get("default_exposure")
        self.exposure_label.setText(f"exposure: {exposure} ms, default: {default_exposure} ms")
        image_shape = status.get("image_shape")
        self.image_label.setText(f"image: {image_shape}, dtype: {status.get('dtype')}")
        self.readout_label.setText(f"readout: {status.get('readout_mode') or '-'}")
        if isinstance(exposure, int | float):
            if exposure == self.exposure_input.value():
                self._exposure_dirty = False
            if not self._exposure_dirty:
                self._set_exposure_value(float(exposure))

    def update_frame_status(self, payload: dict) -> None:
        self.status_label.setText("Frame acquired.")
        self.image_label.setText(
            f"image: {payload.get('image_shape')}, dtype: {payload.get('dtype')}"
        )

    def update_lifecycle_status(self, payload: dict) -> None:
        self.acquisition_ready = hardware_available(payload, "acquisition")
        self.devices_initialised = hardware_available(payload, "camera")
        if payload.get("shutdown"):
            self.devices_initialised = False
        self._sync_controls_enabled()
        if not self.devices_initialised:
            self.status_label.setText("Run Initialise Devices before using camera controls.")
        elif self.status_label.text().startswith("Run Initialise Devices"):
            self.status_label.setText("Refresh camera to read status.")

    def update_strategy_status(self, payload: dict) -> None:
        self.strategy_running = bool(payload.get("running"))
        self._sync_controls_enabled()

    def _sync_controls_enabled(self) -> None:
        manual_controls_enabled = self.devices_initialised and not self.strategy_running
        for widget in (
            self.exposure_input,
            self.configure_button,
            self.set_exposure_button,
            self.acquire_frame_button,
        ):
            widget.setEnabled(manual_controls_enabled)
        self.acquire_frame_button.setEnabled(self.acquisition_ready and not self.strategy_running)
        self.refresh_button.setEnabled(self.devices_initialised)

    def _set_exposure_value(self, exposure: float) -> None:
        was_blocked = self.exposure_input.blockSignals(True)
        self.exposure_input.setValue(exposure)
        self.exposure_input.blockSignals(was_blocked)

    def _request_error(self, command, error: str) -> None:
        if not (getattr(command, "value", str(command)).startswith("camera.")
                or getattr(command, "value", command) == "acquisition.take_frame"):
            return
        if self.status_label.text().startswith("Acquiring frame"):
            self.status_label.setText(error)

    def _config_fields(self) -> list[ConfigFieldSpec]:
        return [
            ConfigFieldSpec(
                "Default exposure ms",
                "default_exposure",
                self._latest_status.get("default_exposure"),
                editable=False,
            ),
            ConfigFieldSpec(
                "Image shape", "image_shape", self._latest_status.get("image_shape"), editable=False
            ),
            ConfigFieldSpec("Dtype", "dtype", self._latest_status.get("dtype"), editable=False),
            ConfigFieldSpec(
                "Readout mode",
                "readout_mode",
                self._latest_status.get("readout_mode"),
                editable=False,
            ),
            ConfigFieldSpec(
                "Sensor pixel um",
                "sensor_pixel_size_um",
                self._latest_status.get("sensor_pixel_size_um"),
                editable=False,
            ),
            ConfigFieldSpec(
                "Objective",
                "objective",
                self._format_objective(self._latest_status.get("objective")),
                editable=False,
            ),
        ]

    @staticmethod
    def _format_objective(objective: object) -> str:
        if not isinstance(objective, dict):
            return "-"
        descriptor = objective.get("descr") or "objective"
        mag = objective.get("mag")
        na = objective.get("na")
        return f"{descriptor}, {mag}x NA {na}"
