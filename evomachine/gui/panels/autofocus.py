from __future__ import annotations

from evomachine.gui.panels.common import hardware_available

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from evomachine.gui.panels.common import muted_label
from evomachine.gui.panels.config_dialog import ConfigDialog, ConfigFieldSpec


class AutofocusPanel(QGroupBox):
    """Hardware autofocus controls."""

    CALIBRATION_STAGES = (
        ("Apply configuration", 0.0),
        ("Set offset", 0.25),
        ("Log calibration", 0.45),
        ("Dither calibration", 0.70),
        ("Set gain", 0.90),
        ("Return to Ready", 0.99),
    )

    CONFIG_FIELDS = (
        ConfigFieldSpec("Averaging", "averaging", 5, kind="int", minimum=0, maximum=99),
        ConfigFieldSpec("LED intensity", "led_intensity", 70, kind="int", minimum=2, maximum=100),
        ConfigFieldSpec(
            "Lock range",
            "lock_range",
            0.1,
            kind="float",
            minimum=0.001,
            maximum=0.999,
            decimals=3,
            single_step=0.005,
        ),
        ConfigFieldSpec("Loop gain", "loop_gain", 10, kind="int", minimum=1, maximum=100),
        ConfigFieldSpec("Update rate", "update_rate", 10, kind="int", minimum=0, maximum=1000),
        ConfigFieldSpec(
            "Objective NA",
            "objective_na",
            0.9,
            kind="float",
            minimum=0.01,
            maximum=9.999,
            decimals=3,
            single_step=0.01,
        ),
        ConfigFieldSpec(
            "Minimum SNR",
            "min_snr",
            2.0,
            kind="float",
            minimum=0.0,
            maximum=1000.0,
            decimals=2,
            single_step=0.1,
        ),
        ConfigFieldSpec(
            "Minimum absolute calibration measurement",
            "min_error",
            100,
            kind="int",
            minimum=0,
            maximum=100000,
        ),
    )

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__("Hardware Autofocus", parent)
        self.controller = controller
        self.devices_initialised = False
        self.strategy_running = False
        self.calibration_running = False
        self.calibration_progress = 0.0
        self.calibration_terminal_state: str | None = None
        self.autofocus_locked = False
        self.status_label = QLabel("Run Initialise Devices before using autofocus controls.")
        self.status_label.setWordWrap(True)
        self.state_label = QLabel("status: -")
        self.live_error_label = QLabel("Current CRISP error (last refresh): -")
        self.diagnostics_label = QLabel("calibration: -")
        self.diagnostics_label.setWordWrap(True)
        self.locked_label = QLabel("locked: -")
        self.note_label = muted_label("CRISP configuration values are applied before calibration.")
        self.note_label.setWordWrap(True)
        self.config_values = self._default_config_values()

        self.refresh_button = QPushButton("Refresh")
        self.configure_button = QPushButton("Configure")
        self.run_calibration_button = QPushButton("Calibrate")
        self.run_calibration_button.setToolTip("Run CRISP autofocus calibration.")
        self.lock_button = QPushButton("Lock")
        self.unlock_button = QPushButton("Unlock")
        self.cancel_calibration_button = QPushButton("Stop")
        self.cancel_calibration_button.setToolTip("Stop CRISP autofocus calibration.")
        self.calibration_operation_label = QLabel("operation: -")
        self.calibration_operation_label.setWordWrap(True)
        self.calibration_poll_timer = QTimer(self)
        self.calibration_poll_timer.setInterval(250)

        buttons = QGridLayout()
        buttons.addWidget(self.refresh_button, 0, 0)
        buttons.addWidget(self.configure_button, 0, 1)
        buttons.addWidget(self.run_calibration_button, 1, 0, 1, 2)
        buttons.addWidget(self.lock_button, 2, 0)
        buttons.addWidget(self.unlock_button, 2, 1)
        buttons.addWidget(self.cancel_calibration_button, 3, 0, 1, 2)
        buttons.setColumnStretch(0, 1)
        buttons.setColumnStretch(1, 1)

        stages_group = QGroupBox("Calibration stages")
        stages_layout = QVBoxLayout()
        self.calibration_stage_labels: list[QLabel] = []
        for stage_name, _start_progress in self.CALIBRATION_STAGES:
            stage_label = QLabel(f"○ {stage_name}")
            self.calibration_stage_labels.append(stage_label)
            stages_layout.addWidget(stage_label)
        stages_group.setLayout(stages_layout)

        layout = QVBoxLayout()
        layout.addWidget(self.status_label)
        layout.addWidget(self.state_label)
        layout.addWidget(self.live_error_label)
        layout.addWidget(self.diagnostics_label)
        layout.addWidget(self.locked_label)
        layout.addWidget(self.note_label)
        layout.addWidget(self.calibration_operation_label)
        layout.addWidget(stages_group)
        layout.addLayout(buttons)
        self.setLayout(layout)

        self.refresh_button.clicked.connect(self.controller.refresh_autofocus)
        self.configure_button.clicked.connect(self._open_config_dialog)
        self.run_calibration_button.clicked.connect(self._run_calibration)
        self.lock_button.clicked.connect(self._lock_autofocus)
        self.unlock_button.clicked.connect(self._unlock_autofocus)
        self.cancel_calibration_button.clicked.connect(self._cancel_calibration)
        self.calibration_poll_timer.timeout.connect(
            self.controller.refresh_autofocus_calibration_operation
        )
        self.controller.autofocus_status_received.connect(self.update_status)
        self.controller.operation_status_received.connect(self.update_operation_status)
        self.controller.lifecycle_status_received.connect(self.update_lifecycle_status)
        self.controller.strategy_status_received.connect(self.update_strategy_status)
        self.controller.request_error.connect(self._show_request_error)
        self._update_calibration_stages("pending", 0.0)
        self._sync_controls_enabled()

    @classmethod
    def _default_config_values(cls) -> dict[str, float | int]:
        return {field.key: field.value for field in cls.CONFIG_FIELDS}

    def _config_payload(self, *, runtime_only: bool = False) -> dict[str, float | int]:
        if not runtime_only:
            return dict(self.config_values)
        editable_keys = {field.key for field in self.CONFIG_FIELDS if field.editable}
        return {
            key: value
            for key, value in self.config_values.items()
            if key in editable_keys
        }

    def _open_config_dialog(self) -> None:
        if not self._ensure_devices_initialised():
            return
        dialog = ConfigDialog(
            title="Hardware Autofocus Configuration",
            fields=self._config_fields(),
            parent=self,
        )
        if dialog.exec_() != dialog.Accepted:
            return
        self._update_config_values({
            key: value
            for key, value in dialog.values().items()
            if key in {field.key for field in self.CONFIG_FIELDS if field.editable}
        })
        self._apply_config()

    def _config_fields(self) -> list[ConfigFieldSpec]:
        return [
            ConfigFieldSpec(
                label=field.label,
                key=field.key,
                value=self.config_values.get(field.key, field.value),
                kind=field.kind,
                minimum=field.minimum,
                maximum=field.maximum,
                decimals=field.decimals,
                single_step=field.single_step,
                editable=field.editable,
            )
            for field in self.CONFIG_FIELDS
        ]

    def _apply_config(self) -> None:
        if not self._ensure_devices_initialised():
            return
        self.status_label.setText("Applying autofocus configuration.")
        self.controller.configure_autofocus(config=self._config_payload(runtime_only=True))

    def _run_calibration(self) -> None:
        if not self._ensure_devices_initialised():
            return
        self.status_label.setText("Running autofocus calibration.")
        self.state_label.setText("status: Calibrating")
        self.state_label.setStyleSheet(self._state_style("Calibrating"))
        self.diagnostics_label.setText("calibration: in progress")
        self.calibration_running = True
        self.calibration_progress = 0.0
        self.calibration_terminal_state = None
        self.calibration_operation_label.setText("operation: starting")
        self._update_calibration_stages("running", 0.0)
        self.calibration_poll_timer.start()
        self._sync_controls_enabled()
        self.controller.initialise_autofocus(
            lock_after_initialise=False,
            config=self._config_payload(),
        )

    def update_operation_status(self, operation: dict) -> None:
        if operation.get("kind") != "autofocus_calibration":
            return
        state = str(operation.get("state", "-"))
        message = operation.get("message") or ""
        self.calibration_operation_label.setText(f"operation: {state} — {message}")
        self.calibration_progress = float(operation.get("progress", self.calibration_progress))
        self.calibration_running = state == "running"
        self._update_calibration_stages(state, self.calibration_progress)
        if not self.calibration_running:
            self.calibration_terminal_state = state
            self.calibration_poll_timer.stop()
            if state == "failed" and operation.get("error"):
                self.status_label.setText(str(operation["error"]))
                self.state_label.setText("status: Calibration failed")
                self.state_label.setStyleSheet(self._state_style("Calibration failed"))
                self.diagnostics_label.setText("calibration: failed")
            elif state == "cancelled":
                self.status_label.setText("Autofocus calibration cancelled.")
                self.state_label.setText("status: Calibration cancelled")
                self.state_label.setStyleSheet(self._state_style("Calibration cancelled"))
                self.diagnostics_label.setText("calibration: cancelled")
            else:
                self.status_label.setText(f"Autofocus calibration {state}.")
            self.controller.refresh_autofocus()
        self._sync_controls_enabled()

    def _cancel_calibration(self) -> None:
        if not self.calibration_running:
            return
        self.status_label.setText("Cancelling autofocus calibration.")
        self.state_label.setText("status: Cancelling calibration")
        self.state_label.setStyleSheet(self._state_style("Cancelling calibration"))
        self.controller.cancel_autofocus_calibration()

    def _lock_autofocus(self) -> None:
        if not self._ensure_devices_initialised():
            return
        self.status_label.setText("Locking autofocus.")
        self.controller.lock_autofocus()

    def _unlock_autofocus(self) -> None:
        if not self._ensure_devices_initialised():
            return
        self.status_label.setText("Unlocking autofocus.")
        self.controller.unlock_autofocus()

    def update_status(self, payload: dict) -> None:
        if payload.get("cached"):
            locked = payload.get("is_locked")
            if locked is not None:
                if self.autofocus_locked != locked:
                    self.state_label.setText("status: Locked" if locked else "status: Unlocked")
                self.autofocus_locked = bool(locked)
                self.locked_label.setText(f"locked: {self.autofocus_locked}")
            self._sync_controls_enabled()
            return
        status = payload.get("status", {})
        status_name = status.get("name") if isinstance(status, dict) else status
        self.autofocus_locked = bool(payload.get("is_locked"))
        calibration_result = payload.get("calibration_result")
        if self.calibration_running:
            display_state = "Calibrating"
        elif self.calibration_terminal_state == "cancelled":
            display_state = "Calibration cancelled"
        elif self.calibration_terminal_state == "failed":
            display_state = "Calibration failed"
        else:
            display_state = self._display_state(status_name, calibration_result)
        self.status_label.setText(
            f"initialised: {payload.get('is_initialised')}, alive: {payload.get('is_alive')}"
        )
        self.state_label.setText(f"status: {display_state}")
        self.state_label.setStyleSheet(self._state_style(display_state))
        live_error = payload.get("live_error")
        self.live_error_label.setText(
            "Current CRISP error (last refresh): unavailable"
            if live_error is None
            else f"Current CRISP error (last refresh): {live_error:g}"
        )
        if self.calibration_running:
            diagnostics = "calibration: in progress"
        elif self.calibration_terminal_state == "cancelled":
            diagnostics = "calibration: cancelled"
        elif self.calibration_terminal_state == "failed":
            diagnostics = "calibration: failed"
        else:
            diagnostics = self._diagnostics_text(calibration_result, payload.get("config"))
        self.diagnostics_label.setText(diagnostics)
        self.locked_label.setText(f"locked: {self.autofocus_locked}")
        config = payload.get("config")
        if isinstance(config, dict):
            self._update_config_values(config)
        self._sync_controls_enabled()

    def _update_config_values(self, config: dict) -> None:
        for key in self.config_values:
            if key not in config or config[key] is None:
                continue
            self.config_values[key] = config[key]

    def update_lifecycle_status(self, payload: dict) -> None:
        self.devices_initialised = hardware_available(payload, "autofocus")
        if payload.get("shutdown"):
            self.devices_initialised = False
        self._sync_controls_enabled()
        if not self.devices_initialised:
            self.status_label.setText("Run Initialise Devices before using autofocus controls.")
        elif self.status_label.text().startswith("Run Initialise Devices"):
            self.status_label.setText("Refresh autofocus to read status.")

    def update_strategy_status(self, payload: dict) -> None:
        self.strategy_running = bool(payload.get("running"))
        self._sync_controls_enabled()

    def _ensure_devices_initialised(self) -> bool:
        if self.devices_initialised:
            return True
        self.status_label.setText("Run Initialise Devices before using autofocus controls.")
        return False

    def _sync_controls_enabled(self) -> None:
        manual_controls_enabled = (
            self.devices_initialised
            and not self.strategy_running
            and not self.calibration_running
        )
        for widget in (
            self.configure_button,
            self.run_calibration_button,
            self.lock_button,
            self.unlock_button,
        ):
            widget.setEnabled(manual_controls_enabled)
        self.refresh_button.setEnabled(self.devices_initialised and not self.calibration_running)
        self.cancel_calibration_button.setEnabled(self.calibration_running)

    def _show_request_error(self, command, error: str) -> None:
        command_value = getattr(command, "value", command)
        if command_value == "autofocus.calibration_status" and self.calibration_running:
            self.status_label.setText(f"Calibration status refresh failed; retrying: {error}")
            return
        if command_value == "autofocus.cancel_calibration" and self.calibration_running:
            self.status_label.setText(f"Calibration cancellation request failed: {error}")
            return
        if command_value == "autofocus.initialise_autofocus":
            if "timeout" in error.lower() and self.calibration_running:
                self.status_label.setText(
                    f"Calibration start response timed out; checking backend state: {error}"
                )
                return
            self.calibration_running = False
            self.calibration_terminal_state = "failed"
            self.calibration_poll_timer.stop()
            self._update_calibration_stages("failed", self.calibration_progress)
            self.state_label.setText("status: Calibration failed")
            self.state_label.setStyleSheet(self._state_style("Calibration failed"))
            self.diagnostics_label.setText("calibration: failed")
            self._sync_controls_enabled()
        if (
            "autofocus" in error.lower()
            or self.status_label.text().endswith("autofocus.")
            or str(command_value).startswith("autofocus.")
        ):
            self.status_label.setText(error)

    @staticmethod
    def _format_status(status_name: str | None) -> str:
        if not status_name:
            return "-"
        labels = {
            "IDLE": "Idle",
            "READY": "Ready",
            "DIM": "Dim",
            "OUT_OF_FOCUS": "Out of focus",
            "IN_FOCUS": "In focus",
            "INHIBIT": "Inhibit",
            "ERROR": "Out of range",
            "LOG_CAL": "Log calibration",
        }
        return labels.get(status_name, str(status_name))

    @classmethod
    def _display_state(cls, status_name: str | None, calibration_result: object) -> str:
        if isinstance(calibration_result, dict) and calibration_result.get("cancelled"):
            return "Calibration cancelled"
        if status_name == "IN_FOCUS":
            return "Locked"
        if status_name in {"OUT_OF_FOCUS", "ERROR"}:
            return cls._format_status(status_name)
        if isinstance(calibration_result, dict):
            if not calibration_result.get("success") and not calibration_result.get("cancelled"):
                return "Calibration failed"
            if calibration_result.get("success") and status_name == "READY":
                return "Calibrated"
        return cls._format_status(status_name)

    @staticmethod
    def _state_style(display_state: str) -> str:
        if display_state in {"Calibrated", "Locked"}:
            return "font-weight: 600; color: #4caf50;"
        if display_state in {
            "Out of focus",
            "Out of range",
            "Calibration cancelled",
            "Cancelling calibration",
        }:
            return "font-weight: 600; color: #ffb74d;"
        if display_state == "Calibrating":
            return "font-weight: 600; color: #42a5f5;"
        if display_state == "Calibration failed":
            return "font-weight: 600; color: #ef5350;"
        return ""

    @staticmethod
    def _diagnostics_text(calibration_result: object, config: object) -> str:
        if not isinstance(calibration_result, dict):
            return "calibration: -"
        measurements = calibration_result.get("measurements")
        measurements = measurements if isinstance(measurements, dict) else {}
        config = config if isinstance(config, dict) else {}
        parts = ["calibration: passed" if calibration_result.get("success") else "calibration: failed"]
        if calibration_result.get("cancelled"):
            parts[0] = "calibration: cancelled"
        if "snr" in measurements:
            suffix = f" (minimum {config['min_snr']:g})" if config.get("min_snr") is not None else ""
            parts.append(f"SNR {measurements['snr']:g}{suffix}")
        if "error" in measurements:
            suffix = f" (minimum absolute {config['min_error']:g})" if config.get("min_error") is not None else ""
            parts.append(f"calibration measurement {measurements['error']:g}{suffix}")
        if calibration_result.get("failure_reason"):
            parts.append(str(calibration_result["failure_reason"]))
        return "; ".join(parts)

    def _update_calibration_stages(self, state: str, progress: float) -> None:
        """Render calibration progress without inferring completion from CRISP status."""
        if state == "completed":
            stage_states = ["completed"] * len(self.CALIBRATION_STAGES)
        elif state == "pending":
            stage_states = ["pending"] * len(self.CALIBRATION_STAGES)
        else:
            current_index = 0
            for index, (_name, start_progress) in enumerate(self.CALIBRATION_STAGES):
                if progress >= start_progress:
                    current_index = index
            stage_states = [
                "completed" if index < current_index else "pending"
                for index in range(len(self.CALIBRATION_STAGES))
            ]
            stage_states[current_index] = state if state in {"cancelled", "failed"} else "active"

        styles = {
            "pending": ("○", ""),
            "active": ("●", "font-weight: 600; color: #42a5f5;"),
            "completed": ("✓", "font-weight: 600; color: #4caf50;"),
            "cancelled": ("—", "font-weight: 600; color: #ffb74d;"),
            "failed": ("✕", "font-weight: 600; color: #ef5350;"),
        }
        for label, (stage_name, _start_progress), stage_state in zip(
            self.calibration_stage_labels,
            self.CALIBRATION_STAGES,
            stage_states,
        ):
            marker, stylesheet = styles[stage_state]
            label.setText(f"{marker} {stage_name}")
            label.setStyleSheet(stylesheet)
