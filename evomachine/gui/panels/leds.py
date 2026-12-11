from __future__ import annotations

from evomachine.gui.panels.common import hardware_available

import time

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from evomachine.gui.panels.config_dialog import ConfigDialog, ConfigFieldSpec
from evomachine.gui.panels.common import NoWheelDoubleSpinBox
from evomachine.types import LEDType


LED_GROUPS = (
    (
        "SyncBoard",
        (
            LEDType.LED_385_NM,
            LEDType.LED_450_NM,
            LEDType.LED_515_NM,
            LEDType.LED_565_NM,
            LEDType.LED_645_NM,
        ),
    ),
    ("ASI Tiger", (LEDType.LED_OVERHEAD_TIGER,)),
    ("KWR103", (LEDType.LED_OVERHEAD,)),
)

# Temporary shared selection list until the backend exposes a machine LED catalogue.
GUI_LED_TYPES = tuple(led for _group_name, leds in LED_GROUPS for led in leds)

LED_LABELS = {
    LEDType.LED_385_NM: "385",
    LEDType.LED_450_NM: "450",
    LEDType.LED_515_NM: "515",
    LEDType.LED_565_NM: "565",
    LEDType.LED_645_NM: "645",
    LEDType.LED_OVERHEAD_TIGER: "Tiger overhead",
    LEDType.LED_OVERHEAD: "KWR103 overhead",
}

LED_BUTTON_LABELS = {
    **LED_LABELS,
    LEDType.LED_OVERHEAD_TIGER: "Overhead",
    LEDType.LED_OVERHEAD: "Overhead",
}

MANUAL_BRIGHTNESS_MAX = 100.0
MANUAL_BRIGHTNESS_DEFAULT = 10.0
HIGH_BRIGHTNESS_THRESHOLD = 29.0
DEFAULT_HIGH_BRIGHTNESS_DURATION_S = 3.0
TIMED_LED_REFRESH_GRACE_MS = 100

SYNCBOARD_WAVELENGTH_COLOURS = {
    # Spectral colours are approximated in sRGB; 385 nm uses visible violet
    # because a standard display cannot reproduce ultraviolet light.
    LEDType.LED_385_NM: "#8f00ff",
    LEDType.LED_450_NM: "#004cff",
    LEDType.LED_515_NM: "#00e65c",
    LEDType.LED_565_NM: "#d6e600",
    LEDType.LED_645_NM: "#ff3030",
}


class LedManagerPanel(QWidget):
    """Simple LEDManager control panel."""

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self.led_buttons: dict[LEDType, QPushButton] = {}
        self.brightness_inputs: dict[LEDType, NoWheelDoubleSpinBox] = {}
        self.available_leds: set[LEDType] = set()
        self._timed_led_stop_times: dict[LEDType, float] = {}
        self._led_readiness = {}
        self._last_known_states: dict[str, dict] = {}
        self.devices_initialised = False
        self.strategy_running = False
        self.state_label = QLabel("Run Initialise Devices before using LED controls.")

        refresh_button = QPushButton("Refresh")
        refresh_button.setEnabled(False)
        self.refresh_button = refresh_button
        self.configure_button = QPushButton("Configure")
        self.configure_button.setEnabled(False)
        self.high_brightness_duration_s = DEFAULT_HIGH_BRIGHTNESS_DURATION_S

        led_layout = QVBoxLayout()
        for group_name, led_types in LED_GROUPS:
            group_label = QLabel(group_name)
            group_label.setStyleSheet("font-weight: 600;")
            led_layout.addWidget(group_label)
            led_layout.addLayout(self._build_led_button_grid(led_types))

        buttons = QGridLayout()
        buttons.addWidget(refresh_button, 0, 0)
        buttons.addWidget(self.configure_button, 0, 1)

        layout = QVBoxLayout()
        layout.addLayout(led_layout)
        layout.addLayout(buttons)
        layout.addWidget(self.state_label)
        layout.addStretch(1)
        self.setLayout(layout)

        refresh_button.clicked.connect(self.controller.refresh_leds)
        self.configure_button.clicked.connect(self._open_config_dialog)
        self.controller.led_list_received.connect(self.update_leds)
        self.controller.led_state_received.connect(self.update_state)
        self.controller.lifecycle_status_received.connect(self.update_lifecycle_status)
        self.controller.strategy_status_received.connect(self.update_strategy_status)
        self.controller.request_error.connect(self._show_request_error)

    def _build_led_button_grid(self, led_types: tuple[LEDType, ...]) -> QGridLayout:
        grid = QGridLayout()
        grid.addWidget(QLabel("LED"), 0, 0)
        grid.addWidget(QLabel("Brightness"), 0, 1)
        for index, led_type in enumerate(led_types):
            button = QPushButton(LED_BUTTON_LABELS.get(led_type, led_type.name))
            button.setCheckable(True)
            button.setEnabled(False)
            button.setToolTip(LED_LABELS.get(led_type, led_type.name))
            wavelength_colour = SYNCBOARD_WAVELENGTH_COLOURS.get(led_type)
            if wavelength_colour is not None:
                button.setStyleSheet(
                    "QPushButton {"
                    f" border: 2px solid {wavelength_colour};"
                    " border-radius: 4px;"
                    "}"
                )
                button.setToolTip(f"{LED_LABELS[led_type]} nm wavelength")
            button.toggled.connect(
                lambda checked, selected=led_type: self._toggle_led(selected, checked)
            )

            brightness_input = self._brightness_input()
            brightness_input.setEnabled(False)
            brightness_input.valueChanged.connect(
                lambda _value, selected=led_type: self._update_active_led(selected)
            )

            self.led_buttons[led_type] = button
            self.brightness_inputs[led_type] = brightness_input

            row = index + 1
            grid.addWidget(button, row, 0)
            grid.addWidget(brightness_input, row, 1)
        return grid

    @staticmethod
    def _brightness_input() -> NoWheelDoubleSpinBox:
        box = NoWheelDoubleSpinBox()
        box.setRange(0.0, MANUAL_BRIGHTNESS_MAX)
        box.setDecimals(0)
        box.setSingleStep(1.0)
        box.setValue(MANUAL_BRIGHTNESS_DEFAULT)
        return box

    def _toggle_led(self, led_type: LEDType, checked: bool) -> None:
        if not self.devices_initialised:
            self._set_led_checked(led_type, False)
            self.state_label.setText("Run Initialise Devices before using LED controls.")
            return
        if led_type not in self.available_leds:
            return
        if checked:
            self._set_led(led_type)
            return
        self.controller.disable_led(led=led_type.name)
        self.state_label.setText(f"Disabling {self._format_led(led_type)}")

    def _set_led(self, led_type: LEDType) -> None:
        brightness = self.brightness_inputs[led_type].value()
        self.controller.set_led(
            led=led_type.name,
            brightness=brightness,
            duration=self._high_brightness_duration_ms(led_type, brightness),
        )
        self.state_label.setText(f"Setting {self._format_led(led_type)}")

    def _high_brightness_duration_ms(
            self,
            led_type: LEDType,
            brightness: float,
    ) -> float | None:
        if (
            led_type not in SYNCBOARD_WAVELENGTH_COLOURS
            or brightness <= HIGH_BRIGHTNESS_THRESHOLD
        ):
            return None
        return self.high_brightness_duration_s * 1000.0

    def _update_active_led(self, led_type: LEDType) -> None:
        button = self.led_buttons[led_type]
        if self.devices_initialised and button.isEnabled() and button.isChecked():
            self._set_led(led_type)

    def _open_config_dialog(self) -> None:
        if not self.devices_initialised:
            self.state_label.setText("Run Initialise Devices before using LED controls.")
            return
        dialog = ConfigDialog(
            title="LED Manager Configuration",
            fields=self._config_fields(),
            parent=self,
        )
        if dialog.exec_() != dialog.Accepted:
            return
        self.high_brightness_duration_s = float(
            dialog.values()["high_brightness_duration_s"]
        )

    def update_leds(self, leds: list[str]) -> None:
        self.available_leds = {self._led_type_from_name(led) for led in leds}
        self._sync_controls_enabled()
        self._update_status_label()

    def update_lifecycle_status(self, payload: dict) -> None:
        self._led_readiness = payload.get("device_readiness", {})
        self.devices_initialised = hardware_available(payload, "leds")
        if payload.get("shutdown"):
            self.devices_initialised = False
        self._sync_controls_enabled()
        self._update_status_label()

    def update_strategy_status(self, payload: dict) -> None:
        self.strategy_running = bool(payload.get("running"))
        self._sync_controls_enabled()

    def _sync_controls_enabled(self) -> None:
        self.refresh_button.setEnabled(self.devices_initialised)
        manual_controls_enabled = self.devices_initialised and not self.strategy_running
        self.configure_button.setEnabled(manual_controls_enabled)
        for led_type, button in self.led_buttons.items():
            is_enabled = (manual_controls_enabled and led_type in self.available_leds
                          and self._led_readiness.get(f"led:{led_type.name}", True))
            button.setEnabled(is_enabled)
            self.brightness_inputs[led_type].setEnabled(is_enabled)
            if led_type not in self.available_leds:
                self._set_led_checked(led_type, False)

    def update_state(self, state: dict) -> None:
        self._last_known_states[state["led"]] = dict(state)
        led_type = self._led_type_from_name(state.get("led"))
        if led_type in self.led_buttons:
            brightness = state.get("brightness")
            if state.get("is_on") is True and isinstance(brightness, int | float):
                self._set_brightness_value(led_type, float(brightness))
            if state.get("is_on") is False:
                self._set_led_checked(led_type, False)
                self._timed_led_stop_times.pop(led_type, None)
            elif state.get("is_on") is True:
                self._set_led_checked(led_type, True)
                self._schedule_timed_state_refresh(
                    led_type=led_type, stop_time=state.get("stop_time")
                )
        if state.get("is_on") is True and isinstance(state.get("stop_time"), int | float):
            self.state_label.setText(
                f"{self._format_led(led_type)}: brightness {state.get('brightness')}, "
                "timed illumination active"
            )
        else:
            self.state_label.setText(
                f"{self._format_led(led_type)}: brightness {state.get('brightness')}, "
                f"on {state.get('is_on')}"
            )

    def _schedule_timed_state_refresh(self, led_type: LEDType, stop_time: object) -> None:
        if not isinstance(stop_time, int | float):
            return
        self._timed_led_stop_times[led_type] = float(stop_time)
        delay_ms = (
            max(0, int(round((float(stop_time) - time.time()) * 1000))) + TIMED_LED_REFRESH_GRACE_MS
        )
        QTimer.singleShot(
            delay_ms,
            lambda selected=led_type, deadline=float(stop_time): self._refresh_timed_led_state(
                selected, deadline
            ),
        )

    def _show_request_error(self, command: object, error: str) -> None:
        """Restore confirmed selections when a manual LED request fails."""
        if getattr(command, "value", command) not in {"led.set", "led.disable", "led.disable_all"}:
            return
        for state in self._last_known_states.values():
            self.update_state(state)
        self.state_label.setText(error)

    def _refresh_timed_led_state(self, led_type: LEDType, stop_time: float) -> None:
        if self._timed_led_stop_times.get(led_type) != stop_time:
            return
        if self.devices_initialised and led_type in self.available_leds:
            self.controller.refresh_led_state(led=led_type.name)

    def _set_led_checked(self, led_type: LEDType, checked: bool) -> None:
        button = self.led_buttons[led_type]
        was_blocked = button.blockSignals(True)
        button.setChecked(checked)
        button.blockSignals(was_blocked)

    def _set_brightness_value(self, led_type: LEDType, brightness: float) -> None:
        brightness_input = self.brightness_inputs[led_type]
        was_blocked = brightness_input.blockSignals(True)
        brightness_input.setValue(min(brightness, MANUAL_BRIGHTNESS_MAX))
        brightness_input.blockSignals(was_blocked)

    def _update_status_label(self) -> None:
        if not self.devices_initialised:
            self.state_label.setText("Run Initialise Devices before using LED controls.")
            return
        if self.available_leds:
            self.state_label.setText("Press an LED button to enable or disable it")
        else:
            self.state_label.setText("Refresh LEDs to enable available channels")

    def _config_fields(self) -> list[ConfigFieldSpec]:
        return [
            ConfigFieldSpec(
                "Available LEDs", "available_leds", self._available_led_labels(), editable=False
            ),
            ConfigFieldSpec(
                "Brightness max", "brightness_max", MANUAL_BRIGHTNESS_MAX, editable=False
            ),
            ConfigFieldSpec(
                "Brightness default",
                "brightness_default",
                MANUAL_BRIGHTNESS_DEFAULT,
                editable=False,
            ),
            ConfigFieldSpec("Timed threshold", "timed_threshold", "> 29", editable=False),
            ConfigFieldSpec(
                "Duration when above threshold (s)",
                "high_brightness_duration_s",
                self.high_brightness_duration_s,
                kind="float",
                minimum=0.1,
                maximum=3600.0,
                decimals=1,
                single_step=0.5,
            ),
        ]

    def _available_led_labels(self) -> list[str]:
        return [
            self._format_led(led_type)
            for led_type in sorted(self.available_leds, key=lambda led_type: led_type.name)
        ]

    @staticmethod
    def _led_type_from_name(led: str | LEDType | None) -> LEDType:
        if isinstance(led, LEDType):
            return led
        if isinstance(led, str):
            return LEDType[led]
        raise ValueError(f"Unknown LED value: {led!r}")

    @staticmethod
    def _format_led(led_type: LEDType) -> str:
        return LED_LABELS.get(led_type, led_type.name)
