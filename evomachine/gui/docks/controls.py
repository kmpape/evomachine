from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from evomachine.gui.central_workspace import CentralVisualWorkspace
from evomachine.gui.controller import EvoMachineGuiController
from evomachine.gui.panels.acquisition import (
    AcquisitionStatusPanel,
    FrameAcquisitionSettingsPanel,
    ManualAcquisitionPanel,
    ManualAcquisitionSaveConfig,
    OutputConfigurationPanel,
    SavedImageLoaderPanel,
    ZStackSettingsPanel,
)
from evomachine.gui.panels.autofocus import AutofocusPanel
from evomachine.gui.panels.camera import CameraPanel
from evomachine.gui.panels.dmd import DmdPanel
from evomachine.gui.panels.filterwheel import FilterWheelPanel
from evomachine.gui.panels.leds import LedManagerPanel
from evomachine.gui.panels.software_focus import SoftwareFocusPanel
from evomachine.gui.panels.reference_focus import StrategyReferenceDialog
from evomachine.gui.panels.stage import StagePanel
from evomachine.gui.panels.strategy import FovSetupPanel, StrategySetupPanel


class EvoMachineControlsDock(QWidget):
    """Napari dock widget containing modular evomachine control panels."""

    def __init__(self, napari_viewer=None):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.viewer = napari_viewer
        if self.viewer is not None:
            from evomachine.gui.error_logging import install_gui_error_logging

            disconnect_logging = install_gui_error_logging()
            self.destroyed.connect(lambda: disconnect_logging())
        self.controller = EvoMachineGuiController()
        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(self.controller.close)
        self.central_workspace = (
            CentralVisualWorkspace(viewer=self.viewer, controller=self.controller)
            if self.viewer is not None
            else None
        )
        self.controller.probe_image_transport()

        main_controls = QGroupBox("Device Controls")
        main_controls.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_controls_layout = QVBoxLayout()
        self.device_tabs = self._build_device_tabs()
        main_controls_layout.addWidget(self.device_tabs, stretch=1)
        main_controls.setLayout(main_controls_layout)

        workflow_tabs = QTabWidget()
        workflow_tabs.addTab(self._scrollable_tab(self._build_acquisition_tab()), "Acquisition")
        workflow_tabs.addTab(self._scrollable_tab(self._build_strategy_tab()), "Strategy")
        workflow_tabs.addTab(self._scrollable_tab(self._build_focus_tab()), "Focus")
        self._reference_review_dialog = None
        self.controller.strategy_focus_received.connect(self._review_reference)

        controls_splitter = QSplitter(Qt.Horizontal)
        controls_splitter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        controls_splitter.setChildrenCollapsible(False)
        controls_splitter.addWidget(main_controls)
        controls_splitter.addWidget(workflow_tabs)
        controls_splitter.setStretchFactor(0, 1)
        controls_splitter.setStretchFactor(1, 1)
        controls_splitter.setSizes([1, 1])

        self.main_controls = main_controls
        self.workflow_tabs = workflow_tabs
        self.controls_splitter = controls_splitter

        layout = QVBoxLayout()
        layout.addWidget(controls_splitter, stretch=1)
        self.setLayout(layout)

    def closeEvent(self, event) -> None:  # noqa: N802
        super().closeEvent(event)

    @staticmethod
    def _scrollable_tab(widget: QWidget) -> QScrollArea:
        EvoMachineControlsDock._make_panel_contents_responsive(widget)
        widget_policy = widget.sizePolicy()
        widget_policy.setHorizontalPolicy(QSizePolicy.Ignored)
        widget.setSizePolicy(widget_policy)
        scroll_area = QScrollArea()
        scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(widget)
        return scroll_area

    @staticmethod
    def _make_panel_contents_responsive(widget: QWidget) -> None:
        for label in widget.findChildren(QLabel):
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            label_policy = label.sizePolicy()
            label_policy.setHorizontalPolicy(QSizePolicy.Ignored)
            label.setSizePolicy(label_policy)
        for button in widget.findChildren(QPushButton):
            button.setMinimumWidth(0)
            button.setMinimumHeight(button.fontMetrics().height() + 10)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _build_device_tabs(self) -> QTabWidget:
        """Build device panels as independently scrollable tabs.

        Returns:
            Device tabs ordered by stage, LEDs/filter wheel, camera, and DMD.
        """
        tabs = QTabWidget()
        device_panels = (
            ("Stage", StagePanel(controller=self.controller)),
            ("LEDs/FW", self._build_leds_filter_wheel_tab()),
            ("Camera", CameraPanel(controller=self.controller)),
            ("DMD", DmdPanel(controller=self.controller)),
        )
        for title, panel in device_panels:
            tabs.addTab(self._scrollable_tab(panel), title)
        return tabs

    def _build_leds_filter_wheel_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(LedManagerPanel(controller=self.controller))
        layout.addWidget(QLabel("Filter Wheel"))
        layout.addWidget(FilterWheelPanel(controller=self.controller))
        layout.addStretch(1)
        return widget

    def _review_reference(self, payload):
        review = payload.get("review")
        if review is None or self._reference_review_dialog is not None:
            return
        dialog = StrategyReferenceDialog(self.controller, review, self)
        self._reference_review_dialog = dialog
        def finished(_):
            self._reference_review_dialog = None
            dialog.deleteLater()
        dialog.finished.connect(finished)
        dialog.open()

    def _build_focus_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(AutofocusPanel(controller=self.controller))
        layout.addWidget(SoftwareFocusPanel(controller=self.controller))
        layout.addStretch(1)
        return widget

    def _build_acquisition_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout()
        save_config = ManualAcquisitionSaveConfig()
        settings_panel = FrameAcquisitionSettingsPanel(
            controller=self.controller,
            save_config=save_config,
        )
        layout.addWidget(settings_panel)
        layout.addWidget(OutputConfigurationPanel(
            controller=self.controller,
            save_config=save_config,
        ))
        layout.addWidget(ManualAcquisitionPanel(
            controller=self.controller,
            settings_provider=settings_panel.payload,
        ))
        layout.addWidget(ZStackSettingsPanel(
            controller=self.controller,
            settings_provider=settings_panel.payload,
        ))
        layout.addWidget(SavedImageLoaderPanel(controller=self.controller))
        layout.addWidget(AcquisitionStatusPanel(controller=self.controller))
        layout.addStretch(1)
        widget.setLayout(layout)
        return widget

    def _build_strategy_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 6)
        for panel in (
            FovSetupPanel(controller=self.controller),
            OutputConfigurationPanel(controller=self.controller),
            StrategySetupPanel(controller=self.controller),
        ):
            panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
            layout.addWidget(panel)
        layout.addStretch(1)
        widget.setLayout(layout)
        return widget
