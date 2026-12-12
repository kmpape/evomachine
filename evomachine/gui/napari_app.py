from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from evomachine.gui.central_workspace import fit_central_viewer

REFERENCE_WINDOW_WIDTH = 1280
REFERENCE_WINDOW_HEIGHT = 800
REFERENCE_CONTROLS_DOCK_WIDTH = 610
REFERENCE_LOG_DOCK_HEIGHT = 100
CONTROLS_DOCK_WIDTH_RATIO = REFERENCE_CONTROLS_DOCK_WIDTH / REFERENCE_WINDOW_WIDTH
LOG_DOCK_HEIGHT_RATIO = REFERENCE_LOG_DOCK_HEIGHT / REFERENCE_WINDOW_HEIGHT
MINIMUM_CONTROLS_DOCK_WIDTH = 480
MINIMUM_LOG_DOCK_HEIGHT = 72
MAXIMUM_LOG_DOCK_HEIGHT_RATIO = 0.2
STATUS_DOCK_HEIGHT_RATIO = 0.6


def _configure_left_docks(viewer, *, status_dock_widget) -> None:
    """Stack controller status above image settings and hide the layer list.

    Args:
        viewer: Napari viewer whose native docks are being configured.
        status_dock_widget: Application controller-status dock.
    """
    qt_window = getattr(viewer.window, "_qt_window", None)
    qt_viewer = getattr(viewer.window, "_qt_viewer", None)
    if qt_window is None or qt_viewer is None:
        return

    layer_controls = getattr(qt_viewer, "dockLayerControls", None)
    layer_list = getattr(qt_viewer, "dockLayerList", None)
    if layer_list is not None:
        layer_list.hide()
    if layer_controls is None:
        return

    set_title = getattr(layer_controls, "setWindowTitle", None)
    if callable(set_title):
        set_title("Image Settings")
    toggle_action = getattr(layer_controls, "toggleViewAction", None)
    if callable(toggle_action):
        action = toggle_action()
        if action is not None:
            action.setText("Image Settings")

    from PyQt5.QtCore import Qt

    qt_window.addDockWidget(Qt.LeftDockWidgetArea, layer_controls)
    qt_window.addDockWidget(Qt.LeftDockWidgetArea, status_dock_widget)
    layer_controls.show()
    status_dock_widget.show()
    qt_window.splitDockWidget(status_dock_widget, layer_controls, Qt.Vertical)


def _schedule_startup_central_viewer_fit(viewer) -> None:
    """Queue one fit after the preconfigured window has received its final geometry."""
    from PyQt5.QtCore import QTimer

    QTimer.singleShot(0, lambda viewer=viewer: _reset_view(viewer))


def _show_with_startup_layout(
    viewer,
    *,
    controls_dock_widget,
    logs_dock_widget=None,
    status_dock_widget=None,
) -> None:
    """Restore window geometry, configure docks, then queue the sole viewer fit."""
    viewer.show()
    _apply_startup_dock_layout(
        viewer,
        controls_dock_widget=controls_dock_widget,
        logs_dock_widget=logs_dock_widget,
        status_dock_widget=status_dock_widget,
    )
    _schedule_startup_central_viewer_fit(viewer)


def _apply_startup_dock_layout(
    viewer,
    *,
    controls_dock_widget,
    logs_dock_widget=None,
    status_dock_widget=None,
) -> None:
    _configure_bottom_dock_corners(viewer)
    if status_dock_widget is not None:
        _configure_left_docks(viewer, status_dock_widget=status_dock_widget)
    if logs_dock_widget is not None:
        _resize_logs_dock(viewer, logs_dock_widget=logs_dock_widget)
    if status_dock_widget is not None:
        _resize_left_docks(viewer, status_dock_widget=status_dock_widget)
    _resize_controls_dock(viewer, controls_dock_widget=controls_dock_widget)


def _resize_left_docks(viewer, *, status_dock_widget) -> None:
    """Allocate the usable left column 60/40 to status and image settings.

    Args:
        viewer: Napari viewer containing the native image-settings dock.
        status_dock_widget: Controller-status dock occupying the upper row.
    """
    qt_window = getattr(viewer.window, "_qt_window", None)
    qt_viewer = getattr(viewer.window, "_qt_viewer", None)
    layer_controls = getattr(qt_viewer, "dockLayerControls", None)
    resize_docks = getattr(qt_window, "resizeDocks", None)
    if layer_controls is None or not callable(resize_docks):
        return
    window_height = _widget_extent(qt_window, "height", REFERENCE_WINDOW_HEIGHT)
    usable_height = max(1, window_height - _log_dock_target_height(window_height))
    status_height = round(usable_height * STATUS_DOCK_HEIGHT_RATIO)
    image_settings_height = usable_height - status_height
    from PyQt5.QtCore import Qt

    resize_docks(
        [status_dock_widget, layer_controls],
        [status_height, image_settings_height],
        Qt.Vertical,
    )


def _resize_logs_dock(viewer, *, logs_dock_widget) -> None:
    show = getattr(logs_dock_widget, "show", None)
    if callable(show):
        show()
    set_visible = getattr(logs_dock_widget, "setVisible", None)
    if callable(set_visible):
        set_visible(True)
    raise_dock = getattr(logs_dock_widget, "raise_", None)
    if callable(raise_dock):
        raise_dock()
    set_minimum_height = getattr(logs_dock_widget, "setMinimumHeight", None)
    if callable(set_minimum_height):
        set_minimum_height(0)
    qt_window = getattr(viewer.window, "_qt_window", None)
    resize_docks = getattr(qt_window, "resizeDocks", None)
    if not callable(resize_docks):
        return
    window_height = _widget_extent(qt_window, "height", REFERENCE_WINDOW_HEIGHT)
    target_height = _log_dock_target_height(window_height)
    maximum_height = max(
        target_height,
        round(window_height * MAXIMUM_LOG_DOCK_HEIGHT_RATIO),
    )
    set_maximum_height = getattr(logs_dock_widget, "setMaximumHeight", None)
    if callable(set_maximum_height):
        set_maximum_height(maximum_height)
    from PyQt5.QtCore import Qt

    resize_docks([logs_dock_widget], [target_height], Qt.Vertical)


def _log_dock_target_height(window_height: int) -> int:
    """Calculate the preferred application-log height.

    Args:
        window_height: Current outer window height in pixels.

    Returns:
        Preferred log-dock height in pixels.
    """
    return max(MINIMUM_LOG_DOCK_HEIGHT, round(window_height * LOG_DOCK_HEIGHT_RATIO))


def _configure_bottom_dock_corners(viewer) -> None:
    """Allow the application-log dock to span the full window width."""
    qt_window = getattr(viewer.window, "_qt_window", None)
    set_corner = getattr(qt_window, "setCorner", None)
    if not callable(set_corner):
        return
    from PyQt5.QtCore import Qt

    set_corner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
    set_corner(Qt.BottomRightCorner, Qt.BottomDockWidgetArea)


def _resize_controls_dock(viewer, *, controls_dock_widget) -> None:
    """Size the two-column controls in proportion to the current window."""
    qt_window = getattr(viewer.window, "_qt_window", None)
    resize_docks = getattr(qt_window, "resizeDocks", None)
    if not callable(resize_docks):
        return
    window_width = _widget_extent(qt_window, "width", REFERENCE_WINDOW_WIDTH)
    target_width = max(
        MINIMUM_CONTROLS_DOCK_WIDTH,
        round(window_width * CONTROLS_DOCK_WIDTH_RATIO),
    )

    from PyQt5.QtCore import Qt

    resize_docks(
        [controls_dock_widget],
        [target_width],
        Qt.Horizontal,
    )


def _widget_extent(widget, name: str, fallback: int) -> int:
    """Return a positive Qt widget dimension, or a stable startup fallback."""
    extent = getattr(widget, name, None)
    value = extent() if callable(extent) else extent
    if isinstance(value, int | float) and value > 0:
        return round(value)
    return fallback


def _reset_view(viewer) -> None:
    reset_view = getattr(viewer, "reset_view", None)
    if callable(reset_view):
        fit_central_viewer(viewer)


def main(argv: Sequence[str] | None = None) -> int:
    """Launch Napari with the EvoMachine control and status dock widgets."""
    args = list(sys.argv[1:] if argv is None else argv)
    unsupported_options = [arg for arg in args if arg.startswith("-")]
    if unsupported_options:
        raise ValueError(
            "evomachine.gui.napari_app: source-tree launcher only accepts image paths, "
            f"not Napari CLI options: {unsupported_options}."
        )

    import napari
    from evomachine.gui.error_logging import install_gui_error_logging

    disconnect_error_logging = install_gui_error_logging()

    from evomachine.gui.plugin import (
        ApplicationLogsDock,
        EvoMachineControlsDock,
        PeripheralControllerStatusDock,
    )
    from evomachine.gui.autostrat_dialog import prompt_autostrat_configuration

    viewer = napari.Viewer(show=False)
    _configure_bottom_dock_corners(viewer)
    controls_dock = EvoMachineControlsDock(napari_viewer=viewer)
    controls_dock_widget = viewer.window.add_dock_widget(
        controls_dock, name="EvoMachine Controls", area="right"
    )
    status_dock = PeripheralControllerStatusDock(controller=controls_dock.controller)
    status_dock_widget = viewer.window.add_dock_widget(
        status_dock,
        name="Controller Status",
        area="left",
    )
    logs_dock = ApplicationLogsDock(controller=controls_dock.controller)
    logs_dock_widget = viewer.window.add_dock_widget(
        logs_dock,
        name="Application Logs",
        area="bottom",
        tabify=True,
    )
    for path in args:
        viewer.open(str(Path(path)))
    # Napari restores the saved window geometry in show(). Size the docks now,
    # before the event loop paints the window, so their proportions use the
    # real window dimensions without producing visible intermediate layouts.
    _show_with_startup_layout(
        viewer,
        controls_dock_widget=controls_dock_widget,
        logs_dock_widget=logs_dock_widget,
        status_dock_widget=status_dock_widget,
    )
    prompt_autostrat_configuration(controls_dock.controller, controls_dock)
    try:
        napari.run()
    finally:
        disconnect_error_logging()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
