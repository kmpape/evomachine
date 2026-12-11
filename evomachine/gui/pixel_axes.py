"""Pixel coordinate rulers for the two-dimensional Napari image canvas."""

from __future__ import annotations

from math import ceil, floor, isfinite, log10

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import QGridLayout, QWidget


def pixel_ticks(start: float, end: float, extent: int, pixels: int):
    """Return readable (screen fraction, pixel coordinate) ticks within the image."""
    span = end - start
    if not isfinite(span) or span == 0 or extent < 1 or pixels < 1:
        return []
    target = abs(span) * 80 / pixels
    decade = 10 ** floor(log10(target))
    step = next(value * decade for value in (1, 2, 5, 10) if value * decade >= target)
    # Pixel coordinates are integers, even at high zoom.
    step = max(1, step)
    low, high = max(0, min(start, end)), min(extent - 1, max(start, end))
    first, last = ceil(low / step), floor(high / step)
    return [((index * step - start) / span, round(index * step))
            for index in range(first, last + 1)]


class PixelAxes(QWidget):
    """Place pixel rulers outside the canvas without covering image pixels."""

    def __init__(self, canvas, viewer, layer_provider, image_widget):
        parent = image_widget.parentWidget()
        parent_layout = parent.layout()
        index = parent_layout.indexOf(image_widget)
        super().__init__(parent)
        self.canvas = canvas
        self.viewer = viewer
        self.layer_provider = layer_provider
        self.horizontal = _PixelRuler(self, horizontal=True)
        self.vertical = _PixelRuler(self, horizontal=False)
        parent_layout.removeWidget(image_widget)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.vertical, 0, 0)
        layout.addWidget(image_widget, 0, 1)
        layout.addWidget(self.horizontal, 1, 1)
        layout.setRowStretch(0, 1)
        layout.setColumnStretch(1, 1)
        parent_layout.insertWidget(index, self)
        canvas.native.installEventFilter(self)
        canvas.events.draw.connect(self._refresh)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize:
            self._refresh()
        return False

    def _refresh(self, _event=None):
        self.horizontal.update()
        self.vertical.update()


class _PixelRuler(QWidget):
    def __init__(self, axes, *, horizontal):
        super().__init__(axes)
        self.axes = axes
        self.horizontal = horizontal
        if horizontal:
            self.setFixedHeight(32)
        else:
            self.setFixedWidth(54)

    def paintEvent(self, _event):
        axes = self.axes
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202328"))
        painter.setPen(QColor("#d9dde5"))
        painter.drawText(3, self.height() - 3 if self.horizontal else 14,
                         "X (px)" if self.horizontal else "Y (px)")
        layer = axes.layer_provider()
        if layer is not None and axes.viewer.dims.ndisplay == 2:
            native = axes.canvas.native
            origin = layer.world_to_data(axes.canvas._map_canvas2world((0, 0)))
            corner = layer.world_to_data(
                axes.canvas._map_canvas2world((native.width(), native.height()))
            )
            dimension = -1 if self.horizontal else -2
            length = self.width() if self.horizontal else self.height()
            ticks = pixel_ticks(origin[dimension], corner[dimension],
                                layer.data.shape[dimension], length)
            for fraction, coordinate in ticks:
                position = round(fraction * length)
                if self.horizontal:
                    painter.drawLine(position, 0, position, 5)
                    painter.drawText(position - 24, 5, 48, 16, Qt.AlignCenter, str(coordinate))
                elif position > 20:
                    painter.drawLine(self.width() - 5, position, self.width(), position)
                    painter.drawText(0, position - 8, self.width() - 7, 16,
                                     Qt.AlignRight | Qt.AlignVCenter, str(coordinate))
        painter.end()
