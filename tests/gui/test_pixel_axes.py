"""Ruler coordinate checks independent of OpenGL and hardware."""

import pytest

from evomachine.gui.pixel_axes import pixel_ticks


def test_pixel_ticks_follow_image_coordinates_and_zoom():
    ticks = pixel_ticks(-100, 3300, 3200, 600)
    assert [value for _, value in ticks] == list(range(0, 3200, 500))
    assert ticks[0][0] == pytest.approx(100 / 3400)
    assert [value for _, value in pixel_ticks(490, 710, 3200, 600)] == list(range(500, 701, 50))
    assert all(0 <= value < 1080 for _, value in pixel_ticks(-50, 1200, 1080, 600))


def test_pixel_ticks_handle_reversed_view_and_fractional_zoom():
    assert pixel_ticks(100, 0, 101, 500) == [(0.0, 100), (0.2, 80), (0.4, 60), (0.6, 40), (0.8, 20), (1.0, 0)][::-1]
    assert [value for _, value in pixel_ticks(10.1, 12.9, 100, 800)] == [11, 12]
    assert pixel_ticks(0, 0, 3200, 600) == []
    assert pixel_ticks(4000, 5000, 3200, 600) == []
