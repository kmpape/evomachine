from __future__ import annotations

from evomachine.gui.protocol import GuiCommandType
from evomachine.gui.request_map import GUI_REQUEST_HANDLERS


def test_gui_request_map_handles_every_command_type() -> None:
    assert set(GUI_REQUEST_HANDLERS) == set(GuiCommandType)


def test_focus_poll_timing_payload_defaults_and_overrides():
    from evomachine.gui.request_map import _standard_focus_config, gui_fov_config_from_payload

    default = _standard_focus_config(None, {})
    assert default.out_of_focus_wait_s == 60
    assert default.out_of_focus_poll_interval_s == 2
    custom = _standard_focus_config(None, {"out_of_focus_wait_s": 35,
                                         "out_of_focus_poll_interval_s": 1.5})
    assert custom.out_of_focus_wait_s == 35
    assert custom.out_of_focus_poll_interval_s == 1.5
    fov = gui_fov_config_from_payload(None, {"override_settings": True,
        "out_of_focus_wait_s": 15, "out_of_focus_poll_interval_s": 0.5}, standard=custom)
    assert fov.navigator_config.out_of_focus_wait_s == 15
    assert fov.navigator_config.out_of_focus_poll_interval_s == 0.5
