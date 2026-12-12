"""Cached GUI state follows backend actions without extra hardware queries."""

from types import SimpleNamespace

import numpy as np
import pytest

from evomachine.acquisition import FrameAcquisitionManager
from evomachine.bindings.virtual.autofocus import VirtualAutofocus
from evomachine.bindings.virtual.dmd import VirtualDmd, VirtualDmdControl, VirtualDmdPeripheralController
from evomachine.bindings.virtual.leds import VirtualLedSource
from evomachine.bindings.virtual.peripheralcontroller import VirtualPeripheralController
from evomachine.gui.controller import EvoMachineGuiController
from evomachine.gui.facade import AutomatonGuiFacade
from evomachine.gui.image_payloads import array_from_preview_payload
from evomachine.gui.protocol import GuiCommandType, GuiRequest
from evomachine.peripherals.leds import LedManager
from evomachine.types import LEDType
from tests.gui.test_facade import FakeAutomaton


@pytest.fixture
def rig():
    automaton = FakeAutomaton()
    controller = VirtualPeripheralController()
    controller.initialise()
    source = VirtualLedSource(controller, [LEDType.LED_450_NM])
    source.initialise()
    leds = LedManager([source])
    dmd = VirtualDmd(
        VirtualDmdPeripheralController(VirtualDmdControl((8, 6), (8, 6))),
        width_height_DMD=(8, 6), width_height_CAM=(8, 6),
    )
    dmd.initialise()
    autofocus = VirtualAutofocus(controller)
    autofocus.initialise()
    automaton.focus_nav.autofocus = autofocus
    automaton.acq_mngr.led_manager = leds
    automaton.acq_mngr.dmd = dmd
    acquisition = FrameAcquisitionManager(
        camera=automaton.acq_mngr.camera, led_manager=leds, dmd=dmd,
        stage=automaton.focus_nav.stage,
    )

    def stop():
        automaton.automaton_stopped = True
        acquisition.stop()
        autofocus.unlock()

    automaton.stop = stop
    facade = AutomatonGuiFacade(automaton)
    return SimpleNamespace(automaton=automaton, controller=controller, source=source,
                           leds=leds, dmd=dmd, autofocus=autofocus, facade=facade)


def cached(rig):
    response = rig.facade.handle(GuiRequest(command=GuiCommandType.CONTROLLER_CACHED_STATUS))
    assert response.ok, response.error
    return response


@pytest.mark.parametrize("fail_stage", [False, True])
def test_stop_updates_leds_and_dmd_even_when_later_cleanup_fails(rig, monkeypatch, fail_stage):
    rig.source.set_led(LEDType.LED_450_NM, brightness=12)
    rig.autofocus.lock()
    before = cached(rig)
    assert before.payload["device_states"]["led_states"][0]["is_on"]
    assert before.payload["device_states"]["dmd"]["last_pattern"] == "full_dmd"
    gui = EvoMachineGuiController(start_worker=False)
    led_states, dmd_states = [], []
    gui.led_state_received.connect(led_states.append)
    gui.dmd_status_received.connect(dmd_states.append)
    gui._handle_response(before)

    if fail_stage:
        def fail():
            raise RuntimeError("stage unavailable")
        monkeypatch.setattr(rig.automaton.focus_nav.stage, "stop", fail)
    response = rig.facade.handle(GuiRequest(command=GuiCommandType.STOP))
    assert response.ok is not fail_stage
    after = cached(rig)
    gui._handle_response(after)
    assert not led_states[-1]["is_on"]
    assert dmd_states[-1]["last_pattern"] == "empty"
    assert not array_from_preview_payload(dmd_states[-1]["preview"]).any()
    # Stable state does not repeatedly rebuild the panel controls.
    gui._handle_response(cached(rig))
    assert len(led_states) == len(dmd_states) == 2


def test_cached_reads_never_probe_hardware_and_preserve_failed_led_state(rig, monkeypatch):
    rig.source.set_led(LEDType.LED_450_NM, brightness=12)
    rig.autofocus.lock()
    monkeypatch.setattr(rig.controller, "_check_is_alive", lambda: False)
    with pytest.raises(RuntimeError):
        rig.source.disable_led()
    monkeypatch.setattr(rig.controller, "_check_is_alive", lambda: pytest.fail("unexpected health probe"))
    monkeypatch.setattr(rig.autofocus, "_is_locked", lambda: pytest.fail("unexpected autofocus query"))
    states = cached(rig).payload["device_states"]
    assert states["led_states"][0]["is_on"]
    assert states["autofocus"]["is_locked"]
    assert not states["lifecycle"]["device_readiness"]["led:LED_450_NM"]


def test_dmd_selection_tracks_confirmed_display_instead_of_last_gui_request(rig):
    response = rig.facade.handle(GuiRequest(
        command=GuiCommandType.DMD_DISPLAY_PATTERN, payload={"pattern": "checkerboard", "warp": False},
    ))
    assert response.ok, response.error
    assert cached(rig).payload["device_states"]["dmd"]["last_pattern"] == "checkerboard"
    rig.dmd.display_none()
    assert cached(rig).payload["device_states"]["dmd"]["last_pattern"] == "empty"
    rig.dmd.display_full()
    assert cached(rig).payload["device_states"]["dmd"]["last_pattern"] == "full_dmd"
    image = np.zeros((8, 6), dtype=np.uint8)
    image[0, 0] = 255
    rig.dmd.display_image(image)
    assert cached(rig).payload["device_states"]["dmd"]["last_pattern"] is None


def test_cached_autofocus_lock_updates_after_successful_unlock(rig):
    rig.autofocus.lock()
    assert cached(rig).payload["device_states"]["autofocus"]["is_locked"]
    rig.autofocus.unlock()
    assert not cached(rig).payload["device_states"]["autofocus"]["is_locked"]
