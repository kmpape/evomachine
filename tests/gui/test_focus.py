"""Focused checks for manual isolation, strategy review and mode-specific forms."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from time import monotonic, sleep
from types import SimpleNamespace
import threading

import pytest

from evomachine.gui.facade import AutomatonGuiFacade
from evomachine.gui.focus import reference_payload
from evomachine.gui.protocol import GuiCommandType, GuiRequest
from evomachine.gui.request_map import gui_focus_navigator_config_from_payload
from evomachine.softwarefocus import (
    ReferenceFocusSelectionConfig,
)
from evomachine.types import FocusMode, FocusScoringType, FocusSelectionType
from tests import test_referencefocus as focus_fakes


@pytest.fixture
def setup():
    return focus_fakes.setup.__wrapped__()


@pytest.fixture
def facade(setup):
    navigator, reference, camera, _, _, _ = setup
    camera.image = SimpleNamespace(shape=(4, 3))
    automaton = SimpleNamespace(
        focus_nav=navigator,
        acq_mngr=reference.acquisition_manager,
        strategy_has_started=lambda: False,
        strategy_has_stopped=lambda: False,
        stopped=lambda: False,
        devices_is_initialised=lambda: True,
    )
    return AutomatonGuiFacade(automaton)


def _request(facade, command, **payload):
    response = facade.handle(GuiRequest(command=command, payload=payload))
    assert response.ok, response.error
    return response.payload


def test_manual_settings_do_not_change_strategy(facade):
    nav = facade.automaton.focus_nav
    manual = facade.gui_software_focus()
    assert manual is not nav.software_focus
    _request(
        facade,
        GuiCommandType.SOFTWARE_FOCUS_CONFIGURE,
        config={
            "selection_type": "MAXIMUM",
            "selection_config": {"rel_range": 20, "step_size": 5},
            "scoring_type": "LAPLACIAN_VAR",
            "scoring_config": {},
        },
    )
    assert nav.software_focus.default_config.selection[1].calibration_range == 40
    assert nav.software_focus.default_config.scoring[0] == FocusScoringType.SQUARED_GRAD_AVG
    settings = reference_payload(ReferenceFocusSelectionConfig())
    settings["calibration_range"] = 80
    _request(
        facade,
        GuiCommandType.SOFTWARE_FOCUS_CONFIGURE,
        config={"selection_type": "REFERENCE_PROFILE", "selection_config": settings},
    )
    assert nav.software_focus.default_config.selection[0] is FocusSelectionType.REFERENCE_PROFILE
    assert nav.software_focus.default_config.selection[1].calibration_range == 40
    defaults = _request(facade, GuiCommandType.FOCUS_DEFAULTS)["focus_defaults"]
    assert defaults["reference_profile"]["calibration_range"] == 40
    assert not defaults["reference_profile"]["share_reference_across_fovs"]


def test_manual_calibration_refit_and_test_leave_strategy_reference_untouched(facade, setup):
    nav, _, camera, stage, _, _ = setup
    manual = facade.focus_state.reference()
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="calibrate")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    assert manual.pending_reference is not None
    assert nav.software_focus.reference is None
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_EDIT, action="refit", smoothing=1)
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_EDIT, action="accept")
    camera.focus_z += 7.5
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="test")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    assert manual.last_result.focus_status.name == "IN_FOCUS"
    assert not manual.last_result.correction_applied
    assert stage.get_coordinates().z == 120.25
    assert nav.software_focus.reference is None


@pytest.mark.skipif(os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1", reason="Qt opt-in")
def test_generated_sampling_config_retains_reference_and_overlays_samples(facade, setup):
    from tests.gui.test_panels import _app, FakeController
    from evomachine.gui.panels.focus_settings import ReferenceSettingsDialog, SamplingEditor
    from evomachine.gui.panels.software_focus import SoftwareFocusPanel

    _app()
    manual = facade.focus_state.reference()
    manual.calibrate()
    original = manual.accept_reference()
    dialog = ReferenceSettingsDialog(reference_payload(manual.config))
    values = dialog.values()
    assert values["sparse_shift_step"] == values["recovery_shift_step"] == 0.1
    assert not values["share_reference_across_fovs"]
    dialog.editor.samples._widgets["share_reference_across_fovs"].setChecked(True)
    assert dialog.values()["share_reference_across_fovs"]
    dialog.editor.samples._widgets["share_reference_across_fovs"].setChecked(False)
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, config={
        "selection_type": "REFERENCE_PROFILE", "selection_config": values,
    })
    assert manual.reference is original  # Includes implicit metric defaults on round-trip.
    samples = dialog.editor.sparse_samples
    assert samples.mode.currentIndex() == 0 and len(samples.values()) == 9
    samples.form._widgets["dense"].setChecked(True)
    samples.form._widgets["central_step"].setValue(1)
    assert samples.values() == [-20, -15, -10, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 10, 15, 20]
    dialog.editor.searches["sparse"]._widgets["shift_min"].setValue(-19.5)
    assert dialog.values()["sparse_shift_min"] == -19.5
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, config={
        "selection_type": "REFERENCE_PROFILE", "selection_config": dialog.values(),
    })
    assert manual.reference is original
    custom = [-20, -10, -7, -5, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 20]
    editor = SamplingEditor(custom)
    assert editor.mode.currentIndex() == 1 and editor.values() == custom
    setup[2].focus_z += 2
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="test")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    payload = _request(facade, GuiCommandType.SOFTWARE_FOCUS_STATUS)["software_focus"]
    json.dumps(payload, allow_nan=False)
    panel = SoftwareFocusPanel(FakeController())
    panel.update_status(payload)
    latest = payload["result"]["attempts"][-1]
    crosses = panel.curves.reference.lines[-1]
    assert crosses.get_marker() == "x"
    assert list(crosses.get_xdata()) == pytest.approx(latest["aligned_offsets"])
    panel.curves.align_samples.setChecked(False)
    panel.curves.scale_samples.setChecked(False)
    assert list(panel.curves.reference.lines[-1].get_xdata()) == latest["offsets"]
    assert list(panel.curves.reference.lines[-1].get_ydata()) == latest["scores"]
    panel.close()
    dialog.close()


@pytest.mark.skipif(os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1", reason="Qt opt-in")
@pytest.mark.parametrize("failure", ["flat", "variation", "overlap", "recovery"])
def test_matching_diagnostics_show_attempts_and_reason(facade, setup, failure):
    from tests.gui.test_panels import _app, FakeController
    from evomachine.gui.panels.software_focus import SoftwareFocusPanel

    _app()
    manual = facade.focus_state.reference()
    if failure == "variation":
        manual.update_config(
            replace(manual.config, selection=(FocusSelectionType.REFERENCE_PROFILE, replace(
                manual.config.selection[1],
                sparse_min_relative_variation=10,
                recovery_min_relative_variation=10,
            )))
        )
    elif failure == "overlap":
        manual.update_config(replace(
            manual.config,
            selection=(FocusSelectionType.REFERENCE_PROFILE, replace(
                manual.config.selection[1], calibration_range=20,
            )),
        ))
    manual.calibrate()
    manual.accept_reference()
    selection = manual.config.selection[1]
    setup[2].flat_frames = (
        len(selection.sample_offsets) + len(selection.recovery_offsets)
        if failure == "flat"
        else len(selection.sample_offsets)
        if failure == "recovery"
        else 0
    )
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="test")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    payload = _request(facade, GuiCommandType.SOFTWARE_FOCUS_STATUS)["software_focus"]
    json.dumps(payload, allow_nan=False)
    assert len(payload["result"]["attempts"]) == 2
    assert not payload["result"]["correction_applied"]
    assert setup[3].get_coordinates().z == 120.25
    panel = SoftwareFocusPanel(FakeController())
    panel.update_status(payload)
    assert panel.curves.reference.lines[-1].get_marker() == "x"
    if failure == "recovery":
        assert payload["result"]["method"] == "recovery"
    else:
        assert payload["result"]["failure_reason"]
        if failure == "flat":
            assert "Correlation unavailable" in panel.curves.correlation.texts[0].get_text()
        elif failure == "overlap":
            assert "Only 1 usable shift candidates" in payload["result"]["failure_reason"]
            assert panel.curves.correlation.lines[0].get_marker() == "."
        else:
            assert panel.curves.correlation.lines
    panel.close()


def test_strategy_waits_for_current_review_acceptance(facade, setup):
    nav, reference, _, _, _, _ = setup
    nav._fov_states[0].coordinate.z = 120.25
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(nav.move, 0, stop_event=stop)
        try:
            deadline = monotonic() + 3
            while (
                facade.focus_state.review is None and not future.done() and monotonic() < deadline
            ):
                sleep(0.01)
            review = facade.focus_state.strategy_status()["review"]
            assert review is not None
            assert not future.done()
            response = facade.handle(
                GuiRequest(
                    command=GuiCommandType.STRATEGY_REFERENCE_DECIDE,
                    payload={"id": "stale", "accepted": True},
                )
            )
            assert not response.ok
            _request(
                facade, GuiCommandType.STRATEGY_REFERENCE_DECIDE, id=review["id"], accepted=True
            )
            assert not future.result(timeout=3).skipped
            assert nav.reference_for_fov(0).reference.focus_z == 120.25
            assert reference.reference is None
        finally:
            stop.set()


def test_strategy_scan_services_stop_between_planes(facade, setup):
    nav, reference, _, stage, _, _ = setup
    reference.calibrate()
    reference.accept_reference()
    stop = threading.Event()
    automaton = facade.automaton
    automaton._strategy_processing = True
    automaton._stop_event = stop
    automaton.gui_process_requests = stop.set
    stage.moves.clear()
    result = nav.move(1, stop_event=stop)
    assert result.skipped
    assert len(stage.moves) == 2  # XY arrival, one scan plane, then Stop is serviced.
    assert reference.last_result is None


def test_mode_payload_supports_inheritance_and_full_per_fov_overrides(facade, setup):
    from evomachine.gui.panels.strategy import FovSetupPanel

    config = FovSetupPanel._default_global_focus_config()
    config["focus_mode"] = "REFERENCE_PROFILE"
    config["reference_profile"] = reference_payload(setup[1].config)
    standard, fovs = gui_focus_navigator_config_from_payload(
        facade,
        {
            "focus_config": config,
            "fovs": [
                {
                    "fov_id": 1,
                    "focus_config": {"focus_mode": "STANDARD", "override_settings": False},
                }
            ],
        },
    )
    nav = setup[0]
    nav.update_config(standard)
    nav.update_fov_config(1, fovs[1])
    assert nav.effective_config(0).focus_mode == FocusMode.REFERENCE_PROFILE
    assert nav.effective_config(1).focus_mode == FocusMode.STANDARD
    assert nav.effective_config(1).use_autofocus


@pytest.mark.skipif(os.environ.get("EVOMACHINE_GUI_RUN_QT_TESTS") != "1", reason="Qt opt-in")
def test_mode_editor_retains_values_and_manual_status_does_not_rewrite_strategy():
    from tests.gui.test_panels import _app, FakeController
    from evomachine.gui.panels.focus_settings import FocusSettingsDialog
    from evomachine.gui.panels.strategy import FovSetupPanel

    _app()
    controller = FakeController()
    panel = FovSetupPanel(controller)
    original = dict(panel.global_focus_config["software_focus"])
    controller.software_focus_status_received.emit(
        {"config": {"selection_type": "MAXIMUM", "scoring_type": "STEEL"}}
    )
    assert panel.global_focus_config["software_focus"] == original
    dialog = FocusSettingsDialog("Focus", panel.global_focus_config)
    dialog.standard.navigation._widgets["max_refocus_trials"].setValue(3)
    dialog.mode.setCurrentIndex(dialog.mode.findData("REFERENCE_PROFILE"))
    assert dialog.pages.currentWidget() is dialog.reference
    values = dialog.values()
    assert values["focus_mode"] == "REFERENCE_PROFILE"
    assert values["max_refocus_trials"] == 3
    assert values["software_focus"]["scoring_type"] == "SQUARED_GRAD_AVG"
    dialog.mode.setCurrentIndex(dialog.mode.findData("STANDARD"))
    assert dialog.standard.navigation.values()["max_refocus_trials"] == 3
    panel._append_coordinate({"x": 1.25, "y": 2.5, "z": 120.25})
    assert panel._fov_payload()[0]["z"] == 120.25
    dialog.close()
    panel.close()


def test_manual_maximum_default_and_defaults_read_preserve_explicit_mode(facade):
    manual = facade.gui_software_focus()
    assert manual.config.selection[0] is FocusSelectionType.MAXIMUM
    _request(facade, GuiCommandType.FOCUS_DEFAULTS)
    assert manual.config.selection[0] is FocusSelectionType.MAXIMUM
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, config={
        "selection_type": "REFERENCE_PROFILE", "selection_config": {},
    })
    _request(facade, GuiCommandType.FOCUS_DEFAULTS)
    assert manual.config.selection[0] is FocusSelectionType.REFERENCE_PROFILE


def test_manual_imaging_round_trip_keeps_multiple_leds_and_frames(facade):
    frames = [
        {"exposure": 10.0, "filter_wheel": None,
         "leds": {"LED_450_NM": 12.5, "LED_515_NM": 20.0}},
        {"exposure": None, "filter_wheel": "FILTER_527nm", "leds": None},
    ]
    status = _request(facade, GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, config={
        "focus_frames": frames, "acquisition_settings": {"illuminate_dmd": False},
    })["software_focus"]
    assert status["config"]["focus_frames"] == frames
    assert not status["config"]["acquisition_settings"]["illuminate_dmd"]


def test_latest_focus_stack_is_on_demand_repeatable_and_replaced(facade, monkeypatch, tmp_path):
    import numpy as np
    from evomachine.gui.image_payloads import (
        IMAGE_TRANSPORT_DIR_ENV, stack_from_preview_payload,
    )

    monkeypatch.setenv(IMAGE_TRANSPORT_DIR_ENV, str(tmp_path))
    assert not _request(facade, GuiCommandType.SOFTWARE_FOCUS_STATUS)["software_focus"]["has_latest_stack"]
    facade.focus_state.reference()
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="calibrate")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    scan = facade.gui_software_focus().calibration_scan
    first = facade.focus_state.stack_snapshot()
    assert first.array is scan.display_stack
    assert _request(facade, GuiCommandType.SOFTWARE_FOCUS_STATUS)["software_focus"]["has_latest_stack"]
    paths = []
    for _ in range(2):
        frame = _request(facade, GuiCommandType.SOFTWARE_FOCUS_LATEST_STACK,
                         image_transport="temp_tiff")["frame"]
        paths.append(frame["stack_preview"]["path"])
        assert frame["z_positions"] == scan.z_coordinates.tolist()
        assert np.array_equal(stack_from_preview_payload(frame["stack_preview"]), first.array)
    assert paths[0] != paths[1]
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_CONFIGURE, config={
        "selection_type": "MAXIMUM", "selection_config": {"rel_range": 10, "step_size": 5},
    })
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN)
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    operation = facade.gui_operations.status("software_focus")
    assert operation["state"] == "completed", operation["error"]
    second = facade.focus_state.stack_snapshot()
    assert second is not first
    summary = operation["result"]["software_focus"]["last_result"]
    assert len(summary["scan"]["z"]) == len(second.z_coordinates)
    assert len(summary["scan"]["scores"]) == len(second.z_coordinates)
    assert "stack_preview" not in operation["result"]["software_focus"]
    # Cancellation without a completed scan retains the previous inspection data.
    monkeypatch.setattr(facade.gui_software_focus(), "run", lambda **_: SimpleNamespace(scans=()))
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN)
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    assert facade.focus_state.stack_snapshot() is second


def test_failed_calibration_fit_still_retains_completed_stack(facade, monkeypatch):
    focus = facade.focus_state.reference()

    def fail_fit(*_, **__):
        raise ValueError("Flat reference curve")

    monkeypatch.setattr(focus, "_fit_reference_profile", fail_fit)
    _request(facade, GuiCommandType.SOFTWARE_FOCUS_RUN, action="calibrate")
    assert facade.gui_operations.wait_for_completion("software_focus", 3)
    assert facade.gui_operations.status("software_focus")["state"] == "failed"
    assert facade.focus_state.stack_snapshot().array is focus.calibration_scan.display_stack
