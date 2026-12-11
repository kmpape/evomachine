from evomachine.gui.controller import EvoMachineGuiController
from evomachine.gui.protocol import GuiCommandType, GuiResponse


class RecordingClient:
    def __init__(self):
        self.requests = []
        self.closed = False

    def request_object(self, request):
        self.requests.append(request)
        return GuiResponse(request_id=request.request_id, ok=True)

    def close(self):
        self.closed = True


def test_generation_requests_and_errors_use_the_generation_channel() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    received, errors = [], []
    controller.strategy_generation_received.connect(received.append)
    controller.response_error.connect(errors.append)
    controller.generate_strategy("Image then finish")
    controller.cancel_strategy_generation()
    controller.refresh_strategy_generation()
    controller.set_generated_strategy("accepted-id")
    assert [request.command for request in client.requests] == [
        GuiCommandType.STRATEGY_GENERATE, GuiCommandType.STRATEGY_GENERATION_CANCEL,
        GuiCommandType.STRATEGY_GENERATION_STATUS,
        GuiCommandType.STRATEGY_SET,
    ]
    assert client.requests[3].payload == {"generation_id": "accepted-id"}
    failed_request = client.requests[0]
    controller._request_commands[failed_request.request_id] = failed_request.command
    controller._handle_request_failure(failed_request, "endpoint unavailable")
    assert received == [{"state": "failed", "error": "endpoint unavailable"}]
    assert not errors


def test_autostrat_configuration_request_contains_provider_without_persisting_it() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.configure_autostrat(
        api_key="session-key",
        provider="anthropic",
        model="claude-test",
        base_url=None,
        preset="custom",
    )

    request = client.requests[-1]
    assert request.command is GuiCommandType.AUTOSTRAT_CONFIGURE
    assert request.payload == {
        "api_key": "session-key",
        "provider": "anthropic",
        "model": "claude-test",
        "base_url": None,
        "preset": "custom",
    }


def test_request_errors_include_the_failed_command() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    contextual, generic = [], []
    controller.request_error.connect(lambda command, error: contextual.append((command, error)))
    controller.response_error.connect(generic.append)

    controller.refresh_stage()
    failed_request = client.requests[-1]
    controller._request_commands[failed_request.request_id] = failed_request.command
    controller._handle_request_failure(failed_request, "stage unavailable")

    assert contextual == [(GuiCommandType.STAGE_GET_COORDINATES, "stage unavailable")]
    assert generic == ["stage unavailable"]


def test_cached_controller_status_polling_avoids_duplicate_pending_requests() -> None:
    controller = EvoMachineGuiController(client=RecordingClient(), start_worker=False)
    # Exercise the asynchronous request path without creating a socket or thread.
    controller._worker = object()
    requests, statuses = [], []
    controller.request_ready.connect(requests.append)
    controller.controller_status_received.connect(statuses.append)

    controller.refresh_cached_controller_status()
    controller.refresh_cached_controller_status()
    assert [request.command for request in requests] == [GuiCommandType.CONTROLLER_CACHED_STATUS]
    status = {"controllers": [{"name": "ASI Tiger", "connected": False}], "cached": True}
    controller._handle_response(GuiResponse(request_id=requests[0].request_id, ok=True, payload=status))
    assert statuses == [status]
    controller.refresh_cached_controller_status()
    assert len(requests) == 2
    controller._handle_request_failure(requests[1], "endpoint unavailable")
    assert not controller._request_commands
    controller.refresh_cached_controller_status()
    assert len(requests) == 3


def test_gui_controller_sends_zero_stage_coordinates_request() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    controller.zero_stage_coordinates()
    assert client.requests[-1].command is GuiCommandType.STAGE_ZERO_COORDINATES
    assert client.requests[-1].payload == {}


def test_cached_lifecycle_does_not_consume_initialisation_result() -> None:
    controller = EvoMachineGuiController(client=RecordingClient(), start_worker=False)
    cameras = []
    controller.camera_status_received.connect(cameras.append)
    operation = {"kind": "initialisation", "operation_id": "initialisation-1", "state": "completed"}
    controller._handle_response(GuiResponse(
        request_id="cached", ok=True,
        payload={"cached": True, "device_states": {"lifecycle": {"initialisation": operation}}},
    ))
    assert controller._completed_initialisation_id is None
    controller._handle_response(GuiResponse(
        request_id="initialisation", ok=True,
        payload={"operation": {**operation, "result": {"camera": {"exposure": 150}}}},
    ))
    assert cameras == [{"exposure": 150}]


def test_gui_stage_moves_are_non_blocking_so_stop_can_be_processed() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.move_stage_absolute(1, 2, 3)
    controller.move_stage_relative(4, 5, 6)
    controller.move_stage_fov("RIGHT")
    controller.return_stage_to_origin()

    assert [request.command for request in client.requests] == [
        GuiCommandType.STAGE_MOVE_ABSOLUTE,
        GuiCommandType.STAGE_MOVE_RELATIVE,
        GuiCommandType.STAGE_MOVE_FOV,
        GuiCommandType.STAGE_RETURN_ORIGIN,
    ]
    assert all(request.payload["block"] is False for request in client.requests[:3])


def test_gui_controller_sends_autofocus_offset_reset_request() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.reset_autofocus_offset()

    assert client.requests[-1].command is GuiCommandType.AUTOFOCUS_RESET_OFFSET
    assert client.requests[-1].payload == {}


def test_gui_controller_uses_unified_software_focus_commands() -> None:
    """Unified run, edit, cancel, and status actions use one protocol family."""
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.run_software_focus("calibrate")
    controller.edit_software_focus("refit", smoothing=1.5)
    controller.cancel_software_focus()
    controller.refresh_software_focus_operation()

    assert [request.command for request in client.requests] == [
        GuiCommandType.SOFTWARE_FOCUS_RUN,
        GuiCommandType.SOFTWARE_FOCUS_EDIT,
        GuiCommandType.SOFTWARE_FOCUS_CANCEL,
        GuiCommandType.SOFTWARE_FOCUS_OPERATION_STATUS,
    ]
    assert client.requests[0].payload == {"action": "calibrate"}
    assert client.requests[1].payload == {"action": "refit", "smoothing": 1.5}


def test_gui_controller_dispatches_completed_stage_movement_coordinates() -> None:
    controller = EvoMachineGuiController(client=RecordingClient(), start_worker=False)
    received = []
    controller.stage_coordinates_received.connect(received.append)
    result = {
        "coordinate": {"x": 1, "y": 2, "z": 3, "channel_id": 0},
        "stage": {"is_initialised": True},
    }

    controller._handle_response(
        GuiResponse(
            request_id="stage-movement",
            ok=True,
            payload={
                "operation": {
                    "kind": "stage_movement",
                    "state": "completed",
                    "result": result,
                }
            },
        )
    )

    assert received == [result]


def test_gui_controller_dispatches_all_led_states_from_initialisation() -> None:
    controller = EvoMachineGuiController(client=RecordingClient(), start_worker=False)
    available, states = [], []
    controller.led_list_received.connect(available.append)
    controller.led_state_received.connect(states.append)
    led_states = [
        {"led": "LED_450_NM", "brightness": 10, "is_on": False, "stop_time": None},
        {"led": "LED_515_NM", "brightness": 20, "is_on": True, "stop_time": None},
    ]

    controller._handle_response(GuiResponse(
        request_id="initialise",
        ok=True,
        payload={
            "leds": ["LED_450_NM", "LED_515_NM"],
            "led_states": led_states,
        },
    ))

    assert available == [["LED_450_NM", "LED_515_NM"]]
    assert states == led_states


def test_gui_controller_sends_output_directory_request() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.set_acquisition_directory("/tmp/images")

    assert client.requests[-1].command is GuiCommandType.ACQUISITION_SET_DIRECTORY
    assert client.requests[-1].payload == {"directory": "/tmp/images"}

    controller.refresh_acquisition_files("/tmp/previous-images")
    assert client.requests[-1].command is GuiCommandType.ACQUISITION_LIST_FILES
    assert client.requests[-1].payload == {"directory": "/tmp/previous-images"}


def test_gui_controller_sends_and_dispatches_filename_pattern_configuration() -> None:
    """
    Check filename-pattern requests and authoritative configuration dispatch.

    Returns
    -------
    None
    """
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    received = []
    controller.output_configuration_received.connect(received.append)

    controller.set_acquisition_filename_pattern("{channel}_{frame_id:04d}")

    assert client.requests[-1].command is GuiCommandType.ACQUISITION_SET_FILENAME_PATTERN
    assert client.requests[-1].payload == {"filename_pattern": "{channel}_{frame_id:04d}"}

    controller._handle_response(GuiResponse(
        request_id="output-config",
        ok=True,
        payload={
            "acquisition_directory": "/tmp/images",
            "filename_pattern": "{channel}_{frame_id:04d}",
            "filename_pattern_fields": ["channel", "frame_id"],
        },
    ))

    assert received == [{
        "directory": "/tmp/images",
        "filename_pattern": "{channel}_{frame_id:04d}",
        "filename_pattern_fields": ["channel", "frame_id"],
    }]


def test_gui_controller_sends_and_dispatches_virtual_image_source() -> None:
    """
    Check virtual-source requests and authoritative status dispatch.

    Returns
    -------
    None
    """
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    received = []
    controller.virtual_image_source_received.connect(received.append)

    controller.refresh_virtual_image_source()
    controller.set_virtual_image_source("folder", "/tmp/source", "P0_*.tiff")

    assert client.requests[-2].command is GuiCommandType.VIRTUAL_IMAGE_SOURCE_STATUS
    assert client.requests[-1].command is GuiCommandType.VIRTUAL_IMAGE_SOURCE_SET
    assert client.requests[-1].payload == {
        "mode": "folder",
        "directory": "/tmp/source",
        "filename_glob": "P0_*.tiff",
    }

    payload = {
        "supported": True,
        "mode": "folder",
        "directory": "/tmp/source",
        "filename_glob": "P0_*.tiff",
        "usable_count": 2,
        "usable_files": ["/tmp/source/P0_1.tiff", "/tmp/source/P0_2.tiff"],
        "skipped_count": 0,
        "skipped_files": [],
        "next_filename": "/tmp/source/P0_1.tiff",
    }
    controller._handle_response(GuiResponse(
        request_id="virtual-source",
        ok=True,
        payload={"virtual_image_source": payload},
    ))

    assert received == [payload]


def test_gui_controller_requests_and_dispatches_incremental_logs() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    received = []
    controller.logs_received.connect(received.append)

    controller.refresh_logs(after_sequence=12)
    controller._handle_response(
        GuiResponse(
            request_id="logs",
            ok=True,
            payload={"logs": {"records": [], "latest_sequence": 12}},
        )
    )

    assert client.requests[-1].command is GuiCommandType.LOGS_RECENT
    assert client.requests[-1].payload == {"after_sequence": 12}
    assert received == [{"records": [], "latest_sequence": 12}]


def test_gui_controller_requests_shutdown_before_closing_connection() -> None:
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)

    controller.close()
    controller.close()

    assert [request.command for request in client.requests] == [GuiCommandType.SHUTDOWN]
    assert client.closed


def test_stack_poll_has_one_pending_request_and_consumes_result_once():
    controller = EvoMachineGuiController(client=RecordingClient(), start_worker=False)
    controller._worker = object()
    requests, frames = [], []
    controller.request_ready.connect(requests.append)
    controller.frame_received.connect(frames.append)
    controller.refresh_z_stack_operation()
    controller.refresh_z_stack_operation()
    assert len(requests) == 1
    payload = {"operation": {
        "kind": "z_stack_acquisition", "state": "completed", "operation_id": "stack-1",
        "result": {"frame": {"kind": "z_stack", "planes": 3}},
    }}
    controller._handle_response(GuiResponse(request_id=requests[0].request_id, ok=True, payload=payload))
    controller.refresh_z_stack_operation()
    assert len(requests) == 2
    controller._handle_response(GuiResponse(request_id=requests[1].request_id, ok=True, payload=payload))
    assert frames == [payload["operation"]["result"]["frame"]]
    payload["operation"]["operation_id"] = "stack-2"
    controller._handle_response(GuiResponse(request_id="next-stack", ok=True, payload=payload))
    assert len(frames) == 2


def test_latest_focus_stack_uses_preferred_image_transport():
    client = RecordingClient()
    controller = EvoMachineGuiController(client=client, start_worker=False)
    controller._image_transport = "socket_tiff"
    controller.show_latest_software_focus_stack()
    assert client.requests[-1].command is GuiCommandType.SOFTWARE_FOCUS_LATEST_STACK
    assert client.requests[-1].payload == {"image_transport": "socket_tiff"}
