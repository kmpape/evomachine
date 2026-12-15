"""Tests for frame acquisition coordination."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evomachine.acquisition import FrameAcquisitionManager, FrameAcquisitionSettings
from evomachine.frame import FrameMetaData
from evomachine.coordinates import Coordinate
from evomachine.peripherals.leds import LedState
from evomachine.types import LEDType, UNKNOWN_FOV_ID


class FakeCamera:
    """Camera fake that records exposure, normalisation, and frame calls."""

    def __init__(self, fail_on_frame: bool = False):
        """
        Initialise fake camera state.

        Parameters
        ----------
        fail_on_frame
            If True, get_frame raises RuntimeError.

        Returns
        -------
        None
        """
        self.fail_on_frame = fail_on_frame
        self.exposures: list[float | int] = []
        self.normalise_calls: list[bool] = []
        self.stop_count = 0
        self.live_mode_history: list[bool] = []

    def set_exposure(self, exposure_time: float | int) -> None:
        """
        Record requested exposure time.

        Parameters
        ----------
        exposure_time
            Exposure time in milliseconds.

        Returns
        -------
        None
        """
        self.exposures.append(exposure_time)

    def get_frame(self, normalise: bool = False) -> np.ndarray:
        """
        Return a deterministic test frame.

        Parameters
        ----------
        normalise
            Whether normalised data was requested.

        Returns
        -------
        np.ndarray
            Test image.
        """
        self.normalise_calls.append(normalise)
        if self.fail_on_frame:
            raise RuntimeError("capture failed")
        return np.ones((3, 4), dtype=np.float64 if normalise else np.uint16)

    def stop(self) -> None:
        """
        Record that camera stop was requested.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.stop_count += 1

    def enable_live_mode(self) -> None:
        """
        Record live-mode enable.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.live_mode_history.append(True)

    def disable_live_mode(self) -> None:
        """
        Record live-mode disable.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.live_mode_history.append(False)


class FakeLedManager:
    """LED manager fake that records set and disable commands."""

    def __init__(self):
        """
        Initialise fake LED state.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.commands: list[tuple[LEDType | None, float | int]] = []
        self.disable_count = 0
        self.stop_count = 0
        self.states = {
            LEDType.LED_450_NM: LedState(led_type=LEDType.LED_450_NM, brightness=12, is_on=True),
        }

    def get_available_leds(self) -> list[LEDType]:
        """
        Return available fake LEDs.

        Parameters
        ----------
        None

        Returns
        -------
        list[LEDType]
            Available LED types.
        """
        return list(self.states)

    def get_led_state(self, led_type: LEDType) -> LedState:
        """
        Return a copy of the fake LED state.

        Parameters
        ----------
        led_type
            LED to inspect.

        Returns
        -------
        LedState
            Copied LED state.
        """
        state = self.states[led_type]
        return LedState(led_type=state.led_type, brightness=state.brightness, is_on=state.is_on)

    def set_led(self, led_type: LEDType, brightness: float | int, duration: float | None = None) -> None:
        """
        Record a set LED command.

        Parameters
        ----------
        led_type
            LED to set.
        brightness
            Brightness to set.
        duration
            Accepted for API compatibility.

        Returns
        -------
        None
        """
        self.commands.append((led_type, brightness))
        self.states[led_type] = LedState(led_type=led_type, brightness=brightness, is_on=brightness > 0)

    def disable_led(self, led_type: LEDType | None = None) -> None:
        """
        Record a disable LED command.

        Parameters
        ----------
        led_type
            Optional LED to disable. If None, disable all.

        Returns
        -------
        None
        """
        self.disable_count += 1
        self.commands.append((led_type, 0))

    def stop(self) -> None:
        """
        Record that LED manager stop was requested.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.stop_count += 1


class FakeDmd:
    """DMD fake that records full, image, and blank display commands."""

    def __init__(self):
        """
        Initialise fake DMD command logs.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.full_count = 0
        self.none_count = 0
        self.stop_count = 0
        self.images: list[np.ndarray] = []

    def display_full(self) -> None:
        """
        Record full illumination.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.full_count += 1

    def display_image(self, img: np.ndarray) -> None:
        """
        Record image illumination.

        Parameters
        ----------
        img
            DMD image to display.

        Returns
        -------
        None
        """
        self.images.append(img.copy())

    def display_none(self) -> None:
        """
        Record blank illumination.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.none_count += 1

    def stop(self) -> None:
        """
        Record that DMD stop was requested.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.stop_count += 1


class FakeStage:
    """Stage fake that records stop calls for acquisition manager tests."""

    def __init__(self):
        """
        Initialise fake stage state.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.coordinate = Coordinate(0, 0, 0)
        self.stop_count = 0

    def get_coordinates(self, query_hardware: bool = True) -> Coordinate:
        """
        Return the fake stage coordinate.

        Parameters
        ----------
        query_hardware
            Accepted for API compatibility.

        Returns
        -------
        Coordinate
            Current fake stage coordinate.
        """
        return self.coordinate.copy()

    def move(self, target: Coordinate, block: bool = True) -> None:
        """
        Move the fake stage to a partial coordinate.

        Parameters
        ----------
        target
            Coordinate containing axes to update.
        block
            Accepted for API compatibility.

        Returns
        -------
        None
        """
        if target.x is not None:
            self.coordinate.x = target.x
        if target.y is not None:
            self.coordinate.y = target.y
        if target.z is not None:
            self.coordinate.z = target.z

    def stop(self) -> None:
        """
        Record that stage stop was requested.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.stop_count += 1


class FakeFileManager:
    """File manager fake that records saves and can raise."""

    def __init__(self, fail_on_save: bool = False):
        """
        Initialise fake save state.

        Parameters
        ----------
        fail_on_save
            If True, save_frame raises RuntimeError.

        Returns
        -------
        None
        """
        self.fail_on_save = fail_on_save
        self.saved: list[tuple[np.ndarray, FrameMetaData]] = []

    def save_frame(
            self,
            frame: np.ndarray,
            frame_metadata: FrameMetaData,
    ) -> Path:
        """
        Record a save request and return a fake path.

        Parameters
        ----------
        frame
            Image frame to save.
        frame_metadata
            Metadata to save with the frame.

        Returns
        -------
        Path
            Fake saved path.
        """
        if self.fail_on_save:
            raise RuntimeError("save failed")
        self.saved.append((frame.copy(), frame_metadata))
        return Path("/tmp/frame.tiff")


def _metadata(**updates) -> FrameMetaData:
    """
    Return simple frame metadata for acquisition tests.

    Parameters
    ----------
    **updates
        FrameMetaData fields to override.

    Returns
    -------
    FrameMetaData
        Valid frame metadata.
    """
    values = {
        "frame_id": 1,
        "leds": {LEDType.LED_450_NM: 22},
        "filter_wheel": None,
        "exposure": 50,
    }
    values.update(updates)
    return FrameMetaData(**values)


def _manager(
        camera: FakeCamera | None = None,
        led_manager: FakeLedManager | None = None,
        dmd: FakeDmd | None = None,
        file_manager: FakeFileManager | None = None,
        stage: FakeStage | None = None,
        default_settings: FrameAcquisitionSettings | None = None,
) -> FrameAcquisitionManager:
    """
    Return a FrameAcquisitionManager with fake dependencies.

    Parameters
    ----------
    camera
        Optional fake camera.
    led_manager
        Optional fake LED manager.
    dmd
        Optional fake DMD.
    file_manager
        Optional fake file manager.
    stage
        Optional fake stage.
    default_settings
        Optional default acquisition settings.

    Returns
    -------
    FrameAcquisitionManager
        Manager configured with fakes.
    """
    return FrameAcquisitionManager(
        camera=FakeCamera() if camera is None else camera,
        led_manager=FakeLedManager() if led_manager is None else led_manager,
        dmd=FakeDmd() if dmd is None else dmd,
        file_manager=file_manager,
        stage=stage,
        default_settings=default_settings,
    )


def test_take_frame_uses_constructor_default_settings() -> None:
    """
    Check default manager settings are used when no per-call settings are supplied.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    dmd = FakeDmd()
    manager = _manager(
        camera=camera,
        dmd=dmd,
        default_settings=FrameAcquisitionSettings(normalise=True, illuminate_dmd=False, restore_leds_after=False),
    )

    frame = manager.take_frame(_metadata())

    assert frame.array.shape == (1, 3, 4)
    assert frame.fov_id == UNKNOWN_FOV_ID
    assert camera.normalise_calls == [True]
    assert dmd.full_count == 0


def test_capture_timestamp_precedes_saving(monkeypatch) -> None:
    from evomachine import acquisition
    clock = [10.0]
    monkeypatch.setattr(acquisition.time, "monotonic", lambda: clock[0])
    file_manager = FakeFileManager()
    save = file_manager.save_frame

    def delayed_save(frame, frame_metadata):
        clock[0] = 30.0
        return save(frame, frame_metadata)

    file_manager.save_frame = delayed_save
    manager = _manager(file_manager=file_manager)
    frame = manager.take_frame(_metadata(), settings=FrameAcquisitionSettings(save=True))
    assert frame.frame_metadata[0].acquisition_monotonic == 10.0
    assert clock[0] == 30.0


def test_per_call_settings_replace_defaults_for_one_call() -> None:
    """
    Check per-call settings replace defaults without changing later calls.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    dmd = FakeDmd()
    manager = _manager(
        camera=camera,
        dmd=dmd,
        default_settings=FrameAcquisitionSettings(normalise=True, illuminate_dmd=False, restore_leds_after=False),
    )

    manager.take_frame(
        _metadata(frame_id=1),
        settings=FrameAcquisitionSettings(normalise=False, illuminate_dmd=True, restore_leds_after=False),
    )
    manager.take_frame(_metadata(frame_id=2))

    assert camera.normalise_calls == [False, True]
    assert dmd.full_count == 1


def test_update_settings_changes_later_defaults() -> None:
    """
    Check update_settings modifies manager defaults for subsequent calls.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    dmd = FakeDmd()
    manager = _manager(camera=camera, dmd=dmd)

    manager.update_settings(normalise=True, clear_dmd_after=True, restore_leds_after=False)
    manager.take_frame(_metadata())

    assert camera.normalise_calls == [True]
    assert dmd.full_count == 1
    assert dmd.none_count == 1

    manager.update_settings(FrameAcquisitionSettings(illuminate_dmd=False, restore_leds_after=False))
    manager.take_frame(_metadata(frame_id=2))

    assert camera.normalise_calls == [True, False]
    assert dmd.full_count == 1


def test_set_camera_live_mode_delegates_to_camera() -> None:
    """
    Check live-mode requests are routed through the acquisition manager.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    manager = _manager(camera=camera)

    manager.set_camera_live_mode(status=True)
    manager.set_camera_live_mode(status=False)

    assert camera.live_mode_history == [True, False]


def test_set_camera_live_mode_validates_status() -> None:
    """
    Check live-mode status must be a boolean.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    manager = _manager()

    with pytest.raises(TypeError, match="status must be bool"):
        manager.set_camera_live_mode(status=1)


def test_take_frame_uses_frame_metadata_dmd_pattern() -> None:
    """
    Check DMD pattern is taken from frame metadata.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    pattern = np.arange(6, dtype=np.uint8).reshape(2, 3)
    dmd = FakeDmd()
    manager = _manager(dmd=dmd, default_settings=FrameAcquisitionSettings(restore_leds_after=False))

    manager.take_frame(_metadata(dmd_pattern=pattern))

    assert dmd.full_count == 0
    assert len(dmd.images) == 1
    assert np.array_equal(dmd.images[0], pattern)


def test_take_frame_sets_frame_fov_id_from_metadata() -> None:
    """
    Check acquired Frames inherit their FoV ID from metadata.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    manager = _manager(default_settings=FrameAcquisitionSettings(restore_leds_after=False))

    frame = manager.take_frame(_metadata(fov_id=7))

    assert frame.fov_id == 7


def test_take_frame_rejects_mixed_fov_metadata_before_hardware_actions() -> None:
    """
    Check mixed-FoV acquisitions fail before peripherals are actuated.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    led_manager = FakeLedManager()
    dmd = FakeDmd()
    manager = _manager(camera=camera, led_manager=led_manager, dmd=dmd)

    with pytest.raises(ValueError, match="same fov_id"):
        manager.take_frame([
            _metadata(frame_id=1, fov_id=7),
            _metadata(frame_id=2, fov_id=8),
        ])

    assert camera.normalise_calls == []
    assert led_manager.commands == []
    assert dmd.full_count == 0
    assert dmd.images == []


def test_take_z_stack_returns_one_fov_owned_frame() -> None:
    """
    Check Z-stack acquisition returns one Frame owned by the metadata FoV.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    stage = FakeStage()
    manager = _manager(
        stage=stage,
        default_settings=FrameAcquisitionSettings(illuminate_dmd=False, restore_leds_after=False),
    )

    frame = manager.take_z_stack(
        frame_metadata=_metadata(fov_id=7),
        z_coordinates=[Coordinate(None, None, 1), Coordinate(None, None, 2)],
    )

    assert frame.fov_id == 7
    assert frame.array.shape == (2, 3, 4)
    assert [metadata.fov_id for metadata in frame.frame_metadata] == [7, 7]
    assert stage.coordinate.z == 0


def test_cleanup_runs_when_capture_raises() -> None:
    """
    Check cleanup runs when camera capture raises.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    dmd = FakeDmd()
    leds = FakeLedManager()
    manager = _manager(
        camera=FakeCamera(fail_on_frame=True),
        led_manager=leds,
        dmd=dmd,
        default_settings=FrameAcquisitionSettings(clear_dmd_after=True, disable_leds_after=True),
    )

    with pytest.raises(RuntimeError, match="capture failed"):
        manager.take_frame(_metadata())

    assert dmd.full_count == 1
    assert dmd.none_count == 1
    assert leds.disable_count == 1


def test_cleanup_runs_when_save_raises() -> None:
    """
    Check cleanup runs when saving raises.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    dmd = FakeDmd()
    leds = FakeLedManager()
    manager = _manager(
        led_manager=leds,
        dmd=dmd,
        file_manager=FakeFileManager(fail_on_save=True),
        default_settings=FrameAcquisitionSettings(save=True, clear_dmd_after=True, disable_leds_after=True),
    )

    with pytest.raises(RuntimeError, match="save failed"):
        manager.take_frame(_metadata())

    assert dmd.full_count == 1
    assert dmd.none_count == 1
    assert leds.disable_count == 1


def test_stop_calls_camera_and_stage_stop_directly() -> None:
    """
    Check acquisition stop uses the required peripheral stop API.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    camera = FakeCamera()
    leds = FakeLedManager()
    dmd = FakeDmd()
    stage = FakeStage()
    manager = _manager(camera=camera, led_manager=leds, dmd=dmd, stage=stage)

    manager.stop()

    assert leds.disable_count == 1
    assert dmd.none_count == 1
    assert camera.stop_count == 1
    assert stage.stop_count == 1


def test_stop_attempts_remaining_devices_after_one_failure(monkeypatch) -> None:
    camera = FakeCamera()
    leds = FakeLedManager()
    dmd = FakeDmd()
    stage = FakeStage()
    manager = _manager(camera=camera, led_manager=leds, dmd=dmd, stage=stage)

    def fail_disable(led_type=None):
        leds.disable_count += 1
        raise RuntimeError("LED disable failed")

    monkeypatch.setattr(leds, "disable_led", fail_disable)

    with pytest.raises(RuntimeError, match="LED disable failed"):
        manager.stop()

    assert leds.disable_count == 1
    assert dmd.none_count == 1
    assert camera.stop_count == 1
    assert stage.stop_count == 1


<<<<<<< HEAD
def test_acquisition_uses_ready_led_source_when_another_source_failed():
    from evomachine.bindings.virtual.peripheralcontroller import VirtualPeripheralController
    from evomachine.peripherals.leds import LedConfig, LedFactory, LedManager
    from evomachine.bindings.binding_types import BindingType
    good, bad = VirtualPeripheralController(), VirtualPeripheralController()
    good.initialise()
    source = LedFactory.create(LedConfig(binding=BindingType.VIRTUAL,
                               available_leds=[LEDType.LED_450_NM]), peripheral_controllers=good)
    blocked = LedFactory.create(LedConfig(binding=BindingType.VIRTUAL,
                                available_leds=[LEDType.LED_515_NM]), peripheral_controllers=bad)
    source.initialise()
    manager = FrameAcquisitionManager(camera=FakeCamera(), led_manager=LedManager([source, blocked]))
    metadata = _metadata(leds={LEDType.LED_450_NM: 20}, filter_wheel=None)
    frame = manager.take_frame(metadata)
    assert frame.array is not None
    with pytest.raises(RuntimeError, match="not initialised"):
        manager.take_frame(_metadata(leds={LEDType.LED_515_NM: 20}, filter_wheel=None))


def test_capture_uses_fresh_xyz_after_imaging_setup_and_saves_tiff(tmp_path, monkeypatch):
    from evomachine.filemanager import FileManager, FileNameConfig

    camera = FakeCamera()
    stage = FakeStage()
    file_manager = FileManager(FileNameConfig(directory=tmp_path))
    manager = _manager(camera=camera, stage=stage, file_manager=file_manager)
    measurements = iter([Coordinate(1.2, 3.4, 56.7), Coordinate(8.9, 10.1, 12.3)])
    last_measurement = []

    def read_coordinates(query_hardware=True):
        assert query_hardware is True
        assert camera.exposures[-1] == 50
        assert len(camera.normalise_calls) == len(last_measurement)
        last_measurement.append(next(measurements))
        return last_measurement[-1]

    monkeypatch.setattr(stage, "get_coordinates", read_coordinates)
    for frame_id in [1, 2]:
        metadata = _metadata(frame_id=frame_id, fov_id=7, coordinate=Coordinate(100, 200, None))
        frame = manager.take_frame(metadata, settings=FrameAcquisitionSettings(save=True))
        expected = last_measurement[-1].copy()
        assert frame.frame_metadata[0].coordinate == expected
        saved = file_manager.load_tiff_metadata(frame.saved_paths[0])
        assert saved["FrameMetaData"]["coordinate"] == expected.to_dict()
        assert saved["FrameMetaData"]["fov_id"] == 7
        last_measurement[-1].z = -999
        assert metadata.coordinate == expected


@pytest.mark.parametrize("coordinate", [None, Coordinate(1, 2, 3)])
def test_capture_without_stage_preserves_caller_coordinate(coordinate):
    frame = _manager().take_frame(_metadata(coordinate=coordinate))
    assert frame.frame_metadata[0].coordinate == coordinate


def test_coordinate_read_failure_aborts_capture_and_cleans_up(monkeypatch):
    stage = FakeStage()
    camera = FakeCamera()
    leds = FakeLedManager()
    manager = _manager(camera=camera, stage=stage, led_manager=leds,
                       default_settings=FrameAcquisitionSettings(disable_leds_after=True))

    def fail_read(query_hardware=True):
        raise RuntimeError("position unavailable")

    monkeypatch.setattr(stage, "get_coordinates", fail_read)
    with pytest.raises(RuntimeError, match="position unavailable"):
        manager.take_frame(_metadata())
    assert camera.normalise_calls == []
    assert leds.disable_count == 1
=======
def _saving_z_stack_manager(tmp_path: Path, stage: FakeStage) -> FrameAcquisitionManager:
    from evomachine.filemanager import FileManager, FileNameConfig

    return _manager(
        stage=stage,
        file_manager=FileManager(FileNameConfig(
            directory=tmp_path,
            filename_pattern="{file_id}_{light}_FOV{fov_id}_Z{z_range}_{datetime}",
        )),
        default_settings=FrameAcquisitionSettings(illuminate_dmd=False, restore_leds_after=False),
    )


def test_saved_z_stack_is_one_file_shared_by_every_plane(tmp_path: Path) -> None:
    """Check take_z_stack(save=True) writes one stack file instead of one file per plane."""
    from evomachine.filemanager import FileManager

    stage = FakeStage()
    stage.coordinate = Coordinate(0, 0, 10)
    manager = _saving_z_stack_manager(tmp_path, stage)

    frame = manager.take_z_stack(
        frame_metadata=_metadata(fov_id=2),
        z_coordinates=[Coordinate(None, None, z) for z in (10, 11, 9)],
        settings=FrameAcquisitionSettings(save=True, illuminate_dmd=False),
    )

    import re

    files = sorted(tmp_path.glob("*.tiff"))
    assert len(files) == 1
    assert re.fullmatch(r"000001_450NM_FOV2_Z-1,1,1_\d{6}_\d{6}\.tiff", files[0].name)
    assert frame.saved_paths == [files[0]] * 3
    assert frame.array.shape == (3, 3, 4)  # returned frame keeps acquisition order
    image, metadata = FileManager.load_frame(files[0])
    assert image.shape == (3, 3, 4)
    assert metadata["ZStack"]["z_positions"] == [9.0, 10.0, 11.0]
    assert metadata["ZStack"]["complete"] is True
    assert stage.coordinate.z == 10


def test_saved_multichannel_z_stack_writes_one_file_per_channel(tmp_path: Path) -> None:
    stage = FakeStage()
    manager = _saving_z_stack_manager(tmp_path, stage)

    frame = manager.take_z_stack(
        frame_metadata=[_metadata(fov_id=1), _metadata(fov_id=1, leds={LEDType.LED_565_NM: 10})],
        z_coordinates=[Coordinate(None, None, z) for z in (0, 1)],
        settings=FrameAcquisitionSettings(save=True, illuminate_dmd=False),
    )

    names = sorted(path.name for path in tmp_path.glob("*.tiff"))
    assert [name.split("_")[:2] for name in names] == [["000001", "450NM"], ["000002", "565NM"]]
    assert [path.name.split("_")[1] for path in frame.saved_paths] == ["450NM", "565NM"] * 2


def test_stopped_z_stack_still_saves_acquired_planes(tmp_path: Path) -> None:
    import threading

    stage = FakeStage()
    manager = _saving_z_stack_manager(tmp_path, stage)
    stop_event = threading.Event()
    planes_done = []

    def stop_after_two() -> None:
        planes_done.append(1)
        if len(planes_done) == 2:
            stop_event.set()

    frame = manager.take_z_stack(
        frame_metadata=_metadata(fov_id=0),
        z_coordinates=[Coordinate(None, None, z) for z in (0, 1, 2, 3)],
        settings=FrameAcquisitionSettings(save=True, illuminate_dmd=False),
        stop_event=stop_event,
        step_callback=stop_after_two,
    )

    from evomachine.filemanager import FileManager

    (path,) = tmp_path.glob("*.tiff")
    assert frame.array.shape[0] == 2 and frame.saved_paths == [path, path]
    stack = FileManager.load_tiff_metadata(path)["ZStack"]
    assert stack["n_planes"] == 2 and stack["expected_planes"] == 4 and stack["complete"] is False


def test_saving_z_stack_without_file_manager_fails_before_moving() -> None:
    stage = FakeStage()
    manager = _manager(stage=stage)
    with pytest.raises(RuntimeError, match="no file manager"):
        manager.take_z_stack(
            frame_metadata=_metadata(),
            z_coordinates=[Coordinate(None, None, 5)],
            settings=FrameAcquisitionSettings(save=True),
        )
    assert stage.coordinate.z == 0
>>>>>>> origin/refactor
