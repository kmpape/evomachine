# =============================================================================
# strategy_YX.py: updated from the old `dev` branch to the `refactor` format.
#
# Summary of what changed (each change is also marked "CHANGED:" below).
# The original dev version is kept in vtf_workspace/strategy_YX_old_dev.py.bak.
#
#  1. Imports: `evomachine.evotypes` is now `evomachine.types`, and
#     `ConfigImageProcessor` is now `ImageProcessorConfig`. The DMD size no
#     longer depends on USE_DMD_SOCKET, and `FrameMetaDataFactory` is new.
#  2. Removed the module-level CAMERA_CONFIG / PROCESSOR_CONFIG. The GUI now
#     creates the strategy and passes it `cfg`.
#  3. Removed `path_to_save` and its folder creation. Images are now saved by
#     the acquisition manager's FileManager to the folder chosen in the GUI
#     (Acquisition panel -> "Choose Output Folder").
#  4. `self.field_of_views` is now `self.fovs` (dict[fov_id, Coordinate]).
#  5. `command_image(...)` now takes FrameMetaData objects instead of
#     channels/exposure_time/brightness/filter_wheel. All channels for one
#     FoV go in one IMAGE command; each channel is still saved as its own file.
#  6. New required method `register_automaton_commands()`. The automaton uses
#     it to check that the needed devices exist before the run starts.
#  7. The DMD pattern is only built when `do_project` is True, and the old
#     extra "* 255" is gone, because `get_one_array()` already returns 255s.
#  8. Type hints use built-in generics (list/dict) like the other strategies.
# =============================================================================
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from evomachine.commands import AutomatonCommand
# CHANGED: get_logger still comes from evomachine.config; the camera/processor
# config factories and USE_DMD_SOCKET imports were removed (see 1 and 2).
from evomachine.config import get_logger
# CHANGED: new import. Each image is now described by FrameMetaData (see 5).
from evomachine.frame import FrameMetaDataFactory
from evomachine.strategy import AbstractStrategy
# CHANGED: was `from evomachine.evotypes import LEDType, FilterWheelType`.
# AutomatonCommandType is new, for register_automaton_commands() (see 6).
from evomachine.types import AutomatonCommandType, FilterWheelType, LEDType

if TYPE_CHECKING:
    # CHANGED: was `ConfigImageProcessor` from evomachine.config.
    from evomachine.image_processing_config import ImageProcessorConfig


logger = get_logger(name=__name__)


# CHANGED: removed module-level CAMERA_CONFIG / PROCESSOR_CONFIG (see 2).


class YXROITestingStrategy(AbstractStrategy):
    """
    Image every FoV on several LED channels and, optionally, project green or
    red light onto FoV sections (green / dark / red, split by FoV ID).

    Parameters
    ----------
    cfg
        Image processor configuration used by command validation.

    Returns
    -------
    YXROITestingStrategy
        Multichannel imaging strategy with optional section-wise projection.
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        # CHANGED: removed `self.path_to_save` and os.makedirs (see 3).
        # Old target folder, for reference when choosing the output folder in
        # the GUI: /mnt/nvme1/data/ImageData/YX/<YYYY-mm-dd>_Scott_sRNA_exp1
        self.experiment_name: str = "Scott_spongeRNA_exp1"

        # Imaging properties (unchanged values)
        self.exposure_time: dict[LEDType, int] = {LEDType.LED_450_NM: 200,
                                                  LEDType.LED_565_NM: 200,
                                                  LEDType.LED_OVERHEAD_TIGER: 200}  # in ms
        self.imaging_channels: list[LEDType] = [LEDType.LED_450_NM,
                                                LEDType.LED_565_NM,
                                                # LEDType.LED_OVERHEAD_TIGER
                                                ]
        self.imaging_interval: float = 5 * 60  # in seconds
        self.imaging_brightness: dict[LEDType, int] = {LEDType.LED_450_NM: 29,
                                                       LEDType.LED_565_NM: 29,
                                                       LEDType.LED_OVERHEAD_TIGER: 7}  # in percentage
        self.filter_wheel: dict[LEDType, FilterWheelType] = {
            LEDType.LED_450_NM: FilterWheelType.FILTER_527nm,
            # LEDType.LED_450_NM: FilterWheelType.FILTER,
            LEDType.LED_565_NM: FilterWheelType.FILTER_592nm,
            LEDType.LED_OVERHEAD_TIGER: FilterWheelType.FILTER,
        }

        # Projection properties (unchanged values)
        self.do_project: bool = False  # Enable/disable projection
        self.one_FOV: bool = False  # just 1 FOV (not used, kept from dev)
        self.start_time_project: float | None = None
        self.proj_delay: float = 0 * 60  # seconds

        self.proj_channel_green: LEDType = LEDType.LED_515_NM  # 515 is green
        self.proj_channel_red: LEDType = LEDType.LED_645_NM  # 645 is red
        self.proj_time_green: float = 0.1  # in seconds
        self.proj_brightness_green: int = 15  # %
        self.proj_time_red: float = 0.2  # in seconds
        self.proj_brightness_red: int = 29  # %

        # CHANGED: the pattern is declared here and built in _initialise only
        # when do_project is True (see 7).
        self.project_image_basic: np.ndarray | None = None
        self.green_fov: dict = {}
        self.dark_fov: dict = {}
        self.red_fov: dict = {}
        self.other_fov: dict = {}

        # Debug settings
        self.debug: bool = False
        if self.debug:
            self.imaging_interval = 1 * 60  # in seconds
            self.proj_delay = 1 * 60

    def register_automaton_commands(self) -> set[AutomatonCommandType]:
        """
        Return every command type this strategy may emit.

        CHANGED: new required method (see 6). PROJECT is only registered when
        do_project is True, so an imaging-only run does not need a DMD.
        """
        commands = {
            AutomatonCommandType.MOVE,
            AutomatonCommandType.IMAGE,
            AutomatonCommandType.WAIT,
        }
        if self.do_project:
            commands.add(AutomatonCommandType.PROJECT)
        return commands

    @staticmethod
    def format_time(t: float | int | None) -> str:
        return "None" if t is None else time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(t))

    def _image_command(self, fov_id: int) -> AutomatonCommand:
        """
        Build one IMAGE command that images all imaging channels at one FoV.

        CHANGED: new helper (see 5). The old code sent one command_image per
        channel with channels/exposure_time/brightness/filter_wheel arguments.
        Now each channel is one FrameMetaData entry carrying the same settings,
        and all entries go in one command.
        """
        metadata = [
            FrameMetaDataFactory.default(
                leds={channel: self.imaging_brightness[channel]},
                filter_wheel=self.filter_wheel[channel],
                exposure=self.exposure_time[channel],
                fov_id=fov_id,
            )
            for channel in self.imaging_channels
        ]
        return self.command_factory.command_image(frame_metadata=metadata, segment=False, save=True)

    def _initialise(self) -> list[AutomatonCommand]:
        cmd_list: list[AutomatonCommand] = []

        # Projection delay
        current_time = time.time()
        self.start_time_project = current_time + self.proj_delay
        logger.info(f"Current time ({current_time}) is {self.format_time(current_time)}. "
                    f"Starting projections at {self.format_time(self.start_time_project)} ({self.start_time_project}).")

        # Projection image
        # CHANGED: only built when projecting, because self.dmd is None when no
        # DMD is connected. The old `* 255` was dropped: get_one_array() already
        # returns 255s, and multiplying a uint8 array by 255 again overflows
        # to 1s (see 7).
        if self.do_project:
            if self.dmd is None:
                raise RuntimeError("YXROITestingStrategy: do_project is True but no DMD is available.")
            project_image_basic_camera = self.dmd.get_one_array(img_size=self.dmd.width_height_CAM)
            self.project_image_basic = self.dmd.img_to_dmd_array(project_image_basic_camera)
            logger.info(f"Basic project image is shape: {self.project_image_basic.shape} "
                        f"and type: {self.project_image_basic.dtype}")

        # Set up FOV dictionaries
        # CHANGED: self.field_of_views -> self.fovs (see 4).
        fov_count = len(self.fovs)
        fov_sections = 3
        fov_sections_split = [1, 1, 1]  # relative size of sections [Green, Dark, Red]
        logger.info(f"FOV count is {fov_count}, will be split into {fov_sections} sections")
        self.green_fov = {}
        self.dark_fov = {}
        self.red_fov = {}
        self.other_fov = {}
        if fov_count >= fov_sections:
            number_of_FOVs_per_section = int(fov_count / fov_sections)  # middle section is dark, otherwise green and red
        else:
            number_of_FOVs_per_section = None
            logger.info(f"FOV count is {fov_count} which is below {fov_sections} (section number). "
                        f"Set start and end positions further apart")

        # sorting fields of view into Green, Dark and Red based on the FOV ID (key)
        for key, value in self.fovs.items():
            if number_of_FOVs_per_section is not None:
                green_end = number_of_FOVs_per_section * fov_sections_split[0]
                dark_end = number_of_FOVs_per_section * (fov_sections_split[0] + fov_sections_split[1])
                red_end = number_of_FOVs_per_section * sum(fov_sections_split)
                if int(key) < green_end:
                    self.green_fov[key] = value  # Green section
                elif int(key) < dark_end:
                    self.dark_fov[key] = value  # Dark section
                elif int(key) < red_end:
                    self.red_fov[key] = value  # Red section
                else:
                    logger.info(f"FOV ID {key} does not conform to sections. Placing in other")
                    self.other_fov[key] = value

        # logging feedback
        logger.info("FOV sectioning complete")
        logger.info(f"Green FOV count: {len(self.green_fov)}. Green FOV IDs {list(self.green_fov.keys())}")
        logger.info(f"Dark FOV count: {len(self.dark_fov)}. Dark FOV IDs {list(self.dark_fov.keys())}")
        logger.info(f"Red FOV count: {len(self.red_fov)}. Red FOV IDs {list(self.red_fov.keys())}")
        logger.info(f"Other FOV count: {len(self.other_fov)}. Other FOV IDs {list(self.other_fov.keys())}")

        # Initial image
        # CHANGED: loop over the FoV IDs in self.fovs instead of
        # range(len(self.field_of_views)), and use _image_command (see 4, 5).
        for fov_id in self.fovs:
            cmd_list.append(self.command_factory.command_move(fov_id=fov_id))
            cmd_list.append(self._image_command(fov_id=fov_id))

        # CHANGED: removed the commented-out ROI projection block from dev. It
        # used old APIs (pos_processors, imaging_channel) that no longer exist;
        # see strategy_dmd_project_by_roi.py for the new ROI projection format.
        return cmd_list

    def _callback(
            self,
            fov_id: int,
            data: list[AutomatonCommand],
            errors: list[Exception],
    ) -> list[AutomatonCommand]:
        """
        Callback function for the strategy. This function is called by the
        automaton when new data is available.

        Parameters
        ----------
        fov_id
            The id of the current field of view.
        data
            Commands returned with their data (for example, images).
        errors
            Errors raised while running the previous commands.

        Returns
        -------
        list[AutomatonCommand]
            List of commands to be executed at the next iteration.
        """
        # NOTE: like the dev version, errors are only logged and the run
        # continues. The example strategies in this folder raise instead
        # (`if errors: raise errors[0]`), which would stop the run.
        logger.info("At callback {}: FOV {} with data={} and errors = {}.".format(
            self.callback_counter,
            fov_id,
            '    \n'.join(str(d) for d in data),
            errors,
        ))

        cmd_list: list[AutomatonCommand] = []

        current_time = time.time()
        logger.info(f"current time is {current_time}. Self project time is {self.start_time_project}")
        # CHANGED: self.field_of_views -> self.fovs (see 4).
        for key in self.fovs:
            cmd_list.append(self.command_factory.command_move(fov_id=key))

            # Imaging
            # CHANGED: one IMAGE command for all channels (see 5).
            if current_time > self.start_time_project:
                cmd_list.append(self._image_command(fov_id=key))

            # Projection (logic unchanged from dev)
            if self.do_project:
                if current_time > self.start_time_project:
                    if key in self.green_fov:
                        project_channel = self.proj_channel_green
                        project_time = self.proj_time_green
                        project_brightness = self.proj_brightness_green
                        logger.info(f"FOV {key} will project green for {project_time} seconds "
                                    f"at {project_brightness} % brightness")
                    elif key in self.red_fov:
                        project_channel = self.proj_channel_red
                        project_time = self.proj_time_red
                        project_brightness = self.proj_brightness_red
                        logger.info(f"FOV {key} will project red for {project_time} seconds "
                                    f"at {project_brightness} % brightness")
                    else:
                        logger.info(f"FOV {key} is not part of red or green, so will not project")
                        continue
                else:
                    project_channel = self.proj_channel_red
                    project_time = self.proj_time_red
                    project_brightness = self.proj_brightness_red
                    logger.info(f"Proj start time not reached. FOV {key} will project red for {project_time} "
                                f"seconds at {project_brightness} % brightness")

                cmd_list.append(self.command_factory.command_project(
                    channel=project_channel,
                    image=self.project_image_basic,
                    duration=project_time,
                    brightness=project_brightness,
                ))
                logger.info(f"FOV {key} projection complete")
            else:
                logger.info("Projection turned off. No projection")

        # CHANGED: removed the commented-out UV projection block from dev (old
        # APIs, see the note in _initialise).

        cmd_list.append(self.command_factory.command_wait(
            duration=self.imaging_interval,
            set_live_mode=False,
        ))

        return cmd_list

    def finalise(self) -> list[AutomatonCommand]:
        logger.info("Finalising strategy and saving data.")

        return []
