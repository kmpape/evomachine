# =============================================================================
# strategy_AD_charge.py: updated from the old `dev` format to the `refactor`
# format. Class names, imaging settings and run behaviour are unchanged.
#
# Summary of what changed (also marked "CHANGED:" below):
#
#  1. Imports: `evomachine.evotypes` is now `evomachine.types`, and
#     `ConfigImageProcessor` is now `ImageProcessorConfig`. The unused DMD,
#     pickle, threading and numpy imports were removed.
#  2. Removed the module-level CAMERA_CONFIG / PROCESSOR_CONFIG. The GUI now
#     creates the strategy and passes it `cfg`.
#  3. Removed `path_to_save` and its folder creation. Images are now saved to
#     the folder chosen in the GUI (Acquisition panel -> "Choose Output
#     Folder"). The old folder name of each class is kept in its docstring.
#  4. `self.field_of_views` is now `self.fovs` (dict[fov_id, Coordinate]).
#     The loops go over its FoV IDs instead of range(len(...)).
#  5. `command_image(...)` now takes FrameMetaData objects instead of
#     channels/exposure_time/brightness/filter_wheel. All settings for one FoV
#     go in one IMAGE command, in the same order as before; each one is still
#     saved as its own file.
#  6. The imaging settings are a typed `ImagingConfig` instead of a dict. It
#     is a NamedTuple, not a dataclass, because the GUI loads strategy files
#     without registering them in sys.modules, which @dataclass needs.
#  7. The seven classes were copies of the same code, so they now share one
#     base class, `_MultiConfigImagingStrategy`. Each class only sets its own
#     settings.
#  8. New required method `register_automaton_commands()`. The automaton uses
#     it to check that the needed devices exist before the run starts.
#  9. `command_z_stack(...)` now takes one FrameMetaData plus an explicit
#     `relative_range` and `step_size` (see SimpleImagingAgrimazstack).
# 10. `callback_counter` is now kept by AbstractStrategy, so the classes no
#     longer set or reset it themselves.
# =============================================================================
from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, NamedTuple

from evomachine.commands import AutomatonCommand
from evomachine.config import get_logger
# CHANGED: new import. Each image is now described by FrameMetaData (see 5).
from evomachine.frame import FrameMetaDataFactory
from evomachine.strategy import AbstractStrategy
# CHANGED: was `from evomachine.evotypes import LEDType, FilterWheelType` (see 1).
from evomachine.types import AutomatonCommandType, FilterWheelType, LEDType

if TYPE_CHECKING:
    # CHANGED: was `ConfigImageProcessor` from evomachine.config (see 1).
    from evomachine.frame import FrameMetaData
    from evomachine.image_processing_config import ImageProcessorConfig


logger = get_logger(name=__name__)


# CHANGED: removed module-level CAMERA_CONFIG / PROCESSOR_CONFIG (see 2).


class ImagingConfig(NamedTuple):
    """
    Settings for one image taken at each FoV.

    CHANGED: replaces the old {"channel", "exposure", "brightness", "filter"}
    dicts (see 6). The list order is the imaging order, and the same LED may
    appear more than once (for example 515 nm with two exposures).
    """

    channel: LEDType
    exposure_ms: int
    brightness: int  # in percent
    filter_wheel: FilterWheelType


class _MultiConfigImagingStrategy(AbstractStrategy):
    """
    Shared code for the strategies in this file (see 7).

    Every pass moves to each FoV and takes one image per ImagingConfig there.
    The callback returns one pass followed by a wait of `imaging_interval`
    seconds. Errors are logged and the run continues, as in the old code.

    This class is abstract (see `default_imaging_configs`), so the GUI does
    not list it as a strategy.
    """

    # When True, the first pass is taken in _initialise. When False the first
    # pass is taken in the first callback (as the old SimpleImaging class did).
    image_on_initialise: bool = True

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        # CHANGED: removed `self.path_to_save`, os.makedirs and
        # `self.callback_counter` (see 3, 10).
        self.imaging_configs: list[ImagingConfig] = self.default_imaging_configs()
        self.imaging_interval: float = 3 * 60  # in seconds

        # Z-stack after each image (only SimpleImagingAgrimazstack uses it).
        self.do_z_stack: bool = False
        self.z_stack_relative_range: float = 50  # stage units, see SimpleImagingAgrimazstack
        self.z_stack_step_size: float = 5  # stage units, see SimpleImagingAgrimazstack

    @abstractmethod
    def default_imaging_configs(self) -> list[ImagingConfig]:
        """Return this strategy's imaging settings, in imaging order."""

    def register_automaton_commands(self) -> set[AutomatonCommandType]:
        """
        Return every command type this strategy may emit.

        CHANGED: new required method (see 8). Z_STACK is only registered when
        do_z_stack is True.
        """
        commands = {
            AutomatonCommandType.MOVE,
            AutomatonCommandType.IMAGE,
            AutomatonCommandType.WAIT,
        }
        if self.do_z_stack:
            commands.add(AutomatonCommandType.Z_STACK)
        return commands

    def _frame_metadata(self, config: ImagingConfig, fov_id: int) -> FrameMetaData:
        """Build the FrameMetaData for one ImagingConfig at one FoV (see 5)."""
        return FrameMetaDataFactory.default(
            leds={config.channel: config.brightness},
            filter_wheel=config.filter_wheel,
            exposure=config.exposure_ms,
            fov_id=fov_id,
        )

    def _fov_commands(self, fov_id: int) -> list[AutomatonCommand]:
        """
        Build the commands for one FoV: move, then image every config.

        CHANGED: the old code sent one command_image per config. Without
        z-stacks they now go in one IMAGE command, in the same order (see 5).
        With z-stacks each config keeps its own IMAGE command, followed by its
        Z_STACK command, as before.
        """
        commands: list[AutomatonCommand] = [self.command_factory.command_move(fov_id=fov_id)]
        if not self.do_z_stack:
            metadata = [self._frame_metadata(config=config, fov_id=fov_id) for config in self.imaging_configs]
            commands.append(self.command_factory.command_image(frame_metadata=metadata, segment=False, save=True))
            return commands

        for config in self.imaging_configs:
            commands.append(self.command_factory.command_image(
                frame_metadata=self._frame_metadata(config=config, fov_id=fov_id),
                segment=False,
                save=True,
            ))
            # CHANGED: new command_z_stack signature (see 9).
            commands.append(self.command_factory.command_z_stack(
                frame_metadata=self._frame_metadata(config=config, fov_id=fov_id),
                relative_range=self.z_stack_relative_range,
                step_size=self.z_stack_step_size,
                save=True,
            ))
        return commands

    def _pass_commands(self) -> list[AutomatonCommand]:
        """Build one pass over every FoV."""
        commands: list[AutomatonCommand] = []
        # CHANGED: self.field_of_views -> self.fovs (see 4).
        for fov_id in self.fovs:
            commands.extend(self._fov_commands(fov_id=fov_id))
        return commands

    def _initialise(self) -> list[AutomatonCommand]:
        """
        Initialise the strategy and, unless image_on_initialise is False,
        return the first pass.
        """
        logger.info(
            f"Initialising {type(self).__name__}: {len(self.fovs)} FoVs, "
            f"imaging_interval={self.imaging_interval} s, configs={self.imaging_configs}."
        )
        if not self.image_on_initialise:
            return []
        return self._pass_commands()

    def _callback(
            self,
            fov_id: int,
            data: list[AutomatonCommand],
            errors: list[Exception],
    ) -> list[AutomatonCommand]:
        """
        Return one more pass followed by a wait of imaging_interval seconds.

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
        # NOTE: as in the old code, errors are only logged and the run continues.
        logger.info("At callback {}: FOV {} with data={} and errors = {}.".format(
            self.callback_counter,
            fov_id,
            '    \n'.join(str(d) for d in data),
            errors,
        ))

        commands = self._pass_commands()
        commands.append(self.command_factory.command_wait(
            duration=self.imaging_interval,
            set_live_mode=False,
        ))
        return commands

    def finalise(self) -> list[AutomatonCommand]:
        """Return no final commands."""
        logger.info("Finalising strategy and saving data.")
        return []


class SimpleImaging(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm every 3 minutes. The first images are taken at
    the first callback, not at initialisation.

    Old output folder: /mnt/nvme1/data/ImageData/<YYYY-mm-dd>
    """

    image_on_initialise = False

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 3 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
        ]


class SimpleImagingLEDs(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm, overhead and overhead Tiger LEDs every 3 minutes.

    Old output folder:
    /mnt/nvme1/data/ImageData/BSWT175_pseva_M9_PBS_PBSFITCPLL_PBS_growth<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 3 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=500, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=5, brightness=10,
                          filter_wheel=FilterWheelType.FILTER),
        ]


class SimpleImagingAgrimaCharge(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm, overhead, overhead Tiger and 515 nm every minute.

    Old output folder:
    /mnt/nvme1/data/ImageData/BSWT175_pseva_M9_PBS_PBS2ugmlFITCPLLsoftwarefocus_steel2<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 1 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=100, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=25, brightness=10,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_515_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_527nm),
        ]


class SimpleImagingAgrimagrow(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm and overhead LED every minute.

    Old output folder:
    /mnt/nvme1/data/ImageData/AD_bs_ko_4ugnisin_growth2_177_ALLINLETS<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 1 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=200, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            # ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=10, brightness=10,
            #               filter_wheel=FilterWheelType.FILTER),
        ]
        

class SimpleImagingDanielgrow(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm and overhead LED every minute.

    Old output folder:
    /mnt/nvme1/data/ImageData/AD_bs_ko_4ugnisin_growth2_177_ALLINLETS<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 3 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_450_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_527nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=200, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            # ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=10, brightness=10,
            #               filter_wheel=FilterWheelType.FILTER),
        ]


class SimpleImagingAgrimatry(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm, overhead and overhead Tiger LEDs every minute.

    Old output folder:
    /mnt/nvme1/data/ImageData/BSko_300_pseva_ch1ch2recirc_valveloading_fluidics_M9_1ugmlnisin2<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 1 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=200, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=10, brightness=10,
                          filter_wheel=FilterWheelType.FILTER),
        ]


class SimpleImagingAgrimatest(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm, overhead, overhead Tiger and 515 nm (two
    exposures) every 3 minutes.

    Old output folder:
    /mnt/nvme1/data/ImageData/BSWT_pseva_M9_PBS_PBSFITCPLL_PBS_chargePost_<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 3 * 60  # in seconds

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=500, brightness=50,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=5, brightness=10,
                          filter_wheel=FilterWheelType.FILTER),
            ImagingConfig(LEDType.LED_515_NM, exposure_ms=100, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_527nm),
            ImagingConfig(LEDType.LED_515_NM, exposure_ms=200, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_527nm),
        ]


class SimpleImagingAgrimazstack(_MultiConfigImagingStrategy):
    """
    Image every FoV on 565 nm and take a Z-stack after the image, every 2 minutes.

    Old output folder:
    /mnt/nvme1/data/ImageData/BSwt_300_pseva_ch1ch2recirc_2valveloading_fluidics_M9_charge_grow2<YYYY-mm-dd>
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)
        self.imaging_interval = 2 * 60  # in seconds
        self.do_z_stack = True
        # CHANGED: the old command_z_stack had no range/step arguments and used
        # ConfigFocus defaults: rel_range=50, step_size=5 in 1/10 um, i.e.
        # +-5 um in 0.5 um steps. The new command needs them explicitly, in
        # stage units. These values assume the stage still uses 1/10 um, as
        # the Tiger driver does; check the first stack before a long run.
        self.z_stack_relative_range = 50
        self.z_stack_step_size = 5

    def default_imaging_configs(self) -> list[ImagingConfig]:
        return [
            ImagingConfig(LEDType.LED_565_NM, exposure_ms=500, brightness=29,
                          filter_wheel=FilterWheelType.FILTER_592nm),
            # ImagingConfig(LEDType.LED_OVERHEAD, exposure_ms=500, brightness=50,
            #               filter_wheel=FilterWheelType.FILTER),
            # ImagingConfig(LEDType.LED_OVERHEAD_TIGER, exposure_ms=5, brightness=10,
            #               filter_wheel=FilterWheelType.FILTER),
        ]
