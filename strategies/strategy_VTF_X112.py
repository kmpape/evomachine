"""
strategy_VTF_X112: two-channel time-lapse imaging of every FoV.

Each pass visits every FoV and takes two images there:

    1. 515 nm LED through the 527 nm filter
    2. 565 nm LED through the 592 nm filter

both at 25 % brightness and 150 ms exposure. Passes start every
``period_s`` seconds (5 min), measured start to start: the wait after a pass
is shortened by the time that pass took. If a pass takes longer than the
period, the next pass starts immediately and a warning is logged.

The first pass starts as soon as the strategy runs, and the strategy keeps
going until it is stopped from the GUI. Images are saved to the output folder
chosen in the GUI (Acquisition panel); no segmentation is requested.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from evomachine.commands import AutomatonCommand
from evomachine.config import get_logger
from evomachine.frame import FrameMetaDataFactory
from evomachine.strategy import AbstractStrategy
from evomachine.types import AutomatonCommandType, FilterWheelType, LEDType

if TYPE_CHECKING:
    from evomachine.image_processing_config import ImageProcessorConfig


logger = get_logger(name=__name__)


class VTFX112Strategy(AbstractStrategy):
    """
    Image every FoV with 515 nm / 527 nm filter and 565 nm / 592 nm filter
    channels, one pass every 5 minutes (start to start).

    Parameters
    ----------
    cfg
        Image processor configuration used by command validation.

    Returns
    -------
    VTFX112Strategy
        Two-channel fixed-period imaging strategy.
    """

    def __init__(self, cfg: ImageProcessorConfig):
        super().__init__(cfg=cfg)

        # Time between the starts of two consecutive passes, in seconds.
        self.period_s: float = 5 * 60

        # Channels in imaging order at each FoV, with their emission filter.
        self.imaging_channels: list[LEDType] = [
            LEDType.LED_515_NM,
            LEDType.LED_565_NM,
        ]
        self.filter_wheel: dict[LEDType, FilterWheelType] = {
            LEDType.LED_515_NM: FilterWheelType.FILTER_527nm,
            LEDType.LED_565_NM: FilterWheelType.FILTER_592nm,
        }
        self.brightness: dict[LEDType, int] = {  # LED brightness in %
            LEDType.LED_515_NM: 25,
            LEDType.LED_565_NM: 25,
        }
        self.exposure_ms: dict[LEDType, int] = {
            LEDType.LED_515_NM: 150,
            LEDType.LED_565_NM: 150,
        }

        # Wall-clock time (time.time()) at which the current pass started.
        self._pass_start: float | None = None
        self._pass_count: int = 0

    def register_automaton_commands(self) -> set[AutomatonCommandType]:
        """Return every command type this strategy may emit."""
        return {
            AutomatonCommandType.MOVE,
            AutomatonCommandType.IMAGE,
            AutomatonCommandType.WAIT,
        }

    def _image_command(self, fov_id: int) -> AutomatonCommand:
        """Build one IMAGE command that takes both channels at one FoV."""
        metadata = [
            FrameMetaDataFactory.default(
                leds={channel: self.brightness[channel]},
                filter_wheel=self.filter_wheel[channel],
                exposure=self.exposure_ms[channel],
                fov_id=fov_id,
            )
            for channel in self.imaging_channels
        ]
        return self.command_factory.command_image(frame_metadata=metadata, segment=False, save=True)

    def _pass_commands(self) -> list[AutomatonCommand]:
        """Build one pass: move to each FoV and image both channels there."""
        commands: list[AutomatonCommand] = []
        for fov_id in self.fovs:
            commands.append(self.command_factory.command_move(fov_id=fov_id))
            commands.append(self._image_command(fov_id=fov_id))
        return commands

    def _initialise(self) -> list[AutomatonCommand]:
        """Start the first pass straight away."""
        if not self.fovs:
            raise RuntimeError("VTFX112Strategy: no FoVs selected.")
        self._pass_start = time.time()
        self._pass_count = 1
        logger.info(
            f"VTFX112Strategy: {len(self.fovs)} FoVs, one pass every {self.period_s:.0f} s. Starting pass 1."
        )
        return self._pass_commands()

    def _callback(
            self,
            fov_id: int,
            data: list[AutomatonCommand],
            errors: list[Exception],
    ) -> list[AutomatonCommand]:
        """
        Called after a whole pass has run: wait for the rest of the period,
        then return the next pass.

        Errors are logged and the run continues (as in strategy_YX), so one
        failed image does not stop a long time-lapse.
        """
        if errors:
            logger.error(f"VTFX112Strategy: errors during pass {self._pass_count}: {errors}")

        now = time.time()
        elapsed = now - self._pass_start
        remaining = self.period_s - elapsed

        commands: list[AutomatonCommand] = []
        if remaining > 0:
            commands.append(self.command_factory.command_wait(duration=remaining, set_live_mode=False))
            self._pass_start = now + remaining
        else:
            logger.warning(
                f"VTFX112Strategy: pass {self._pass_count} took {elapsed:.1f} s, longer than the "
                f"{self.period_s:.0f} s period. Starting the next pass immediately."
            )
            self._pass_start = now

        self._pass_count += 1
        logger.info(
            f"VTFX112Strategy: pass {self._pass_count - 1} took {elapsed:.1f} s; "
            f"waiting {max(remaining, 0.0):.1f} s before pass {self._pass_count}."
        )
        commands.extend(self._pass_commands())
        return commands

    def finalise(self) -> list[AutomatonCommand]:
        """Return no final commands."""
        logger.info(f"VTFX112Strategy: finished after {self._pass_count} passes.")
        return []
