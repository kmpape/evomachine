"""Forward Napari's GUI exception notifications to application logging."""

from evomachine.config import get_logger

logger = get_logger(name=__name__)


def log_gui_notification(notification):
    """Keep Napari's error popup while recording the original traceback."""
    error = getattr(notification, "exception", None)
    if isinstance(error, BaseException):
        logger.error("GUI callback failed: %s", error,
                     exc_info=(type(error), error, error.__traceback__))


def install_gui_error_logging():
    """Connect once at launch; return a callback to disconnect at shutdown."""
    from napari.utils.notifications import notification_manager

    emitter = notification_manager.notification_ready
    emitter.connect(log_gui_notification)
    return lambda: emitter.disconnect(log_gui_notification)
