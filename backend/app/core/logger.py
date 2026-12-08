import logging
from logging.handlers import RotatingFileHandler

from .constants import BASE_DIR


def setup_logging(level):
    logger = logging.getLogger("pc_health")
    logger.setLevel(level)
    if not logger.handlers:
        folder = BASE_DIR / "logs"
        folder.mkdir(exist_ok=True)
        for handler in (
            logging.StreamHandler(),
            RotatingFileHandler(
                folder / "app.log", maxBytes=2_000_000, backupCount=2, encoding="utf8"
            ),
        ):
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
                )
            )
            logger.addHandler(handler)
    return logger
