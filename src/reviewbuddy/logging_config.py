"""Configure timestamped logging for ReviewBuddy, Uvicorn, and worker processes."""

import copy
import logging
from typing import Any

import uvicorn.config

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging() -> None:
    """Configure root and ReviewBuddy logging with timestamps."""
    logging.basicConfig(
        level=logging.WARNING,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
    logging.getLogger("reviewbuddy").setLevel(logging.INFO)


def uvicorn_log_config() -> dict[str, Any]:
    """Return Uvicorn's logging configuration with timestamps on all formatters."""
    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    formatters = config["formatters"]
    formatters["default"]["fmt"] = "%(asctime)s %(levelprefix)s %(message)s"
    formatters["default"]["datefmt"] = LOG_DATE_FORMAT
    formatters["access"]["fmt"] = (
        '%(asctime)s %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    formatters["access"]["datefmt"] = LOG_DATE_FORMAT
    return config
