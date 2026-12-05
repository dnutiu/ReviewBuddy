"""Run ReviewBuddy from the command line."""

import os
from pathlib import Path

import uvicorn

from .bootstrap import create_app
from .config import Secrets, Settings
from .logging_config import configure_logging, uvicorn_log_config

# Webhook deployments listen on all interfaces by default.
_DEFAULT_WEBHOOK_HOST = "0.0.0.0"  # nosec B104


def main() -> None:
    """Serve webhooks or bind the polling health endpoint to loopback."""
    configure_logging()
    data_dir = Path(os.environ.get("REVIEWBUDDY_DATA_DIR", "data")).resolve()
    settings = Settings()
    app = create_app(settings, Secrets(), data_dir)
    host = (
        "127.0.0.1"
        if settings.gitlab.mode == "polling"
        else os.environ.get("REVIEWBUDDY_HOST", _DEFAULT_WEBHOOK_HOST)
    )
    uvicorn.run(
        app,
        host=host,
        port=int(os.environ.get("REVIEWBUDDY_PORT", "8000")),
        workers=1,
        log_config=uvicorn_log_config(),
    )


if __name__ == "__main__":
    main()
