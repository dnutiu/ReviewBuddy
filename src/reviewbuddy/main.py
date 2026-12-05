"""Run ReviewBuddy from the command line."""

import logging
import os
from pathlib import Path

import uvicorn

from .bootstrap import create_app
from .config import Secrets, Settings

# Webhook deployments listen on all interfaces by default.
_DEFAULT_WEBHOOK_HOST = "0.0.0.0"  # nosec B104


def main() -> None:
    """Serve webhooks or bind the polling health endpoint to loopback."""
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("reviewbuddy").setLevel(logging.INFO)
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
    )


if __name__ == "__main__":
    main()
