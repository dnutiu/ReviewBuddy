
import logging
import os
from pathlib import Path

import uvicorn

from .bootstrap import create_app
from .config import Secrets, Settings


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("reviewbuddy").setLevel(logging.INFO)
    data_dir = Path(os.environ.get("REVIEWBUDDY_DATA_DIR", "data")).resolve()
    app = create_app(Settings(), Secrets(), data_dir)
    uvicorn.run(
        app,
        host=os.environ.get("REVIEWBUDDY_HOST", "0.0.0.0"),
        port=int(os.environ.get("REVIEWBUDDY_PORT", "8000")),
        workers=1,
    )


if __name__ == "__main__":
    main()
