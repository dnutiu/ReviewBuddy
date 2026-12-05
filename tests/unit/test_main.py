"""Verify the service binds to the host appropriate for its GitLab mode."""

import logging
from unittest.mock import patch

import pytest

from reviewbuddy.logging_config import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    configure_logging,
    uvicorn_log_config,
)
from reviewbuddy.main import main


@pytest.mark.parametrize(
    ("mode", "host"), [("polling", "127.0.0.1"), ("webhook", "0.0.0.0")]
)
def test_cli_binds_the_configured_mode(
    mode, host, make_settings, secrets, tmp_path, monkeypatch
):
    monkeypatch.setenv("REVIEWBUDDY_HOST", "0.0.0.0")
    monkeypatch.setenv("REVIEWBUDDY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REVIEWBUDDY_PORT", "8081")
    settings = make_settings(gitlab={"mode": mode})
    with (
        patch("reviewbuddy.main.Settings", return_value=settings),
        patch("reviewbuddy.main.Secrets", return_value=secrets),
        patch("reviewbuddy.main.configure_logging") as setup_logging,
        patch("reviewbuddy.main.uvicorn.run") as serve,
    ):
        main()

    setup_logging.assert_called_once_with()
    assert serve.call_args.kwargs == {
        "host": host,
        "port": 8081,
        "workers": 1,
        "log_config": uvicorn_log_config(),
    }


def test_logging_config_adds_timestamps_to_reviewbuddy_and_uvicorn():
    with patch("reviewbuddy.logging_config.logging.basicConfig") as basic_config:
        configure_logging()

    basic_config.assert_called_once_with(
        level=logging.WARNING,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
    assert "%(asctime)s" in LOG_FORMAT

    config = uvicorn_log_config()
    for name in ("default", "access"):
        assert "%(asctime)s" in config["formatters"][name]["fmt"]
        assert config["formatters"][name]["datefmt"] == LOG_DATE_FORMAT
