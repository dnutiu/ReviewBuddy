"""Verify the service binds to the host appropriate for its GitLab mode."""

from unittest.mock import patch

import pytest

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
        patch("reviewbuddy.main.logging"),
        patch("reviewbuddy.main.uvicorn.run") as serve,
    ):
        main()

    assert serve.call_args.kwargs == {"host": host, "port": 8081, "workers": 1}
