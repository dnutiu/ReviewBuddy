"""Exercise the application lifespan and configured review job entry points."""

import time
from dataclasses import asdict
from datetime import UTC, timedelta
from unittest.mock import Mock, patch

import httpx
import pytest
from apscheduler.schedulers.background import BackgroundScheduler
from starlette.testclient import TestClient

from reviewbuddy.bootstrap import create_app
from reviewbuddy.config import Secrets
from reviewbuddy.infrastructure.repository_cleanup import prune_cached_repositories


@pytest.fixture
def idle_worker(monkeypatch):
    monkeypatch.setattr(
        "reviewbuddy.bootstrap.work", lambda task, jobs, stop, **kwargs: stop.wait()
    )


def test_polling_app_recovers_from_a_failed_scan(
    make_settings,
    secrets,
    tmp_path,
    merge_request,
    refs,
    idle_worker,
    gitlab_gateway,
    monkeypatch,
):
    settings = make_settings(gitlab={"poll_interval_seconds": 1})
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if len(requests) == 1:
            return httpx.Response(503)
        if path == "/api/v4/projects":
            if request.url.params["page"] == "1":
                return httpx.Response(
                    200,
                    json=[{"id": 7}],
                    headers={
                        "Link": '<https://other.example/projects?page=2>; rel="next"'
                    },
                )
            return httpx.Response(200, json=[{"id": 42}])
        if path == "/api/v4/projects/7/merge_requests":
            return httpx.Response(404)
        if path == "/api/v4/projects/42/merge_requests":
            return httpx.Response(
                200,
                json=[
                    {"iid": 2, "state": "opened", "draft": True},
                    {"iid": 3, "state": "opened"},
                ],
            )
        if path == "/api/v4/projects/42/merge_requests/3":
            return httpx.Response(
                200, json={**asdict(merge_request), "diff_refs": asdict(refs)}
            )
        raise AssertionError(f"Unexpected GitLab request {path}")

    gateway = gitlab_gateway(respond)
    monkeypatch.setattr("reviewbuddy.bootstrap.GitLabGateway", lambda *args: gateway)
    app = create_app(settings, secrets, tmp_path)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.post("/webhooks/gitlab").status_code == 404
        deadline = time.monotonic() + 5
        while (
            job := app.state.jobs.claim(max_per_project=1)
        ) is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert job is not None
        assert (job.project_id, job.iid, job.head) == (42, 3, refs.head_sha)

    assert all(request.url.host == "gitlab.example.test" for request in requests)
    assert requests[1].url.params["membership"] == "true"
    assert gateway.client.is_closed


def test_webhook_keys_are_deduplicated_within_each_target_project(
    make_settings, secrets, tmp_path, refs, idle_worker
):
    settings = make_settings(gitlab={"mode": "webhook"})
    app = create_app(settings, secrets, tmp_path)
    headers = {
        "X-Gitlab-Event": "Merge Request Hook",
        "X-Gitlab-Token": "test-hook",
        "Idempotency-Key": "same-event-key",
    }
    with TestClient(app) as client:
        for project_id in (42, 84):
            payload = {
                "object_kind": "merge_request",
                "object_attributes": {
                    "action": "open",
                    "iid": 3,
                    "source_project_id": 100,
                    "target_project_id": project_id,
                    "last_commit": {"id": refs.head_sha},
                },
            }
            accepted = client.post("/webhooks/gitlab", json=payload, headers=headers)
            duplicate = client.post("/webhooks/gitlab", json=payload, headers=headers)
            assert accepted.status_code == 202
            assert duplicate.json() == {"status": "duplicate"}
            assert duplicate.status_code == 200
        queued = [
            app.state.jobs.claim(max_per_project=1),
            app.state.jobs.claim(max_per_project=1),
        ]
        assert [job.project_id for job in queued] == [42, 84]
        assert app.state.jobs.claim(max_per_project=1) is None


def test_webhook_mode_requires_the_webhook_token(make_settings, tmp_path):
    settings = make_settings(gitlab={"mode": "webhook"})
    secrets = Secrets(
        gitlab_token="test-pat", gitlab_webhook_token=None, openai_api_key="test-key"
    )

    with pytest.raises(ValueError, match="GITLAB_WEBHOOK_TOKEN"):
        create_app(settings, secrets, tmp_path)


@pytest.mark.parametrize(
    ("provider", "variable"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("google", "GOOGLE_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("mistral", "MISTRAL_API_KEY"),
        ("xai", "XAI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("azure-openai", "AZURE_OPENAI_API_KEY"),
    ],
)
def test_app_requires_and_passes_only_the_selected_provider_key(
    provider,
    variable,
    make_settings,
    tmp_path,
    monkeypatch,
):
    settings = make_settings(gitlab={"mode": "webhook"}, model={"provider": provider})
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("GITLAB_TOKEN", "test-pat")
    monkeypatch.setenv("GITLAB_WEBHOOK_TOKEN", "test-hook")
    with pytest.raises(ValueError, match=variable):
        create_app(settings, Secrets(), tmp_path)

    monkeypatch.setenv(variable, "selected-key")
    worker = Mock()
    monkeypatch.setattr("reviewbuddy.bootstrap.work", worker)
    with TestClient(create_app(settings, Secrets(), tmp_path)):
        pass

    task = worker.call_args.args[0]
    assert task.settings.model.provider == provider
    assert task.model_api_key.get_secret_value() == "selected-key"


@pytest.mark.parametrize("provider", ["ollama", "aws-bedrock", "google-vertex"])
def test_app_runs_without_a_model_api_key(
    provider, make_settings, tmp_path, monkeypatch
):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    settings = make_settings(gitlab={"mode": "webhook"}, model={"provider": provider})
    secrets = Secrets(gitlab_token="test-pat", gitlab_webhook_token="test-hook")
    worker = Mock()
    monkeypatch.setattr("reviewbuddy.bootstrap.work", worker)

    with TestClient(create_app(settings, secrets, tmp_path)):
        pass

    assert worker.call_args.args[0].model_api_key is None


@pytest.mark.parametrize(
    "missing_variable", ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"]
)
def test_app_requires_vertex_project_and_location(
    missing_variable, make_settings, tmp_path, monkeypatch
):
    settings = make_settings(model={"provider": "google-vertex"})
    secrets = Secrets(gitlab_token="test-pat")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.delenv(missing_variable, raising=False)

    with pytest.raises(ValueError, match=missing_variable):
        create_app(settings, secrets, tmp_path)


def test_app_requires_azure_endpoint(make_settings, tmp_path, monkeypatch):
    settings = make_settings(model={"provider": "azure-openai"})
    secrets = Secrets(gitlab_token="test-pat", azure_openai_api_key="azure-key")
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)

    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
        create_app(settings, secrets, tmp_path)


@pytest.mark.parametrize("mode", ["polling", "webhook"])
def test_schedule_uses_the_configured_retention_in_both_modes(
    mode, make_settings, secrets, tmp_path, idle_worker
):
    settings = make_settings(
        gitlab={"mode": mode}, review={"repository_retention_days": 45}
    )
    scheduler = BackgroundScheduler(timezone=UTC)
    with (
        patch("reviewbuddy.bootstrap.BackgroundScheduler", return_value=scheduler),
        patch(
            "reviewbuddy.bootstrap.poll",
            side_effect=lambda source, jobs, stop, **kwargs: stop.wait(),
        ),
        TestClient(create_app(settings, secrets, tmp_path)),
    ):
        job = scheduler.get_job("repository-cleanup")
        assert scheduler.running
        assert job.func is prune_cached_repositories
        assert job.args[3] == 45
        fire_time = job.next_run_time
        assert (fire_time.hour, fire_time.minute, fire_time.utcoffset()) == (
            3,
            0,
            timedelta(0),
        )
    assert not scheduler.running


def test_second_coordinator_cannot_use_the_same_data_directory(
    make_settings, secrets, tmp_path, idle_worker
):
    settings = make_settings(gitlab={"mode": "webhook"})
    with TestClient(create_app(settings, secrets, tmp_path)):
        with pytest.raises(RuntimeError, match="already has a worker"):
            with TestClient(create_app(settings, secrets, tmp_path)):
                pytest.fail("A second coordinator started")

    with TestClient(create_app(settings, secrets, tmp_path)) as client:
        assert client.get("/healthz").status_code == 200
