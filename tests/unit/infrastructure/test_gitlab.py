"""Check GitLab API mapping, pagination, and publication with a fake transport."""

import json
from dataclasses import asdict

import httpx
import pytest

from reviewbuddy.application.ports import MergeRequestUnavailable, RemoteRequestError
from reviewbuddy.application.publication import Note, OpenReviewNote
from reviewbuddy.domain.reviews import DiffPosition


def test_partial_gitlab_diff_refs_are_pending(gitlab_gateway, merge_request, refs):
    body = {
        **asdict(merge_request),
        "diff_refs": {"base_sha": refs.base_sha, "head_sha": refs.head_sha},
        "work_in_progress": True,
        "detailed_merge_status": "approvals_syncing",
    }
    gateway = gitlab_gateway(lambda request: httpx.Response(200, json=body))

    result = gateway.merge_request(42, 3)

    assert result.diff_refs is None
    assert result.approval_pending is True
    assert result.draft is True


@pytest.mark.parametrize(("field", "value"), [("iid", 4), ("target_project_id", 84)])
def test_gateway_rejects_a_mismatched_merge_request(
    gitlab_gateway, merge_request, field, value
):
    body = {**asdict(merge_request), field: value}
    gateway = gitlab_gateway(lambda request: httpx.Response(200, json=body))

    with pytest.raises(ValueError, match="unexpected merge request"):
        gateway.merge_request(42, 3)


@pytest.mark.parametrize("page", ["1", "invalid"])
def test_gateway_stops_for_nonadvancing_or_invalid_pagination(gitlab_gateway, page):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=[{"id": 42}], headers={"X-Next-Page": page})

    gateway = gitlab_gateway(respond)
    with pytest.raises(ValueError, match="Invalid GitLab pagination"):
        list(gateway.member_project_ids())

    assert len(requests) == 1
    assert requests[0].url.params["page"] == "1"
    assert requests[0].headers["PRIVATE-TOKEN"] == "test-pat"


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (403, MergeRequestUnavailable),
        (404, MergeRequestUnavailable),
        (429, RemoteRequestError),
    ],
)
def test_gateway_distinguishes_unavailable_resources_from_retryable_errors(
    gitlab_gateway, status, error
):
    gateway = gitlab_gateway(lambda request: httpx.Response(status))

    with pytest.raises(error) as failure:
        gateway.merge_request(42, 3)

    assert type(failure.value) is error
    assert failure.value.status_code == status


def test_published_markers_only_count_notes_from_the_service_account(gitlab_gateway):
    marker_key = "a" * 64
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.path.endswith("/user"):
            return httpx.Response(200, json={"id": 10})
        if request.url.params["page"] == "1":
            return httpx.Response(
                200,
                json=[
                    {
                        "notes": [
                            {
                                "author": {"id": 10},
                                "body": f"<!-- reviewbuddy:{marker_key}:0 -->",
                            },
                            {
                                "author": {"id": 20},
                                "body": f"<!-- reviewbuddy:{marker_key}:1 -->",
                            },
                        ]
                    }
                ],
                headers={"X-Next-Page": "2"},
            )
        return httpx.Response(
            200,
            json=[
                {
                    "notes": [
                        {
                            "author": {"id": 10},
                            "body": f"<!-- reviewbuddy:{marker_key}:2 -->",
                        },
                    ]
                }
            ],
        )

    gateway = gitlab_gateway(respond)
    for _ in range(2):
        assert gateway.published_markers(42, 3) == {
            f"{marker_key}:0",
            f"{marker_key}:2",
        }

    assert sum(request.url.path.endswith("/user") for request in requests) == 1


def test_open_review_notes_returns_only_unresolved_service_account_notes(
    gitlab_gateway,
):
    marker_key = "b" * 64
    open_body = (
        f"**🔴 [HIGH]** Bug\n\n**Location** a.py\n\n<!-- reviewbuddy:{marker_key}:1 -->"
    )
    resolved_body = f"**🔴 [HIGH]** Fixed\n\n**Location** b.py\n\n<!-- reviewbuddy:{marker_key}:2 -->"
    other_body = f"**🔴 [HIGH]** Other\n\n**Location** c.py\n\n<!-- reviewbuddy:{marker_key}:3 -->"

    def respond(request):
        if request.url.path.endswith("/user"):
            return httpx.Response(200, json={"id": 10})
        return httpx.Response(
            200,
            json=[
                {
                    "id": "disc-1",
                    "notes": [
                        {
                            "author": {"id": 10},
                            "resolvable": True,
                            "resolved": False,
                            "body": open_body,
                        },
                        {
                            "author": {"id": 10},
                            "resolvable": True,
                            "resolved": True,
                            "body": resolved_body,
                        },
                        {
                            "author": {"id": 20},
                            "resolvable": True,
                            "resolved": False,
                            "body": other_body,
                        },
                        {
                            "author": {"id": 10},
                            "resolvable": False,
                            "resolved": False,
                            "body": "Plain note",
                        },
                    ],
                }
            ],
        )

    assert gitlab_gateway(respond).open_review_notes(42, 3) == [
        OpenReviewNote(body=open_body, discussion_id="disc-1", resolvable=True)
    ]


@pytest.mark.parametrize(("status", "expected"), [(200, True), (404, False)])
def test_resolve_discussion_marks_thread_resolved(gitlab_gateway, status, expected):
    def respond(request):
        assert request.method == "PUT"
        assert (
            request.url.path
            == "/api/v4/projects/42/merge_requests/3/discussions/disc-1"
        )
        assert json.loads(request.content) == {"resolved": True}
        return httpx.Response(status)

    assert gitlab_gateway(respond).resolve_discussion(42, 3, "disc-1") is expected


@pytest.mark.parametrize(
    ("status", "side"), [(201, "old"), (201, "new"), (400, "new"), (422, "old")]
)
def test_inline_publication_falls_back_when_gitlab_rejects_the_position(
    gitlab_gateway, refs, status, side
):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            status if request.url.path.endswith("/discussions") else 201
        )

    gateway = gitlab_gateway(respond)
    marker = f"{'a' * 64}:1"
    suggestion = "````suggestion:-0+0\ncode\n````" if side == "new" else None
    position = DiffPosition(refs, "old.conf", "new.conf", side, 5)
    gateway.publish(42, 3, Note("Finding", position, suggestion), marker)

    inline = json.loads(requests[0].content)
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/api/v4/projects/42/merge_requests/3/discussions"
    expected_body = f"Finding\n\n<!-- reviewbuddy:{marker} -->"
    if suggestion:
        assert inline["body"] == (
            f"Finding\n\n{suggestion}\n\n<!-- reviewbuddy:{marker} -->"
        )
    else:
        assert inline["body"] == expected_body
    assert inline["position"] == {
        "position_type": "text",
        **asdict(refs),
        "old_path": "old.conf",
        "new_path": "new.conf",
        f"{side}_line": 5,
    }
    if status == 201:
        assert len(requests) == 1
    else:
        assert len(requests) == 2
        assert requests[1].url.path == "/api/v4/projects/42/merge_requests/3/notes"
        assert json.loads(requests[1].content) == {
            "body": expected_body
            + "\n\nGitLab could not attach this finding to the diff.",
        }


def test_inline_publication_does_not_fall_back_on_server_failure(gitlab_gateway, refs):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(503)

    gateway = gitlab_gateway(respond)
    with pytest.raises(RemoteRequestError) as error:
        gateway.publish(
            42, 3, Note("Finding", DiffPosition(refs, "a", "a", "new", 1)), "marker"
        )

    assert error.value.status_code == 503
    assert len(requests) == 1


@pytest.mark.parametrize(("status", "approved"), [(201, True), (409, False)])
def test_approval_submits_the_exact_reviewed_commit(
    gitlab_gateway, refs, status, approved
):
    def respond(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v4/projects/42/merge_requests/3/approve"
        assert json.loads(request.content) == {"sha": refs.head_sha}
        return httpx.Response(status)

    assert gitlab_gateway(respond).approve(42, 3, refs.head_sha) is approved


def test_compatibility_upsert_updates_only_the_bot_note(gitlab_gateway):
    marker = "<!-- reviewbuddy-compatibility -->"
    notes = [{"id": 1, "author": {"id": 2}, "body": f"Impostor\n\n{marker}"}]
    writes = []

    def respond(request):
        path = request.url.path
        if path == "/api/v4/user":
            return httpx.Response(200, json={"id": 7})
        if request.method == "GET":
            assert path == "/api/v4/projects/42/merge_requests/3/notes"
            return httpx.Response(200, json=notes)
        writes.append((request.method, path))
        data = json.loads(request.content)
        if request.method == "POST":
            notes.append({"id": 5, "author": {"id": 7}, **data})
        else:
            assert path.endswith("/5")
            notes[1].update(data)
        return httpx.Response(200)

    gateway = gitlab_gateway(respond)
    gateway.upsert_compatibility_note(42, 3, "Initial report")
    # Rediscover the note after restarting with a fresh gateway.
    gateway = gitlab_gateway(respond)
    gateway.upsert_compatibility_note(42, 3, "Initial report")
    gateway.upsert_compatibility_note(42, 3, "New report")
    assert [method for method, _ in writes] == ["POST", "PUT"]
    assert notes[0]["body"].startswith("Impostor")
    assert notes[1]["body"] == f"New report\n\n{marker}"


def test_compatibility_retry_can_duplicate_a_marker_after_a_late_post(gitlab_gateway):
    pending = []
    notes = []

    def respond(request):
        if request.url.path == "/api/v4/user":
            return httpx.Response(200, json={"id": 7})
        if request.method == "GET":
            return httpx.Response(200, json=notes)

        assert request.method == "POST"
        note = {"author": {"id": 7}, **json.loads(request.content)}
        if not pending:
            pending.append({"id": 1, **note})
            raise httpx.ReadTimeout("GitLab has not replied", request=request)
        notes.extend([pending.pop(), {"id": 2, **note}])
        return httpx.Response(201)

    gateway = gitlab_gateway(respond)
    with pytest.raises(httpx.ReadTimeout):
        gateway.upsert_compatibility_note(42, 3, "Initial report")
    gateway.upsert_compatibility_note(42, 3, "Initial report")

    assert [note["id"] for note in notes] == [1, 2]
    assert all(
        note["body"].endswith("<!-- reviewbuddy-compatibility -->") for note in notes
    )
