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
    replied_body = f"**⚠️ [MEDIUM]** Discussed\n\n**Location** d.py\n\n<!-- reviewbuddy:{marker_key}:4 -->"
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
                    ],
                },
                {
                    "id": "disc-replied",
                    "notes": [
                        {
                            "author": {"id": 10},
                            "resolvable": True,
                            "resolved": False,
                            "body": replied_body,
                        },
                        {
                            "author": {"id": 20},
                            "resolvable": True,
                            "resolved": False,
                            "body": "Intentional behavior, see RFC.",
                        },
                    ],
                },
                {
                    "id": "disc-resolved",
                    "notes": [
                        {
                            "author": {"id": 10},
                            "resolvable": True,
                            "resolved": True,
                            "body": resolved_body,
                        },
                    ],
                },
                {
                    "id": "disc-other",
                    "notes": [
                        {
                            "author": {"id": 20},
                            "resolvable": True,
                            "resolved": False,
                            "body": other_body,
                        },
                    ],
                },
                {
                    "id": "disc-plain",
                    "notes": [
                        {
                            "author": {"id": 10},
                            "resolvable": False,
                            "resolved": False,
                            "body": "Plain note",
                        },
                    ],
                },
            ],
        )

    assert gitlab_gateway(respond).open_review_notes(42, 3) == [
        OpenReviewNote(
            body=open_body, discussion_id="disc-1", resolvable=True, has_replies=False
        ),
        OpenReviewNote(
            body=replied_body,
            discussion_id="disc-replied",
            resolvable=True,
            has_replies=True,
        ),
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
        if len(requests) == 1:
            return httpx.Response(status)
        return httpx.Response(201)

    gateway = gitlab_gateway(respond)
    marker = f"{'a' * 64}:1"
    suggestion = "````suggestion:-0+0\ncode\n````" if side == "new" else None
    position = DiffPosition(refs, "old.conf", "new.conf", side, 5)
    gateway.publish(
        42, 3, Note("Finding", position, suggestion, resolvable=True), marker
    )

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
        assert (
            requests[1].url.path == "/api/v4/projects/42/merge_requests/3/discussions"
        )
        assert json.loads(requests[1].content) == {
            "body": expected_body
            + "\n\nGitLab could not attach this finding to the diff.",
        }


def test_file_level_finding_posts_resolvable_discussion_while_summary_posts_note(
    gitlab_gateway,
):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(201)

    gateway = gitlab_gateway(respond)
    gateway.publish(42, 3, Note("File finding", resolvable=True), f"{'a' * 64}:1")
    gateway.publish(42, 3, Note("Summary", resolvable=False), f"{'a' * 64}:0")

    assert [req.url.path for req in requests] == [
        "/api/v4/projects/42/merge_requests/3/discussions",
        "/api/v4/projects/42/merge_requests/3/notes",
    ]
    assert "position" not in json.loads(requests[0].content)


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


@pytest.mark.parametrize("replacement", ["a", "b", "f"])
def test_prune_review_comments_removes_completed_review_starts_and_older_summaries(
    gitlab_gateway, replacement
):
    path = "/api/v4/projects/42/merge_requests/3/notes"
    newest = "**📝 ReviewBuddy · No actionable findings**"
    older = "**📝 ReviewBuddy · 2 actionable findings**"
    started = "**👀 ReviewBuddy · Review started**"

    def note(note_id, heading, key, *, author=10, index=0, **fields):
        return {
            "id": note_id,
            "author": {"id": author},
            "body": f"{heading}\n\n<!-- reviewbuddy:{key * 64}:{index} -->",
            **fields,
        }

    pages = {
        "1": [
            note(21, started, "f"),  # A newer review has started.
            note(20, newest, "a", author=11),
            note(19, newest, "a"),
            note(18, started, "c"),
            note(17, older, "b"),
        ],
        "2": [
            note(21, started, "f"),
            note(19, newest, "a"),  # Offset pagination can repeat a note.
            note(16, "**⚠️ ReviewBuddy · Review failed**", "d"),
            note(15, "**📝 ReviewBuddy · Review incomplete**", "e"),
            note(14, older, "b", type="DiscussionNote"),
            note(13, older, "b", system=True),
            note(12, "**💡 [LOW]** A finding", "b", index=1),
            note(11, older, "b", index=1),
            {"id": 10, "author": {"id": 10}, "body": older},
            note(9, started, "d"),
            note(8, started, "c", author=11),
        ],
    }
    visited = []
    deleted = []

    def respond(request):
        if request.url.path == "/api/v4/user":
            return httpx.Response(200, json={"id": 10})
        if request.method == "GET":
            assert request.url.path == path
            assert request.url.params["sort"] == "desc"
            assert request.url.params["order_by"] == "created_at"
            page = request.url.params["page"]
            visited.append(page)
            headers = {"X-Next-Page": "2"} if page == "1" else {}
            return httpx.Response(200, json=pages[page], headers=headers)

        assert request.method == "DELETE"
        assert visited == ["1", "2"]
        assert request.url.path.startswith(f"{path}/")
        note_id = int(request.url.path.rsplit("/", 1)[1])
        deleted.append(note_id)
        return httpx.Response(404 if note_id == 17 else 204)

    gitlab_gateway(respond).prune_review_comments(42, 3, f"{replacement * 64}:0")

    assert visited == ["1", "2"]
    assert deleted == ([] if replacement == "f" else [18, 17, 15, 9])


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
