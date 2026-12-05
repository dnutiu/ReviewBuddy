"""Verify polling discovery, repeat scans, and revision deduplication."""

import threading
from dataclasses import replace
from unittest.mock import Mock

from reviewbuddy.application.polling import poll_once
from reviewbuddy.application.ports import MergeRequestUnavailable, PollingSource
from reviewbuddy.infrastructure.sqlite import SqliteReviewRepository


def test_scans_deduplicate_diffs_across_restarts_without_requeueing_failures(
    jobs, merge_request, refs
):
    source = Mock(spec=PollingSource)
    source.open_merge_request_iids.side_effect = lambda _: iter([merge_request.iid])
    source.merge_request.return_value = merge_request
    stop = threading.Event()

    assert poll_once(source, jobs, (42,), stop) == 1
    first = jobs.claim(max_per_project=1)
    jobs.fail(first, None)

    reopened = SqliteReviewRepository(jobs.path)
    assert poll_once(source, reopened, (42,), stop) == 0
    assert reopened.claim(max_per_project=1) is None

    source.merge_request.return_value = replace(
        merge_request,
        target_branch="release",
        diff_refs=replace(refs, start_sha="3" * 40),
    )
    assert poll_once(source, reopened, (42,), stop) == 1
    retargeted = reopened.claim(max_per_project=1)
    assert retargeted.head == first.head
    assert retargeted.key != first.key
    source.member_project_ids.assert_not_called()
    reopened.finish(retargeted)
    assert reopened.enqueue(first.key, first.project_id, first.iid, first.head)
    assert reopened.claim(max_per_project=1).attempts == 1


def test_scan_skips_unavailable_projects_and_ineligible_requests(
    jobs, merge_request, refs
):
    source = Mock(spec=PollingSource)
    source.member_project_ids.return_value = iter([7, 42])
    source.open_merge_request_iids.side_effect = [
        MergeRequestUnavailable(403),
        iter([1, 2, 4, 5, 3]),
    ]
    source.merge_request.side_effect = [
        replace(merge_request, iid=1, draft=True),
        replace(merge_request, iid=2, diff_refs=None),
        MergeRequestUnavailable(404),
        replace(merge_request, iid=5, sha=refs.base_sha),
        merge_request,
    ]
    assert poll_once(source, jobs, (), threading.Event()) == 1
    assert jobs.claim(max_per_project=1).iid == merge_request.iid
