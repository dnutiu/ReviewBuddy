"""Verify merge request discovery from GitLab descriptions."""

from reviewbuddy.domain.compatibility import (
    MergeRequestReference,
    linked_merge_requests,
)


GITLAB_URL = "https://gitlab.example.test"


def test_discovers_gitlab_references_in_prose_and_lists():
    description = """The frontend uses the API in !42.

- API changes in backend!87.
- Rollout coordinated in platform/release/backend!8,
  with the schema from (!42).
ReviewBuddy-Related: !42
"""
    assert linked_merge_requests(description, GITLAB_URL) == {
        MergeRequestReference(None, 42),
        MergeRequestReference("backend", 87),
        MergeRequestReference("platform/release/backend", 8),
    }


def test_discovers_only_merge_request_urls_on_the_configured_instance():
    description = """
See [!7](https://gitlab.example.test:8443/gitlab/team/api/-/merge_requests/7?tab=changes#note_12).
Related <https://gitlab.example.test:8443/gitlab/team/api/-/merge_requests/8/diffs>.
Also [release](/gitlab/team/api/-/merge_requests/9).
Ignore https://gitlab.example.test/gitlab/team/api/-/merge_requests/10,
https://gitlab.example.test:8443/team/api/-/merge_requests/11,
https://gitlab.example.test:8443/gitlab/team/api/-/issues/12,
https://gitlab.example.test.evil.test:8443/gitlab/team/api/-/merge_requests/13,
https://elsewhere.test/team/api!14,
https://gitlab.example.test:8443@elsewhere.test/gitlab/team/api/-/merge_requests/15,
and [external](//elsewhere.test/gitlab/team/api/-/merge_requests/16).
"""
    assert linked_merge_requests(
        description, "https://gitlab.example.test:8443/gitlab"
    ) == {MergeRequestReference("team/api", iid) for iid in (7, 8, 9)}


def test_ignores_code_comments_and_non_reference_tokens():
    description = r"""
See !42.
`!1` and ``contains `!2` inside``
```bash
echo !3
```
~~~text
!4
~~~~
<!-- Template placeholder: !5 -->
\!6, !!7, !8a, !9.5, !0, #12, and !1234567890123456789
"""
    assert linked_merge_requests(description, GITLAB_URL) == {
        MergeRequestReference(None, 42)
    }


def test_normalizes_aliases_in_the_owners_namespace():
    owner = "team/platform/frontend"
    assert MergeRequestReference("backend", 7).in_project(owner) == (
        MergeRequestReference("team/platform/backend", 7)
    )
    assert MergeRequestReference("team/platform/frontend", 7).in_project(owner) == (
        MergeRequestReference(None, 7)
    )
