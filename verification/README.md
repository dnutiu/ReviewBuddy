# Formal verification

GitLab CI runs Ruff's format check and Bandit in parallel. After both pass, it
runs the Python unit tests, Python integration tests, Lean proofs, and TLA+
checks in parallel. Merge requests, pushes, and manual runs trigger the pipeline.
An open merge request uses its merge request pipeline for subsequent branch pushes.

Run the checks locally with Python 3.15 and uv, Elan, and Java 11 or later with
the [TLC v1.7.4 release JAR](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4).

```sh
uv tool run ruff@0.17.6 format --check src tests
uv tool run bandit@1.9.4 -r src
uv run --locked pytest
(cd verification/lean && lean -DwarningAsError=true ReviewPolicy.lean)
sh verification/tla/check.sh /path/to/tla2tools.jar
```

## Lean

`ReviewPolicy.lean` models `evaluate_review` and the approval flag in
`plan_publication`. Its proofs cover approval gating, changed-line positions,
and unique finding keys. Examples exercise a renamed file, an invalid side,
a file-level finding, and the 20-finding limit. Normalized titles are inputs to
the model, and a Boolean represents the presence of patch limitations.
The compatibility policy checks symmetric project sharing through a common
configured group, two verified citations from distinct MRs per finding, and the
advisory verdict. Reference resolution and source reads are inputs to the model.

## TLA+

- `ReviewQueue` models the SQLite claim as an atomic action, child locks by
  project and merge request, and the retry and failure-comment phases. It allows
  an orphaned child to hold its lock across a coordinator restart. The safety
  runs cover four deliveries across two projects and one restart. One
  configuration exercises the per-project limit and retry delay, while the
  other allows two claims per project to exercise the global and per-MR
  limits independently. The liveness run uses two competing deliveries for the same
  merge request and the production limit of six attempts per phase. One job
  represents a compatibility poll that coalesces queued and running refreshes
  and shares capacity and the MR lock with individual reviews. It assumes
  fair claims for repeatedly eligible jobs, eventual resolution of submitted
  work and orphaned children, and elapsed retry delays.
- `ReviewPublication` models a chunked review and final summary plan for a diff
  identified by target branch, base, start, and head. Each chunk's findings are
  saved and published before the final summary is saved and published. It models
  the marker read and remote write as separate actions, represents approval
  acceptance with a head-SHA check, and allows a timed-out request to finish
  after a retry starts. Its positive checks cover saving chunks and final plans
  before publication, notes for completed plans, and the approval request policy.
- `StaleSummary.cfg` and `DuplicateMarker.cfg` each require TLC to find a
  specific counterexample. An ordinary note can land after the last revision
  check, and a timed-out POST can land after a retry's marker read. The Python
  integration suite replays both sequences with the GitLab HTTP adapter and
  a simulated server.
- `CompatibilityPublication` models an owner with one permitted companion and
  one denied companion, a companion revision change, and link removal. It checks
  that active reports are saved after validation and that published evidence stays
  within the configured project group. The marker read, GitLab write, and reply
  are separate actions. `StaleCompatibilityReport.cfg` and
  `DuplicateCompatibilityMarker.cfg` exercise a companion push after the final
  check and a late first POST after a retry's marker read. The Python suite
  replays both sequences and checks that a subsequent refresh uses the new head.

Lean proves properties of the policy model. TLC checks the configured finite
workflow models, under the stated assumptions. The Python tests check
selected runs of the implementation against those models.
