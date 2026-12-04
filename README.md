# ReviewBuddy

ReviewBuddy is a self-hosted Agno agent that reviews merge requests across
projects the service account can access on one GitLab instance. It uses OpenAI
Responses to review the exact merge request diff, reads related source files
at the base or head commit, and reports actionable
findings as GitLab threads. It posts a summary and can optionally approve a
fully reviewed revision with zero findings.

## Configure GitLab and the reviewer

1. Copy `config.example.yaml` to `config.yaml`. Set `gitlab.url` to the canonical
   HTTPS URL of your GitLab instance. Each webhook identifies its target
   project. The file also defines the model, system prompt, review instructions,
   and review limits. Restart the service after editing it.
2. Create a dedicated GitLab service account and a personal access token with
   the `api` scope. Add the account to the projects or groups it should review
   with the Developer role. The service uses this PAT for Git over HTTPS and the
   GitLab API. Approval eligibility follows each project's GitLab rules.
   On installations without service accounts, use a dedicated bot user with the
   same project access.
   [GitLab service accounts](https://docs.gitlab.com/user/profile/service_accounts/)
3. Inject `GITLAB_TOKEN`, `GITLAB_WEBHOOK_TOKEN`, and `OPENAI_API_KEY` as environment
   variables. Use a separate random value for the webhook token. Docker Compose
   accepts them from the shell or an ignored `.env` file. The YAML contains only
   non-secret settings and is loaded through Pydantic Settings.
4. Start the server and make it reachable from GitLab over HTTPS. Create a
   webhook for **Merge request events** in each project, or use a group webhook
   to cover projects in the group and its subgroups where your GitLab tier supports it.
   Point each webhook at `https://<reviewbuddy-host>/webhooks/gitlab` and set
   **Secret token** to `GITLAB_WEBHOOK_TOKEN`. Use `GET /healthz` for the worker probe.
   [GitLab group webhooks](https://docs.gitlab.com/user/project/integrations/webhooks/#group-webhooks)

If upgrading a single-project deployment, keep its existing `gitlab.project_id`
for the first startup so ReviewBuddy can import the queued jobs and publication
state. The legacy setting serves only this migration and can be removed afterward.

The default clean outcome is a comment. Set `review.auto_approve: true` to also
approve a clean review. GitLab receives the exact reviewed SHA with the approval.
Enable GitLab's approval reset on push if approvals should apply only to the
latest revision. Binary and Git LFS changes, unavailable diffs, and other review
limits suppress automatic approval. [GitLab approvals API](https://docs.gitlab.com/api/merge_request_approvals/#approve-merge-request)

## Run with Docker

```sh
cp config.example.yaml config.yaml
# Edit config.yaml and supply the three environment variables above.
docker compose up --build -d
docker compose logs -f reviewbuddy
```

Compose mounts `config.yaml` read-only and stores the clone cache, work queue,
and entity memory in the `reviewbuddy-data` volume at `/data`. With plain
Docker, mount persistent storage at `/data` and provide `/data/config.yaml`,
or set `REVIEWBUDDY_CONFIG` to a separate mounted config file. The container
runs as UID/GID 10001, which needs write access to the data mount.

For local development on Linux or macOS with Git, set `REVIEWBUDDY_CONFIG=config.yaml`
and run `uv run --locked reviewbuddy`. Local state defaults to `./data`.
`REVIEWBUDDY_DATA_DIR`, `REVIEWBUDDY_HOST`, and `REVIEWBUDDY_PORT` override the
data directory and HTTP bind address. The default port is 8000.

## Run on Kubernetes

Build and publish the image to your registry, then replace the image reference
in `deploy/kubernetes.yaml`. In the deployment namespace, provide a Secret
named `reviewbuddy-secrets` with the three environment keys above and create the
ConfigMap from your edited YAML.

```sh
kubectl create configmap reviewbuddy-config --from-file=config.yaml
kubectl apply -f deploy/kubernetes.yaml
```

The example mounts a persistent volume claim at `/data`. Expose the Service to
GitLab through your HTTPS Ingress or internal routing. Use one replica per data
directory. The replica owns the SQLite queue and runs its own process pool.
Restart the deployment after updating the ConfigMap or Secret.

## Review lifecycle and memory

- The webhook queues opens, reopens, new commits, target branch changes, and
  draft-state changes. The worker checks access to the target project and MR
  using the PAT. It skips inaccessible, closed, and draft MRs, then fetches
  `refs/merge-requests/<iid>/head` from the target project and checks out the
  exact SHA in a detached worktree backed by the project's persistent clone.
  GitLab fork refs work through the target project's webhook and repository.
- One coordinator claims jobs and polls a `ProcessPoolExecutor`.
  `review.max_concurrent_reviews` limits the whole pool (default 10), and
  `review.max_concurrent_reviews_per_project` caps each project's share
  (default 5). Distinct MRs in the same project use separate worktrees, and
  jobs for a single MR run in sequence. The global and project limits both
  apply when claiming jobs.
- The default prompt prioritizes actionable regressions, with Agno skills for
  correctness, defensive security, and compatibility. ReviewBuddy sends diff
  and relevant source text to the configured OpenAI model. Its code tools read
  tracked Git blobs and paths, and reviewing a change never runs project code.
- The worker validates inline positions and rechecks the MR revision before
  publishing. If GitLab rejects an inline position, it publishes a regular note
  with the file and line. SQLite persists the queue and publication plan.
  Published notes have hidden markers so a retry can resume a partial review.
- Failed reviews use exponential backoff for up to six attempts. After the last
  attempt, ReviewBuddy queues a GitLab comment with the commit and a sanitized
  reason. The comment can be retried independently and is skipped if the MR or
  revision is superseded or its review has since completed. Redeliver a failed
  webhook in GitLab to retry the review.
- `memory.sqlite3` stores Agno project entities using the GitLab instance,
  numeric namespace ID, and numeric project ID. The agent receives recent
  published review outcomes as historical context. The store records review
  verdicts and counts, while the repository cache keeps the source locally.
  [Agno Entity Memory](https://docs.agno.com/learning/stores/entity-memory)

## Architecture

- `domain/` defines projects, merge request revisions, findings, and the rules
  for validating findings and deciding whether a review is complete.
- `application/` runs the review and publication workflow through interfaces
  for the job queue, publication plans, project memory, code checkouts, and
  external services.
- `infrastructure/` implements those interfaces. `SqliteReviewRepository`
  persists jobs and publication plans, `SqliteProjectMemoryRepository`
  persists project memory, and `GitCheckout` handles source code clones.
  `ReviewTask` builds the service connections inside each child process.
- `interfaces/` receives webhook traffic. `bootstrap.py` wires the concrete
  adapters to the application and starts the coordinator.

Run the local review regression tests with `uv run --locked python -m unittest
discover -s tests`.
