<p align="center">
  <img src="docs/assets/reviewbuddy-logo.png" alt="ReviewBuddy logo" width="192" height="192">
</p>

<h1 align="center">ReviewBuddy</h1>

ReviewBuddy is a self-hosted GitLab merge request reviewer powered by LangChain,
LangGraph, and DeepAgents.
It checks the exact diff, reads related source files, and posts
actionable findings as inline GitLab threads. Each review includes a summary,
and clean reviews can optionally be approved.

When a fix fits on adjacent added lines, ReviewBuddy can include a code
replacement that developers can apply from the thread with **Apply suggestion**.

[Test ReviewBuddy with Docker Compose](docs/user-guide.md) using the default
`configuration.yaml` and your credentials in `.env`.

## Demo merge requests

![ReviewBuddy's GitLab review showing an inline finding, a suggested fix, and a review summary](docs/assets/demo.png)

- A clean review of the severity breakdown in GitLab review summaries.
  [MR !1](https://gitlab.nuculabs.dev/dnutiu/reviewbuddy/-/merge_requests/1)
- One high-severity inline finding for a change that drops earlier findings on
  the same file. [MR !2](https://gitlab.nuculabs.dev/dnutiu/reviewbuddy/-/merge_requests/2)
- Eight inline findings across polling, review validation, and publication.
  [MR !3](https://gitlab.nuculabs.dev/dnutiu/reviewbuddy/-/merge_requests/3)

MRs !2 and !3 contain intentional defects and passed GitLab CI.

## Configure GitLab and the reviewer

1. Use `configuration.yaml` for the default polling settings. Set the GitLab
   instance URL via `GITLAB_URL` in Compose or `gitlab.url` in the YAML. The file
   also defines the model, system prompt, review instructions, and review
   limits. Restart the service after editing it.
2. Create a dedicated GitLab service account and a personal access token with
   the `api` scope. Add the account to the projects or groups it should review
   with the Developer role. The service uses this PAT for Git over HTTPS and the
   GitLab API. Approval eligibility follows each project's GitLab rules.
   On installations without service accounts, use a dedicated bot user with the
   same project access.
   [GitLab service accounts](https://docs.gitlab.com/user/profile/service_accounts/)
3. Inject `GITLAB_TOKEN` and the selected model's API key as environment variables. Webhook
   mode also requires a separate random `GITLAB_WEBHOOK_TOKEN`. Docker Compose
   accepts them from the shell or an ignored `.env` file. Pydantic Settings
   loads the non-secret settings from YAML.

### Choose the review model

Replace the `model` section in `configuration.yaml` with one of the examples
below. Set the provider's environment variables in `.env` for Docker Compose
or in the service environment for a local run. `timeout_seconds` defaults to 90.
All providers accept optional `context_tokens` and `max_output_tokens` settings
in `configuration.yaml` (or `MODEL__CONTEXT_TOKENS` / `MODEL__MAX_OUTPUT_TOKENS`
in the environment). When `context_tokens` is set, ReviewBuddy passes it as
`num_ctx` for Ollama and rejects diffs whose prompt exceeds the configured
context window immediately with a `Diff too large` failure comment on the MR.
Choose a model that supports function calling so ReviewBuddy can read files
from the merge request.

For OpenAI, Anthropic, Google, Google Vertex AI, DeepSeek, xAI, OpenRouter, and
Azure OpenAI, `reasoning_effort` can be `low`, `medium`, or `high` when the
selected model supports that level. Omit it to use the provider's default.
Ollama, Mistral, and AWS Bedrock use the selected model's reasoning defaults.

#### OpenAI

Set `OPENAI_API_KEY` to use GPT-6 Luna, the model in the default configuration.
[GPT-6 Luna model reference](https://developers.openai.com/api/docs/models/gpt-6-luna)

```yaml
model:
  provider: openai
  id: gpt-6-luna
  reasoning_effort: medium
```

#### Anthropic

Set `ANTHROPIC_API_KEY` to use Claude Opus 5.5.
[Claude model IDs](https://platform.claude.com/docs/en/about-claude/models/overview)

```yaml
model:
  provider: anthropic
  id: claude-opus-5-5
  reasoning_effort: medium
```

#### Google

Set `GOOGLE_API_KEY` from a paid Gemini API project to use Gemini 4 Neon.
[Gemini 4 Neon model reference](https://aistudio.google.com/docs/models/gemini-4-neon)

```yaml
model:
  provider: google
  id: gemini-4-neon
  reasoning_effort: medium
```

#### Google Vertex AI

Set `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION` (for example `global` or
`us-central1`) and authenticate with Google Cloud Application Default
Credentials (Workload Identity, GCE/GKE metadata, `gcloud auth application-default login`,
or a mounted service account JSON key referenced by
`GOOGLE_APPLICATION_CREDENTIALS`). ReviewBuddy routes Gemini models through
LangChain's `ChatGoogleGenerativeAI` Vertex AI backend (`vertexai=True`) and
`claude-*` model IDs through `ChatAnthropic` backed by `anthropic.AnthropicVertex`.
[Vertex AI Gemini models](https://cloud.google.com/vertex-ai/generative-ai/docs/models)

```yaml
model:
  provider: google-vertex
  id: gemini-4-neon
  reasoning_effort: medium
```

#### DeepSeek

Set `DEEPSEEK_API_KEY` to use `deepseek-flash` or `deepseek-v4-pro`.
DeepSeek treats `medium` as `high`, which is also its default effort.
By default, ReviewBuddy configures DeepSeek with `context_tokens: 1000000` (1M)
and `max_output_tokens: 393216` (384K API maximum for `deepseek-v4-pro`);
override either value in `configuration.yaml` if using a model with lower limits.
[DeepSeek model IDs](https://api-docs.deepseek.com/) and
[thinking effort](https://api-docs.deepseek.com/guides/thinking_mode/)

```yaml
model:
  provider: deepseek
  id: deepseek-v4-pro
  reasoning_effort: high
  context_tokens: 1000000
  max_output_tokens: 393216
```

#### Ollama

Run `ollama pull gpt-oss:20b` on the machine running Ollama. A local Ollama
server needs no API key and defaults to `http://localhost:11434`. With Docker
Desktop and Ollama on the host, set `OLLAMA_HOST=http://host.docker.internal:11434`
in `.env`. For other deployments, set `OLLAMA_HOST` to the server URL reachable
from ReviewBuddy. [Ollama model reference](https://ollama.com/library/gpt-oss)

```yaml
model:
  provider: ollama
  id: gpt-oss:20b
  timeout_seconds: 180
```

For large merge requests, configure enough context on the Ollama server for
the patch, instructions, and tool results.
[Ollama context length](https://docs.ollama.com/context-length)

#### Mistral

Set `MISTRAL_API_KEY` to use Mistral Large.
[LangChain Mistral integration](https://docs.langchain.com/oss/python/integrations/chat/mistralai)

```yaml
model:
  provider: mistral
  id: mistral-large-latest
```

#### xAI

Set `XAI_API_KEY` to use Grok 4.5.
[LangChain xAI integration](https://docs.langchain.com/oss/python/integrations/chat/xai)

```yaml
model:
  provider: xai
  id: grok-4.5
```

#### AWS Bedrock

Set `AWS_DEFAULT_REGION` (for example, `us-east-1`) or use a region from your
local AWS profile. ReviewBuddy also accepts `AWS_REGION` for an explicit
region override. Boto3 uses its standard credential chain, including local
AWS profiles and workload IAM roles. With Compose, you can pass
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `.env`, plus
`AWS_SESSION_TOKEN` for temporary credentials. The AWS identity needs
`bedrock:InvokeModel` for the selected model or inference profile.
[Boto3 credentials](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html)
[Amazon Nova Pro model and region IDs](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-pro.html)

```yaml
model:
  provider: aws-bedrock
  id: amazon.nova-pro-v1:0
```

#### OpenRouter

Set `OPENROUTER_API_KEY` and use the full model ID from the OpenRouter catalog.
The selected route must support tool calling and structured outputs.
[GPT-5 Mini on OpenRouter](https://openrouter.ai/openai/gpt-5-mini)

```yaml
model:
  provider: openrouter
  id: openai/gpt-5-mini
  reasoning_effort: medium
```

#### Azure OpenAI

Set `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` (for example,
`https://your-resource.openai.azure.com`). Set `id` to your exact Azure
deployment name. `AZURE_OPENAI_API_VERSION` defaults to `2024-10-21`.
[LangChain Azure OpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/azure_chat_openai)

```yaml
model:
  provider: azure-openai
  id: my-gpt-4-1-mini-deployment
```

#### Override the provider in Docker Compose

`MODEL__PROVIDER` and `MODEL__ID` override the YAML values, including in
Compose. For example, add these values to `.env` to select DeepSeek.

```dotenv
MODEL__PROVIDER=deepseek
MODEL__ID=deepseek-flash
DEEPSEEK_API_KEY=your_deepseek_api_key
```

Compose also accepts the legacy `OPENAI_MODEL` variable as a fallback
for `MODEL__ID`. Remove that variable from `.env` when switching providers
through YAML.

### Connect MCP servers

Add a top-level `mcp_servers` mapping to `configuration.yaml` and restart
ReviewBuddy. Each named server gives the review agent additional tools, such as
looking up Jira acceptance criteria, checking public API documentation, or
querying an internal service for business rules. Use lowercase letters, digits,
and hyphens for server names, starting with a letter. An empty mapping disables MCP.

```yaml
mcp_servers:
  atlassian:
    transport: streamable-http
    url: https://mcp.atlassian.com/v2/mcp
    headers:
      Authorization: 'Bearer ${ATLASSIAN_MCP_API_KEY}'
    include_tools:
      - getAccessibleAtlassianResources
      - getJiraIssue

  web-search:
    transport: stdio
    command: npx
    args: ['-y', '@brave/brave-search-mcp-server', '--transport', 'stdio']
    env:
      BRAVE_API_KEY: '${BRAVE_API_KEY}'
    include_tools: [brave_web_search]
    timeout_seconds: 30

  business-rules:
    transport: streamable-http
    url: https://rules.example.com/mcp
    headers:
      Authorization: 'Bearer ${BUSINESS_MCP_TOKEN}'
    include_tools: [get_business_rule, validate_business_rule]
```

- The Atlassian example uses a service account API key. Enable API token
  authentication in Atlassian Administration and grant Jira read access,
  including the scopes required by Atlassian. The service can also use an
  access token obtained externally and supplied in the `Authorization` header.
  [Atlassian service account authentication](https://support.atlassian.com/atlassian-ai-gateway/docs/authenticate-with-a-service-account/)
- The Brave example requires Node.js and `npx` where ReviewBuddy runs. The
  default ReviewBuddy image has no Node.js runtime. In Docker, you can run Brave
  as a separate HTTP MCP service and configure its URL with `streamable-http`.
  [Brave Search MCP server](https://github.com/brave/brave-search-mcp-server)
- Replace the business rules URL and tool names with those advertised by your
  service. For a legacy SSE server, use `transport: sse` and its SSE endpoint URL.

`headers` and stdio `env` values expand `${VARIABLE}` from the ReviewBuddy
process environment. For Compose, declare each referenced variable under the
`reviewbuddy` service's `environment` in an override file, for example
`ATLASSIAN_MCP_API_KEY: ${ATLASSIAN_MCP_API_KEY}`, and keep the value in `.env`.
For Kubernetes, inject the variables from a Secret. Keep credentials out of the
YAML. Choose service accounts with read-only permissions and list the tools you
want the reviewer to use. Omitting `include_tools` exposes every tool the server
advertises. MCP servers receive the arguments the agent sends, and tool results
can reach the model provider and appear in review findings.

ReviewBuddy uses the configured servers for every reviewed project and closes
the connections after each review. MCP calls share `review.max_tool_calls` with
repository tools. The per-server `timeout_seconds` defaults to 15 and applies to
setup and to each tool call. If setup fails or an allowlisted tool is missing,
the review job follows its normal retry flow.

### Customize review skills

ReviewBuddy ships five default skills directly in `skills/`
(`review-correctness`, `review-security`, `review-compatibility`,
`review-testing`, and `review-structure`). You have full control over this
directory: edit or remove any default skill, or add a new skill in its own
folder under `skills/`. For example, create
`skills/review-api-conventions/SKILL.md` with these contents.

```markdown
---
name: review-api-conventions
description: Check API changes against the team's response conventions.
---

Check that new list endpoints follow the pagination convention used by adjacent
endpoints.
```

The `name` must match the folder name. ReviewBuddy loads skills read-only
through DeepAgents `SkillsMiddleware` for each review (progressive disclosure
via the `load_skill` tool, with its own call budget separate from
`review.max_tool_calls`, and without executing scripts). Mount skills only from
trusted sources so review instructions cannot be tampered with.

Compose mounts `./skills` read-only at `/etc/reviewbuddy/skills`. Set
`REVIEWBUDDY_SKILLS_DIR=./my-review-skills` in `.env` to mount another existing
host directory, then run `docker compose up -d` to apply the mount. You can edit,
add, or remove files in the mounted directory without rebuilding the image.

For plain Docker or Kubernetes, mount your skills directory read-only at
`/etc/reviewbuddy/skills` and set `REVIEWBUDDY_SKILLS_DIR` to that path in the
container environment (if unset, the container falls back to `/app/skills`). For
local runs, ReviewBuddy loads `./skills` by default or uses
`REVIEWBUDDY_SKILLS_DIR` when set.

### Webhook mode

Set `gitlab.mode: webhook` and make the server reachable from GitLab over HTTPS.
When upgrading an existing webhook deployment, set the mode explicitly in
your configuration file. Create a webhook for **Merge request events** in each
project, or use a group webhook where your GitLab tier supports it. Point it at
`https://<reviewbuddy-host>/webhooks/gitlab` and set **Secret token** to
`GITLAB_WEBHOOK_TOKEN`. [GitLab group webhooks](https://docs.gitlab.com/user/project/integrations/webhooks/#group-webhooks)

### Polling mode

```yaml
gitlab:
  url: https://gitlab.example.com
  mode: polling
  poll_interval_seconds: 60
  poll_project_ids: []
```

Polling starts with an immediate scan and repeats at the configured interval.
The first scan includes existing open, non-draft merge requests. Leave
`poll_project_ids` empty to discover active projects where the service account
has membership, or specify numeric project IDs to limit the scope. Polling
queues each ready diff once, including across restarts. The health endpoint
listens on loopback. ReviewBuddy needs outbound access to GitLab and the
selected model provider. [GitLab Projects API](https://docs.gitlab.com/api/projects/#list-all-projects)

If upgrading a single-project deployment, keep its existing `gitlab.project_id`
for the first startup so ReviewBuddy can import the queued jobs and publication
state. The legacy setting serves only this migration and can be removed afterward.

The default clean outcome is a comment. Set `review.auto_approve: true` to also
approve a clean review. GitLab receives the exact reviewed SHA with the approval.
Enable GitLab's approval reset on push if approvals should apply only to the
latest revision. Binary and Git LFS changes, unavailable diffs, and other review
limits suppress automatic approval. [GitLab approvals API](https://docs.gitlab.com/api/merge_request_approvals/#approve-merge-request)

## Run with Docker

Follow the [Docker user guide](docs/user-guide.md) for a test run.
The default Compose setup publishes no host ports. For webhook mode, set
`gitlab.mode: webhook` and use the overlay to publish port 8000.

```sh
docker compose -f compose.yaml -f compose.webhook.yaml up --build -d
```

Compose mounts `configuration.yaml` read-only and stores the clone cache, work
queue, and project memory in the `reviewbuddy-data` volume at `/data`. To keep an
existing config file, set `REVIEWBUDDY_CONFIG_FILE=./config.yaml` in `.env`.
With plain Docker, mount persistent storage at `/data` and provide
`/data/config.yaml`, or set `REVIEWBUDDY_CONFIG` to a separate mounted config
file. The container runs as UID/GID 10001, which needs write access to the
data mount.

For local development on Linux or macOS with Git, set
`REVIEWBUDDY_CONFIG=configuration.yaml` and run `uv run --locked reviewbuddy`.
Local state defaults to `./data`.
`REVIEWBUDDY_DATA_DIR` and `REVIEWBUDDY_PORT` override the data directory and
HTTP port. The default port is 8000. `REVIEWBUDDY_HOST` sets the bind address
in webhook mode.

## Run on Kubernetes

Build and publish the image to your registry, then replace the image reference
in `deploy/kubernetes.yaml`. In the deployment namespace, provide a Secret
named `reviewbuddy-secrets` with `GITLAB_TOKEN` and any credentials required
by the selected provider. Include `GITLAB_WEBHOOK_TOKEN` for webhook mode.
Set provider connection variables such as `AZURE_OPENAI_ENDPOINT` in the
deployment environment. Create the ConfigMap from your edited YAML.

```sh
kubectl create configmap reviewbuddy-config --from-file=config.yaml=configuration.yaml
kubectl apply -f deploy/kubernetes.yaml
```

The example mounts a persistent volume claim at `/data` and runs health probes
inside the container. For webhook mode, apply `deploy/webhook-service.yaml`
and expose the Service through an HTTPS Ingress or internal routing. Use one
replica per data directory. The replica owns the SQLite queue and runs its own
process pool.
Restart the deployment after updating the ConfigMap or Secret.

## Verify changes

GitLab CI runs the Python suites, Lean proofs, and TLA+ model checks in parallel.
See the [verification guide](verification/README.md) for local commands and the
properties they check.

## Review related merge requests

Link related merge requests anywhere in the description of the MR that should
receive the report. ReviewBuddy recognizes GitLab shorthand such as `!42`,
`backend!87` for a project in the same namespace, and `platform/backend!87`.
It also recognizes merge request URLs from the configured GitLab instance,
including Markdown links. You can link up to eight companions. All participating
MRs should be open and ready for review.

ReviewBuddy checks the pinned diffs and source files together using a two-stage
LangGraph workflow (parallel per-MR contract extraction via `Send` followed by
cross-MR synthesis and deterministic citation verification) and posts one
advisory compatibility report on the declaring MR. A finding cites both sides of the
mismatch. The report identifies missing references and gaps in coverage.
Individual merge requests receive their usual reviews and approval decisions.
Set `review.workflow.compatibility_two_stage: false` (or
`REVIEW__WORKFLOW__COMPATIBILITY_TWO_STAGE=false`) to fall back to a single
compatibility call over all diffs.

For cross-project reviews, give the service account access to all participating
projects and list their GitLab project IDs together in a group:

```yaml
review:
  compatibility:
    allowed_project_groups:
      - [42, 84, 105, 117, 129]
      - [210, 225]
```

Any project in a group can host a report that uses evidence from other projects
in that group. The order of IDs is irrelevant, so `[1, 2, 3]` and `[3, 2, 1]`
define the same group. When groups overlap, two projects can share evidence if
they appear together in at least one group. Link the specific MRs to review in
the description of the MR that should receive the report.

If upgrading from `allowed_project_pairs`, replace that setting with
`allowed_project_groups`. Each list grants access in both directions.

Polling refreshes explicitly linked companions even if their projects are outside
the polling list. In webhook mode, configure merge request events for every
participating project so pushes, retargeting, and state changes refresh the report.
Remove the MR references to mark the report inactive.

## Review lifecycle and memory

- Webhooks queue opens, reopens, new commits, target branch changes, and
  draft-state changes. Polling discovers current ready diffs instead. The
  worker checks access to the target project and MR
  using the PAT. It skips inaccessible, closed, and draft MRs, then fetches
  `refs/merge-requests/<iid>/head` from the target project and checks out the
  exact SHA in a detached worktree backed by the project's persistent clone.
  GitLab fork refs work through the target project's repository.
- One coordinator claims jobs and polls a `ProcessPoolExecutor`.
  `review.max_concurrent_reviews` limits the whole pool (default 10), and
  `review.max_concurrent_reviews_per_project` caps each project's share
  (default 5). Distinct MRs in the same project use separate worktrees, and
  jobs for a single MR run in sequence. The global and project limits both
  apply when claiming jobs.
- APScheduler checks the local Git cache daily at 03:00 UTC in polling and
  webhook mode. It removes clones for projects without a new GitLab merge
  request in the last 30 days and skips active checkouts. Set
  `review.repository_retention_days` in YAML or
  `REVIEW__REPOSITORY_RETENTION_DAYS` in the service environment to change
  the retention period.
- The default prompt prioritizes actionable regressions, with DeepAgents skills
  for correctness, defensive security, compatibility, test coverage, and code
  structure. ReviewBuddy sends diff
  and relevant source text to the configured model provider. Its code tools read
  tracked Git blobs, paths, and diff hunks (`read_file`, `list_files`, and
  `read_patch`), and reviewing a change never runs project code. Inside the
  LangChain/LangGraph adapter, each review runs as a stateless LangGraph
  `StateGraph`: after the primary
  reviewer completes, ReviewBuddy deterministically checks finding line anchors
  and suggestion ranges and, when candidate findings exist and
  `review.workflow.verify_findings` is `true` (default), runs a conditional
  verification step (`review.workflow.max_verify_tool_calls`, default `12`) to
  filter false positives and re-anchor invalid lines or suggestions. Clean
  reviews with zero findings skip verification and take one model call. Set
  `REVIEW__WORKFLOW__VERIFY_FINDINGS=false` or `review.workflow.verify_findings: false`
  to disable the verification pass. Large diffs
  are split into bounded parts sized from `model.context_tokens` (capped by
  `review.max_patch_bytes` per part, 2 MB per file, and 10 parts per MR). Each
  part runs in a fresh agent context, saves and publishes its findings in
  `review_chunks`, and passes a short digest of prior findings to the next part.
- The worker validates inline positions and rechecks the MR revision before
  publishing. If GitLab rejects an inline position, it publishes a regular note
  with the file and line. SQLite persists the queue, per-part chunk plans, and
  the final publication plan. Published notes have hidden markers so a retry
  can resume a partial review without re-running completed parts.
- Failed reviews use exponential backoff for up to six attempts. Each retry asks
  the configured model for a concise, complete JSON result. After the last
  attempt, ReviewBuddy queues a GitLab comment with the commit and a sanitized
  reason. The comment can be retried independently and is skipped if the MR or
  revision is superseded or its review has since completed. Redeliver a failed
  webhook in GitLab to retry the review.
- `memory.sqlite3` stores per-project review history records keyed by the GitLab
  instance, numeric namespace ID, and numeric project ID. The agent receives
  recent published review outcomes as historical context. The store records
  review verdicts and counts (keeping backward compatibility with existing
  `project_memory` JSON records), while the repository cache keeps the source
  locally.

## Architecture

- `domain/` defines projects, merge request revisions, findings, and the rules
  for validating findings and deciding whether a review is complete.
- `application/` runs the review and publication workflow through interfaces
  for the job queue, publication plans, project memory, code checkouts, and
  external services.
- `infrastructure/` implements those interfaces. `SqliteReviewRepository`
  persists jobs and publication plans, `SqliteProjectMemoryRepository`
  persists project memory, `GitCheckout` handles source code clones,
  `llm_models.py` builds the 11 LangChain provider models, `skills.py` loads
  read-only review skills via DeepAgents `SkillsMiddleware`, and
  `LangChainReviewEngine` orchestrates multi-step LangGraph `StateGraph`
  workflows (`langgraph_workflows.py`) for finding verification and two-stage
  compatibility analysis.
  `ReviewTask` builds the service connections inside each child process.
- `interfaces/` serves health checks and webhooks. `bootstrap.py` wires the
  concrete adapters to the application, starts the coordinator, and starts the
  GitLab poller in polling mode.

Run the full test suite with `uv run --locked pytest`. To run one group, pass
`tests/unit` or `tests/integration`. Integration tests use temporary Git
repositories, SQLite databases, and local worker processes. GitLab and model
responses are simulated, so the suite runs without Docker or service credentials.
