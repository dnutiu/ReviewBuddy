# Test ReviewBuddy with Docker Compose

Run these steps from the repository root with Docker and Docker Compose
installed. Compose uses the checked-in [configuration.yaml](../configuration.yaml)
to poll GitLab every 60 seconds.

## 1. Prepare a GitLab test project

Add a dedicated service account or bot user to your test project with the
Developer role. Create a personal access token for that account with the
`api` scope. By default, ReviewBuddy scans open, non-draft merge requests in
active projects where the account is a member. For a first run, give it access
to just the test project. [GitLab service accounts](https://docs.gitlab.com/user/profile/service_accounts/)

## 2. Fill in `.env`

Create `.env` from the template if you do not already have one.

```sh
test -f .env || cp .env.example .env
```

Set these values in `.env`. Use the HTTPS URL of your GitLab instance, without
a project path or `/api/v4`.

```dotenv
GITLAB_URL=https://gitlab.example.com
GITLAB_TOKEN=your_gitlab_personal_access_token
OPENAI_API_KEY=your_openai_api_key
```

The example uses OpenAI. To use Anthropic, Google, or DeepSeek, update the
`model` section in `configuration.yaml` and set the matching API key in `.env`.
[Configuration examples for all providers](../README.md#choose-the-review-model)

Compose reads `.env` from the repository root and passes the configured values
to the running container. Git and the Docker build both ignore `.env`.
[Docker Compose environment files](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/#env-file)

## 3. Start ReviewBuddy

```sh
docker compose up
```

The logs appear in the terminal. The default setup uses outbound connections
to GitLab and the selected model provider and publishes no host ports. If you
have an older ReviewBuddy image, run `docker compose up --build` to rebuild it.

## 4. Check a review in GitLab

Open a merge request in the test project and mark it ready for review.
ReviewBuddy scans when it starts and again about every minute. The logs show
when polling queues a review. When the review finishes, look for a ReviewBuddy
summary on the merge request. Actionable findings appear as inline threads
where GitLab can place them. Push another commit to test repeat reviews.

Press `Ctrl+C` to stop the service. Run `docker compose down` to remove the
container. The named volume keeps the queue, review history, and repository
cache for the next run.
