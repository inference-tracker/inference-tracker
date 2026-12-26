# Changelog

## 0.16.0

- The `anthropic` package is recorded by `init()`: every client (Anthropic's API, Bedrock, Vertex AI, Foundry, and
  through AWS and Google Cloud), sync and async, streams, tools and message batches.
- `python -m inference_tracker run <command>` turns tracking on with no line in the app. It reads
  `INFERENCE_TRACKER_DSN`, and does nothing without it.
- `inference_tracker.asgi.Middleware` (FastAPI, Starlette), `inference_tracker.django.middleware` and
  `inference_tracker.flask.track(app)` give every request a run of its own and its signed-in user; `set_user()` says
  who it is where sign-in is checked.
- `@context(...)` works above an async function too. `context()` takes `customer_id`, the company a user belongs to, and
  `group_id`, the longer job or conversation a run is part of.
- `output()` records what a run made, and whether it reached the user.
- `init(content=True)` or `INFERENCE_TRACKER_CONTENT=1` keeps what was sent and what came back, up to 64 KB each,
  without files, headers or keys. Off by default.
- A process forked on macOS no longer stops when its first records are sent.

## 0.15.0

- `context()` takes `run_id` (`task_id` still works), `feature` and the app's own `properties`.

## 0.14.0

- RunPod jobs are recorded.
