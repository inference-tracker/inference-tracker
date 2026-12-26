# The list of calls, and the state

Contents: calls.json · calls.md · state.json

Saved in `.inference-tracker/` in the repo, never committed. The next run starts from `calls.json`, so the
same call keeps its name and nothing is searched twice.

## calls.json

Exactly this shape; a field that doesn't apply is `null`:

```json
{
  "version": 1,
  "found_on": "2026-01-15",
  "repo": "acme/photos-api",
  "branch": "main",
  "commit": "4f2c1e9",
  "calls": [
    {
      "name": "prompt-suggestions",
      "file": "app/services/prompts.py",
      "line": 108,
      "code": "result = await Runner.run(agent, prompt)",
      "function": "PromptService.suggest",
      "provider": "gcp.vertex_ai",
      "models": ["gemini-flash"],
      "kind": "text",
      "language": "python",
      "package": "openai-agents",
      "how_called": "OpenAI Agents SDK, OpenAI client pointed at Vertex",
      "starts_by": "request",
      "result": "direct",
      "who_for": "user",
      "feature": "make-a-photo",
      "calls_per_use": "1 to 3 agent turns",
      "account": "Vertex project photos-prod",
      "live": "live",
      "app_traffic": true,
      "tracked": "tracked",
      "status": "tracked",
      "note": null
    }
  ],
  "questions": [
    {
      "id": "Q1",
      "calls": ["daily-report"],
      "question": "The daily report runs with no user. Track it as the app's own cost, or leave it out?",
      "file": "app/reports/daily.py",
      "line": 40,
      "answers": ["Track it, with no user (recommended)", "Leave it out"],
      "answer": "Track it, with no user"
    }
  ]
}
```

- `line` and `code`: the line number and that line's text, copied from the file as you write the row (a
  call over several lines: the line it starts on).
- `name`: lowercase letters, digits and dashes, at most 63 characters (`report` refuses others): `workflow-toolbox`, not `workflow_toolbox`.
- `provider`: the name the providers list gives, else the provider's own name, lowercase.
- `models`: every model this line can send to, by the name the provider gets (`gpt-5-mini`, `fal-ai/flux/dev`).
  When the model is read from config or a database at runtime, list the ones it can be, if the repo shows
  them; else one entry saying where it's read (`from config: models.yaml`). Never a description of the code.
- `kind`: `text`, `image`, `video`, `audio`, `embedding`, `moderation` or `machine` (hosted GPU time). One
  value: when the model is picked at runtime, the kind it mostly produces, and `note` says it varies.
- `language`: the language of the file. `package`: the package that sends the request (`httpx` for raw HTTP).
- `starts_by`: what starts it: `request`, `job`, `webhook`, `schedule`, `script` or `another_call`.
- `result`: `direct`, `stream`, `queue_webhook`, `polled`, `database` or `inside_another_call`.
- `who_for`: `user`, `run` (a run with no user, like a scheduled job's), `parent` or `nothing`.
- `feature`: the feature its run names, or `null` for a call with none.
- `live`: `live`, `live_if_config`, `called_from_outside`, `maybe_dead` or `dead`. `app_traffic` is `false`
  for scripts, tests, evals and internal tools.
- `tracked`: `tracked`, `partly`, `not_tracked`, `recorded_wrong`, `recorded_by_hand` (the general call),
  `no_library_yet` (on-device) or `no_library_for_language`.
- `status`: `tracked`, `to_track`, `left_out` (on purpose, `note` says why) or `not_tracking` (dead, or
  another reason in `note`).
- `questions`: every question asked (`file` and `line` are `null` for a question about a whole repo), with the answer given (the person's words when they wrote their own).
  An answered question isn't asked again on the next run.

## calls.md

The same list for people: the date, repo, branch and commit; one line of totals; the calls in a table (what
it does, `file:line`, provider and model, who it's for, status), live ones first; then the questions and
their answers. Nothing in it that isn't in `calls.json`.

## state.json

Where the repo stands, for the product. Counts, names, providers and models only: no code, no file
contents, no keys.

```json
{
  "version": 1,
  "repo": "acme/photos-api",
  "branch": "main",
  "commit": "4f2c1e9",
  "checked_at": "2026-01-15T10:20:00Z",
  "library": "inference-tracker>=0.16,<1",
  "state": "needs_updating",
  "behind": ["no_repo_name"],
  "pull_request": "https://github.com/acme/photos-api/pull/42",
  "calls": { "live": 6, "tracked": 6, "to_track": 0, "left_out": 1, "without_user": 0 },
  "open_questions": 0,
  "names": [{ "name": "prompt-suggestions", "provider": "gcp.vertex_ai", "models": ["gemini-flash"], "kind": "text", "status": "tracked" }],
  "notes": []
}
```

- Two moments: `state` and `behind` are the merge branch as this run found it; `calls` and `names` are the
  code once this run's pull request is merged (with no pull request, the same as the branch).
- `state`: where the merge branch stands, the same five as step 2: `not_tracked`, `needs_updating`,
  `tracked`, `nothing_to_record` or `no_ai_calls`. A pull request waiting doesn't change it: that's `pull_request`.
- `behind`: when `needs_updating`, each of `old_library`, `own_sending_code`, `no_repo_name`,
  `calls_without_user`, `new_calls`, `process_not_started`. Otherwise empty.
- `pull_request`: the open one this run opened or found, or `null`.
- `calls.without_user`: live calls recorded with neither a user nor a parent that leads to one.
- `notes`: providers the library doesn't cover yet, and where a provider's docs disagreed with the
  providers list, one short line each. No code.
