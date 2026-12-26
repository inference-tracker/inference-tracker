# inference-tracker

Per-user inference cost for AI apps.

A small Python library that records each inference call (each call to an AI model) where the app
makes it: who it was for, which provider and model, the provider's request id, and how long it
took. The provider's bill says how much was spent; the record says who it was for. It reads what is
useful for that, not the whole input or output: prompts, images and outputs aren't read for their own sake.
A failed call keeps its error message, as the provider wrote it, which may quote what was sent (a refusal
can repeat the prompt).

Python 3.10 or newer, no other packages needed.

## Setup

```
pip install "inference-tracker>=0.16,<1"
```

Then one line at startup, with the string you get when you make a key (the address, with the key in it):

```python
import inference_tracker

inference_tracker.init("https://<key>@<host>", environment="prod", repo="acme/photos-api")
```

That's all: `init()` attaches to the SDKs the app uses (openai, anthropic, google-genai, LiteLLM, fal_client, and
plain `httpx`, `requests` and `aiohttp` sessions to fal, eachlabs, Pruna, Modal, RunPod and OpenAI), so every client is tracked,
wherever and whenever it's made. Nothing to wrap.

The key can only send records, so it may be written in the code of a private repo. Set
`INFERENCE_TRACKER_DSN` to replace the whole string without changing the code (a public repo sets it
there and calls `init()` with nothing). No other variable changes where records go. Without a string,
nothing is sent and every call below does nothing: no answer is read, no body parsed.
`INFERENCE_TRACKER_ENVIRONMENT` fills in the environment when it isn't passed. `repo` is the GitHub repository
this code lives in (`owner/name`): it goes with every batch, so the product shows which repo is recording
(`INFERENCE_TRACKER_REPO` when it isn't passed; without one, the deploy host's service name is sent as a hint). Pass `attach=False` to
wrap clients yourself instead (below).

### With no line in the app

```
INFERENCE_TRACKER_DSN="https://<key>@<host>" python -m inference_tracker run uvicorn app:app
```

It runs the command as it is, with `init()` called before the app's first line, in every Python process the command
starts (gunicorn's and uvicorn's workers too). The environment says the rest: `INFERENCE_TRACKER_ENVIRONMENT`,
`INFERENCE_TRACKER_REPO`. Without `INFERENCE_TRACKER_DSN` the command runs untracked, and nothing here can stop it
from starting. Where the process freezes after the response (below), use `init(..., background=False)` in the code.

### More about init()

The older form, `init(url=..., key=..., app=...)`, still works, with `INFERENCE_TRACKER_URL`,
`INFERENCE_TRACKER_KEY` and `INFERENCE_TRACKER_APP` winning over it as before.

`init()` can be called at startup or at the start of every request, from any number of threads at
once: called again with the same values, it returns the client already running and does nothing else.
So there is no need for a "started" flag of your own (a flag set before `init()` returns lets a
request that comes meanwhile run without a client).

Records are sent in the background every few seconds. Some hosts freeze the process as soon as the
response is sent (Cloud Functions, Lambda, Cloud Run by default). There, use
`init(..., background=False)` and `context(..., flush=True)`, which sends the records when the
block ends.

That flush runs in your request, so it is kept short:

- Only the outermost `context(flush=True)` block flushes; blocks inside it don't.
- It gives up after `flush_timeout` seconds (1 by default), and never waits on a busy ingest server
  (a 429, a Retry-After, a retry): records that didn't go stay queued and go with the next flush.
- After a flush that didn't get everything through, flushes are skipped for `flush_pause` seconds
  (60 by default), so a slow or down server costs one request a second, not every request.

```python
inference_tracker.init(..., background=False, flush_timeout=1.0, flush_pause=60)
```

The background thread, and `inference_tracker.shutdown()` (run when the process exits), still retry
with growing waits.

Say who the work is for and what it does where it starts. Every tracked call inside the block gets them:

```python
with inference_tracker.context(user_id=uid, feature="review-contract", run_id=job.id):
    ...
```

A run is one use of a feature: one contract reviewed. `feature` and `run_id` are new in 0.15; before that
`run_id` was called `task_id`, which still works.

Anything else worth grouping or filtering by goes in `properties`, with names you choose:

```python
with inference_tracker.context(properties={"contract_type": "NDA", "pages": 12}):
    ...
```

Values are text, numbers, true or false (up to 50, text cut to 256 characters); lists and objects are left out.
Blocks nest: an inner block adds its properties to the outer ones, and the same name replaces the outer value.
Don't put anything secret in them.

A call made by another call names that call as its parent, by provider and the provider's request
id, the way the bill knows it. The server finds the user and run by walking up the parents, so
code that only knows its parent doesn't need them:

```python
with inference_tracker.context(parent_provider="fal", parent_request_id=rid):
    ...
```

Calls aren't named in the code. Each record carries the app's functions that made it, nearest first
(`code.functions`), which tells apart two places that use the same model; names are given in the
product. A name already set with `context(call_name="prompt-suggestions")` keeps working.

A result read later, somewhere else, keeps the name its call was made with.

### The user, from sign-in

In a web app, one line gives every request a run of its own and its signed-in user:

```python
app.add_middleware(inference_tracker.asgi.Middleware)     # FastAPI, Starlette, any ASGI app

MIDDLEWARE = [..., "inference_tracker.django.middleware"]  # Django, after AuthenticationMiddleware

inference_tracker.flask.track(app)                         # Flask
```

The user is who the framework says is signed in: `request.user` in Django and Starlette (or `request.state.user`),
Flask-Login's `current_user` or `g.user` in Flask. It's read when the first call is made. Where that isn't enough,
say it where sign-in is checked:

```python
async def signed_in(token: str = Depends(oauth2)):
    user = await check(token)
    inference_tracker.set_user(user.id, customer_id=user.organization_id)
    return user
```

or pass `user=`, a function that finds it: given the request in ASGI apps, nothing in Flask. `customer_id` is the
company or account the user belongs to; `context(customer_id=..., group_id=...)` takes it too, with `group_id` for the
longer job or conversation the run is part of.

A route names its feature. Without one its calls have none: a name is never made up from the address.

```python
@app.post("/contracts/{id}/review")
@inference_tracker.context(feature="review-contract")
async def review(id: str): ...
```

What `context()` sets inside a request wins over the request's. Streamed answers and background tasks are covered.

## What a run made

```python
inference_tracker.output("photo_2", type="image", url=photo.url, delivered=True)
inference_tracker.output("answer", text=answer)
inference_tracker.output("photo_3", type="image", url=photo.url, delivered=False)  # made, but never shown
```

The first argument is your own id for the result, one that never changes. The run is the current one, or `run_id`.
`type` is `text`, `image`, `video`, `audio` or `file`. A file is its address (`https://`, up to 4,000 characters),
never its bytes; a text is sent up to 64 KB. `delivered` says whether it reached the user: leave it out if the app can't
tell. Sending again for the same id updates it: what's left out stays. `created_at` is in seconds since 1970.

## What was sent and what came back

Off by default. To keep each call's input and output on its record:

```python
inference_tracker.init(DSN, content=True)  # or INFERENCE_TRACKER_CONTENT=1
```

`INFERENCE_TRACKER_CONTENT=0` turns it off again whatever the code says. Each side is kept up to 64 KB, the longest
texts losing their middle first. Files are left out, with a note of their type and size
(`[file left out: image/png, 1200000 bytes]`). Headers are never read, and keys and passwords are taken out. A record
written to the log because it couldn't be sent has no content.

## Two projects in one app

Some calls can go to another project, with that project's key:

```python
inference_tracker.init(DSN, projects={"support": SUPPORT_DSN})

with inference_tracker.context(project="support", run_id=ticket.id):
    ...
```

`INFERENCE_TRACKER_DSN_SUPPORT` (the name in capitals, other characters as `_`) replaces the string passed for
that project. A call in a project without a string is not sent at all, never with another project's key; the
log says so once. A finish goes where its start went.

## Wrapping clients yourself

`init()` already tracks the clients below. The `track()` wrappers in each section stay for code written
before 0.9.0 and for `init(..., attach=False)`; a wrapped client is still recorded once.

## fal

Without `init()`'s tracking, wrap the client once, then call it as before.

```python
import fal_client
import inference_tracker

client = inference_tracker.fal.track(fal_client.AsyncClient(key=FAL_KEY))

handle = await client.submit("fal-ai/kling-video/v2.6/pro/motion-control", arguments=args)
result = await handle.get()
```

Recorded: `submit`, `subscribe`, `run`, and getting or cancelling a result (`handle.get()`,
`handle.cancel()`, `client.result(...)`, `client.cancel(...)`). Everything else (`upload`,
`status`, `stream`...) passes through untouched. Tracking never raises an error and never changes
the call.

When fal sends the result to a webhook, record the finish in the webhook handler:

```python
inference_tracker.fal.webhook(request_json)  # the body fal posts: request_id, status, payload
```

### Workflows

Submit a fal workflow with the envelope header, and its result comes back as `{output, nodes}`,
with the request id of each step. Each step is then recorded too, with the run as its parent:
from the webhook body, or from the result when it is fetched here (`get()`, `result()`,
`subscribe()`). The app reads its output from `output`.

```python
handle = await client.submit(
    "workflows/ACME-COMPUTE/prod-myapp-video",
    arguments=args,
    webhook_url=hook_url,
    headers={inference_tracker.fal.WORKFLOW_ENVELOPE_HEADER: "true"},
)
...
inference_tracker.fal.webhook(request_json)  # the run's finish, and one record per step
```

When a run fails, the step that failed is recorded with fal's error code and message. A step that fell
back to another model also gets a record for the model that failed, with fal's reason.

### Our own fal apps

Our own fal apps make calls of their own. In the endpoint, `inside(self)` makes the request the app
is serving the parent of every tracked call in the block:

```python
@fal.endpoint("/")
async def generate(self, input: Input) -> Output:
    with inference_tracker.fal.inside(self):
        return await self._inference(input)
```

The request id comes from fal's `self.current_request`. Without one (the app runs outside fal), the
block does nothing.

### fal over HTTP

For calls made with plain HTTP instead of `fal_client` (or from a subclass of its clients):

```python
http = inference_tracker.fal.track_http(httpx.Client())  # or httpx.AsyncClient, requests.Session,
                                                         # a fal_client.SyncClient (subclasses too)
```

A submit to `queue.fal.run` is a "start", fetching the result a "finish", a call to `fal.run` one
record. A submit or `fal.run` call that gets no answer at all (a timeout, a refused connection) is
one record with the exception's class name and no request id: fal may have run it. Other addresses
pass through untouched. Use `track()` or `track_http()` on a client, not both.

## OpenAI and Azure (the `openai` package)

```python
from openai import OpenAI
import inference_tracker

client = inference_tracker.openai.track(OpenAI(api_key=...))
response = client.responses.parse(model="gpt-5.4-mini", input=..., text_format=...)
```

Works the same for `AsyncOpenAI`, `AzureOpenAI`, and an `OpenAI` client pointed at Azure AI Foundry
(`base_url="https://<resource>.services.ai.azure.com/openai/v1/"`). Tracked: `responses.create` /
`parse`, `chat.completions.create` / `parse`, `images.generate` / `edit`. Each is one record with the
response id, the model the response names, and the tokens by kind (input, cached input, output,
reasoning) or images. Azure calls also note their resource name, which is how Azure's bill is split.

Also tracked: `embeddings.create`, `moderations.create`, streams (`stream=True`, recorded when the
stream ends, with the last chunk's usage; for chat completions pass
`stream_options={"include_usage": True}`, or `ModelSettings(include_usage=True)` in the Agents SDK,
else there is no usage), and copies made with `with_options`. An OpenAI client pointed at Vertex AI
(`base_url="https://aiplatform.googleapis.com/v1beta1/projects/<p>/locations/<l>/endpoints/openapi"`)
is recorded as Vertex, with its project and location. Works with the OpenAI Agents SDK: pass the
tracked `AsyncOpenAI` to `set_default_openai_client` or to a model.

A raw `client.post(...)` is recorded too, on a tracked client: to an images route on any client, and to any
inference route on an Azure client, since Azure AI Foundry gives some models a route of their own
(FLUX.2-pro at `/flux-2-pro`). An answer from such a route is read by its shape: image data as images,
anything else as a response. Clients `init()` attached to leave `client.post` alone: wrap the client with
`inference_tracker.openai.track(...)` for these.

Calls to OpenAI's or Azure's API made without the `openai` package (`httpx.post("https://api.openai.com/v1/decisions",
...)`, a POST to `https://<resource>.services.ai.azure.com/flux-2-pro`, or with `requests`) are recorded too,
once `init()` has attached: one record per POST to an inference endpoint, with the model, the usage the answer
reports and the `x-request-id`; Azure's also note the resource. A streamed one is recorded
without usage, since its answer isn't read. With `attach=False`, watch the session yourself:
`inference_tracker.openai.track_http(httpx.Client())`.

## Anthropic (the `anthropic` package)

Recorded by `init()`: every client, sync and async, wherever Claude runs. `Anthropic`, Bedrock (`AnthropicBedrock`,
`AnthropicBedrockMantle`), Vertex AI (`AnthropicVertex`), Microsoft Foundry (`AnthropicFoundry`), and Anthropic's API
through AWS and Google Cloud (`AnthropicAWS`, `AnthropicGoogleCloud`). With `attach=False`, wrap one:
`inference_tracker.anthropic.track(anthropic.Anthropic())`.

One record each: `messages.create`, streamed or not, `messages.stream`, `messages.parse`, and each step of a
`tool_runner`. `input_tokens` is all of the input, with the parts read from and written to the prompt cache beside it
(one-hour writes apart, since they cost more), then output tokens and web searches. A model the advisor tool asked is
a call of its own.

A batch is recorded when the app reads its results: one record per message, with `service_tier` "batch", for the
user, feature and run the batch was made with when the same process reads it. Reading them again adds nothing.

## Google (the `google-genai` package)

```python
from google import genai
import inference_tracker

client = inference_tracker.google.track(genai.Client(vertexai=True, project=..., location=...))
response = client.models.generate_content(model="gemini-3.1-flash-image", contents=..., config=...)
```

Tracked, sync and `client.aio`: `models.generate_content`, `generate_images`, `edit_image` (one record
each, with tokens by kind: text and image, in and out, thinking, cached), and Veo's
`models.generate_videos`: a "start" when it is sent and a "finish" when `operations.get()` returns the
operation done, with the seconds of video made. Settings that change the price (resolution, length,
audio, image size, aspect ratio, thinking) and the Google Cloud project are noted.

Also `models.embed_content` (tokens in), and the `vertexai` package's embeddings:
`model = inference_tracker.google.track(TextEmbeddingModel.from_pretrained("text-embedding-005"))`.

## LiteLLM (AWS Bedrock, and every other provider it routes to)

```python
inference_tracker.litellm.track()  # once at startup, after any `litellm.callbacks = [...]`
```

Every `litellm.completion` / `acompletion`, embedding, image and responses call is recorded, streamed or
not, including calls the OpenAI Agents SDK's `LitellmModel` makes (`Runner.run`, `Runner.run_sync`). An
async call is recorded before it returns; for a sync call, LiteLLM records it on its own thread a moment
later, and `flush()` waits for it, so it is in the flush of the block that made it. Bedrock records carry the model or
inference-profile id, the `x-amzn-requestid`, the region, and input, output, cache-read and cache-write
tokens. Don't also pass a client wrapped by `inference_tracker.openai.track` to LiteLLM (`client=`), or
the call is recorded twice.

## Modal

```python
generate = inference_tracker.modal.function("video-app", "generate")
generate.remote(args)                     # one record, timing only (Modal gives no call id here)
call = generate.spawn(args); call.get()   # a "start" and a "finish", with the fc- call id
http = inference_tracker.modal.track_http(httpx.Client(), apps=["video-app"])  # web endpoints
```

Inside a Modal function, `with inference_tracker.modal.inside():` makes the call the function is serving
the parent of every tracked call in the block, like `fal.inside(self)`.

## RunPod

Calls to RunPod serverless endpoints (`api.runpod.ai/v2/<endpoint id>/...`) are recorded by `init()`, made with
the `runpod` package (`Endpoint.run`, `run_sync`, `Job.status`, `output`, `stream`, `cancel`, and the same on
`AsyncioEndpoint`) or over plain HTTP (`httpx`, `requests`, `aiohttp`); a session can also be watched on its own
with `inference_tracker.runpod.track_http(http)`.

A job sent to `/run` is a "start" with RunPod's job id, and the `/status` (or `/status-sync`, `/stream`) answer
that says it ended (`COMPLETED`, `FAILED`, `TIMED_OUT`, `CANCELLED`) is the "finish"; `/cancel` finishes it too. A
`/runsync` answered with the result is one record. The model is the endpoint id. The finish keeps the job's
`delay_seconds` (in the queue) and `execution_seconds` (on a worker), and a failed job RunPod's error message.
A job sent from another process and seen ended here gets its finish here, once, joined to its start by the job
id. Jobs answered to a webhook: `inference_tracker.runpod.webhook(body)` in the handler. Inside the team's own
worker, `with inference_tracker.runpod.inside(job):` makes the job the parent of the calls it makes;
`inside(job, end=True)` also records the job's end there, for jobs whose sender never asks how they ended (it
sends to `/run` and the worker saves the result itself): without an end, a job's share of the bill is a guess. RunPod's
OpenAI-compatible route (an OpenAI client with `base_url="https://api.runpod.ai/v2/<endpoint id>/openai/v1"`) is
recorded as provider `runpod`, with the model as sent, its tokens, and the endpoint id in the settings. Calls to
a pod's own address (`<pod>-<port>.proxy.runpod.net`) aren't recorded.

## Pruna

For calls to Pruna's API (`api.pruna.ai`) over plain HTTP, or with Pruna's `pruna_client`:

```python
http = inference_tracker.pruna.track_http(httpx.AsyncClient())  # or httpx.Client, requests.Session,
                                                                # a pruna_client.PrunaClient
```

A prediction sent to `POST /v1/predictions` is a "start" with Pruna's prediction id, and the status
answer that says it ended (`succeeded`, `failed`, `canceled`) is the "finish". With `Try-Sync`, a
prediction answered at once is one record, without an id (Pruna gives none). A refused one is one
record with Pruna's code (`VALIDATION_ERROR`...). The model is the `Model` header (`p-video`,
`p-video-2-pro-reference`...). Pruna reports no usage, so the record keeps what the price depends
on: the settings sent (duration, resolution, mode, draft, fps...) and how many reference images,
videos and audio files went with it (counts, never the URLs). Downloads and uploads aren't recorded.

## eachlabs

For calls to eachlabs' API (`api.eachlabs.ai`) over plain HTTP:

```python
http = inference_tracker.eachlabs.track_http(httpx.AsyncClient())  # or httpx.Client, requests.Session
```

A prediction created with `POST /v1/prediction` is a "start" with eachlabs' prediction id, and the poll
answer that says it ended (`success`, `error`, `cancelled`) is the "finish". A refused create is one
record with `http_<status>`. The model is the body's `model` (`p-video-upscale`...), with its `version`
in the settings. The finish keeps the prediction's cost as eachlabs reports it (`metrics.cost`, list
price with any rebate off) as `cost_usd`, and on metered models `billed_seconds` and `output_gb`; plus
the settings sent (duration, resolution...) and counts of reference media, never the URLs. Predictions
answered to a webhook aren't seen finishing.

## What a record holds

One record per call. A call whose result arrives somewhere else (a queued call, a webhook) gets two:
a "start" when it is sent and a "finish" when the result comes back, both with the provider's
request id.

Each record has: provider, model, the provider's request id, status, error type (the error's class
name or the provider's code, always a code) and error message (why the call failed, as the provider
or the exception said it, cut to 2,000 characters; it may quote what the provider said), start time and duration, usage as the provider reports it, and the settings that
change the price (copied by name, never the whole input unless the app asks for content), with where the call was billed: a Google
project, an Azure resource, or for a provider that bills by key (OpenAI), the key's hint, its first 8
and last 4 characters, as the provider's own key list shows them; never the key. From the context: user, feature, run, and the call
that made this one (`parent_provider` and `parent_request_id`, the provider's request id).

## When the app stops waiting

When the app cancels a call or a timeout around it runs out (`asyncio.CancelledError`,
`asyncio.TimeoutError`, fal_client's timeout while polling), the provider may still be running the
call, and billing it. So that isn't recorded as a failure:

- A call recorded in one record (OpenAI, Anthropic, Google, LiteLLM, `fal.run`, Modal's `remote()`) gets status
  `cancelled`, with the error's class name as error type.
- A call with a "start" and a "finish" (fal's queue, Veo, Modal's `spawn()`, Pruna, RunPod's `/run`) gets no finish: the
  start stays open, and a later result fetch or webhook finishes it.

## If sending fails

A busy or unreachable server is retried with growing waits. Records that still can't be sent, or
that the server refuses, are written to the `inference_tracker` log as one JSON line each. Every batch
also tells the server how many records were lost since the last one that got through.

## Adding it to an app

A guide for coding agents (and people):
[skills/track-ai-calls/SKILL.md](skills/track-ai-calls/SKILL.md) brings one repo's tracking up to date,
or a whole folder of repos one pull request each. It reads what's there, does only what's missing, asks only
what the code can't answer, and works the same on a repo with no tracking, an older setup, or one already
fully tracked. `npx inference-tracker` installs it.
