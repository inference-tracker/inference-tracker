# Providers

Contents: how to read this list · the providers, most used first · frameworks and routers · models you
host yourself · on-device models · a call nothing covers

The one list of how to find each provider's calls and how the library records them. It is updated with
every release of the library (a test fails the release when a provider the library supports is missing
here). The provider's current docs win where they disagree: follow them, and note the difference in the
state's `notes` so this list gets fixed.

## How to read it

Each provider has:
- **Find:** packages and methods (in every language), addresses, and key names that give its calls away.
  Starting points, not limits.
- **Library:** per language, Python and Node: `init()` (recorded on its own once `init()` has run: don't
  wrap the client), the pieces added by hand, or **not yet** (see "A call nothing covers").
- **`provider`:** the name used in `calls.json` and in records.

Library pieces are those of `inference-tracker` 0.16 (Python) and `inference-tracker-node` 0.3 (Node). Check
the README of the version you install. The Node library watches HTTP requests, so it records a provider
whichever package sends them (its SDK, the Vercel AI SDK, plain `fetch`).

## The providers, most used first

### OpenAI (and Azure OpenAI, and anything that speaks its protocol)
- **Find:** `openai` (`OpenAI(`, `AsyncOpenAI(`, `AzureOpenAI(`), `openai` in JS; `responses.*`,
  `chat.completions.*`, `images.*`, `videos.*`, `audio.*`, `embeddings.*`, `moderations.create`, a raw
  `client.post(`, `with_raw_response`; tools inside a response (image generation, web search, file search),
  billed inside it. Addresses `api.openai.com`, `.openai.azure.com`, `.services.ai.azure.com`. Keys
  `OPENAI_*`, `AZURE_OPENAI_*`.
- **Provider by address, not by package:** an OpenAI client with a `base_url` pointed at Vertex, Azure, a
  router or a local server is that provider. Say both.
- **Library (Node):** `init()`: responses, chat completions, images, embeddings, moderations, streams, from
  `openai` 4 and later (Azure included) or any other package or plain `fetch` to these addresses. From 0.2, a
  failed call carries its error message and the Agents SDK's trace uploads aren't recorded. Not yet:
  `videos.*` and `audio.*`.
- **Library (Python):** `init()`: responses, chat completions, images, embeddings, moderations, streams; the OpenAI
  Agents SDK too; and plain HTTP (`httpx`, `requests`) to OpenAI's and Azure's addresses, Foundry's own model
  routes included (`/flux-2-pro`). Not yet: `videos.*` (Sora) and `audio.*`: record them with the general call
  (see "A call nothing covers"), the start when the job is created and the finish when it's fetched. A raw `client.post(...)` on an openai client is recorded only when the
  client is wrapped: `inference_tracker.openai.track(client)` (images routes on any client, any inference
  route on Azure). `init()` alone leaves `client.post` alone. The plain-HTTP recording skips the openai package's own
  requests, so a method it doesn't cover isn't caught that way either.
- **`provider`:** `openai`, `azure.ai.openai`, or the provider at the address (`gcp.vertex_ai`).

### Anthropic
- **Find:** `anthropic` (`Anthropic(`, `AsyncAnthropic(`, `messages.create`, `messages.stream`,
  `AnthropicBedrock`, `AnthropicVertex`), `@anthropic-ai/sdk`; `api.anthropic.com`; `ANTHROPIC_API_KEY`.
- **Library (Node):** `init()`: messages, streamed or not, on Anthropic's API, Bedrock, Vertex and Azure
  Foundry (`@anthropic-ai/sdk`, `@anthropic-ai/bedrock-sdk`, `@anthropic-ai/vertex-sdk`,
  `@anthropic-ai/foundry-sdk`, or `fetch`). Cache reads and writes are kept apart.
  Message batches are recorded when the app reads their results.
- **Library (Python):** `init()`: every client of the `anthropic` package (`Anthropic`, `AnthropicBedrock`,
  `AnthropicBedrockMantle`, `AnthropicVertex`, `AnthropicFoundry`, `AnthropicAWS`, `AnthropicGoogleCloud`, and their
  async ones): messages, streamed or not, tools, and message batches when the app reads their results.
- **`provider`:** `anthropic` (or `aws.bedrock`, `gcp.vertex_ai` when called through those, `azure.ai.openai`
  on Foundry).

### Google (Gemini and Vertex AI)
- **Find:** `google.genai` (`generate_content`, `generate_images`, `generate_videos`, `operations.get`,
  `embed_content`), `google.generativeai`, `vertexai`, `@google/genai`; `generativelanguage.googleapis.com`,
  `aiplatform.googleapis.com`; `GOOGLE_API_KEY`, `GEMINI_API_KEY`, service-account files. Also Cloud
  Vision, Speech, Translate.
- **Library (Node):** `init()` for `@google/genai` (and `fetch` to these addresses): generateContent and its
  streams, embeddings, Imagen, Veo (start and finish).
- **Library (Python):** `init()` for `google-genai`: generate_content, images, Veo (start and finish), embed_content.
  `vertexai` embeddings: `inference_tracker.google.track(TextEmbeddingModel.from_pretrained(...))`. The
  older `google.generativeai` and the other Cloud AI APIs: not yet.
- **`provider`:** `gcp.gemini` (Gemini API), `gcp.vertex_ai` (Vertex).

### AWS
- **Find:** `boto3` with `bedrock-runtime` (`invoke_model`, `converse`, and their stream versions),
  `@aws-sdk/client-bedrock-runtime`; `bedrock-runtime.` addresses. AWS's other AI services: Rekognition,
  Textract, Comprehend, Polly, Transcribe, SageMaker endpoints (`invoke_endpoint`).
- **Library (Node):** `init()`: Bedrock InvokeModel and Converse, and their streams, from
  `@aws-sdk/client-bedrock-runtime` or anything else that calls them. AWS's other services: not yet.
- **Library (Python):** through LiteLLM only. `boto3` called directly: not yet.
- **`provider`:** `aws.bedrock`, else `aws.<service>`.

### Mistral, Cohere, Groq, Together, Fireworks, DeepSeek, xAI, Perplexity
- **Find:** their own packages (`mistralai`, `cohere`, `groq`, `together`, `fireworks`), or an OpenAI
  client whose `base_url` is theirs (`api.mistral.ai`, `api.cohere.com`, `api.groq.com`,
  `api.together.xyz`, `api.fireworks.ai`, `api.deepseek.com`, `api.x.ai`, `api.perplexity.ai`). Keys
  named after them.
- **Library:** through an OpenAI client pointed at them, or through LiteLLM (Python). Their own packages: not
  yet.
- **`provider`:** their name, lowercase (`mistral`, `groq`).

### Speech and audio: ElevenLabs, Deepgram, AssemblyAI
- **Find:** `elevenlabs`, `deepgram`, `assemblyai`; `api.elevenlabs.io`, `api.deepgram.com`,
  `api.assemblyai.com`; `wss://` streams.
- **Library:** not yet.

### Hugging Face, Stability
- **Find:** `huggingface_hub` `InferenceClient`, `router.huggingface.co`, `api-inference.huggingface.co`;
  `stability_sdk`, `api.stability.ai`.
- **Library:** not yet.

## Frameworks and routers

Code that calls a provider for you. The real provider is underneath: read the model string, or the client
and address it's given, and record that provider.

- **LiteLLM** (`litellm`, and the LiteLLM proxy). **Library:** `init()`: completions, embeddings, images,
  responses, streams, for every provider it routes to (Anthropic and Bedrock included).
- **The OpenAI Agents SDK** (`Runner.run`, `OpenAIChatCompletionsModel`, `LitellmModel`,
  `set_default_openai_client`). **Library:** `init()`, through the client underneath.
- **The Vercel AI SDK** (`ai`, `@ai-sdk/*`). **Library (Node):** `init()`, through the provider package
  underneath (`@ai-sdk/openai`, `azure`, `anthropic`, `google-vertex`, `amazon-bedrock`, `fal`...). Model strings
  without a provider package go to the Vercel AI Gateway: not yet.
- **The Claude Agent SDK** (`@anthropic-ai/claude-agent-sdk`, `claude_agent_sdk`): runs Claude Code in a child
  process, where no hook sees its calls. **Library (Node):** wrap its `query` once:
  `const query = inferenceTracker.claudeAgent.track(sdkQuery)`, with `includePartialMessages: true` for one
  record per model call. **Library (Python):** not yet.
- **LangChain, LlamaIndex, Pydantic AI, DSPy, Mastra:** recorded when the client underneath is one the library
  covers. Check which client each model object makes.
- **Routers and gateways:** OpenRouter (`openrouter.ai`), the Vercel AI Gateway, Cloudflare AI Gateway,
  Portkey, Helicone. A router is a provider of its own (it bills you), even though a model behind it
  answers. **Library:** through the OpenAI client pointed at it; record the router as `provider`, the
  model string as it's sent.

## Models you host yourself

GPU and serverless apps the team deploys (a model on fal, Modal, RunPod or Replicate). They bill for every
second a machine is on, even with no call running, so list each one even when nothing in the repo calls it.
For each: its name, the hardware, the minimum and maximum machines, what calls it, and the calls it makes to
others (rows "inside another call").

fal, Modal and RunPod have their own section below. A model on Kubernetes (GKE) or bare VMs: list it with
`kind: machine` and `tracked: no_library_yet`, without asking: its machine time can't be recorded yet.
The AI calls its own code makes (a Python worker calling OpenAI, say) are recorded like any other: start the
library in the worker.

### fal
- **Find:** `fal_client` (clients, and module-level `submit` / `run` / `stream`), subclasses of its
  clients, request handles built by hand, `fal.App` (the team's own apps), `@fal-ai/client`. Endpoint ids
  don't all start with `fal-ai/` (`workflows/...`, `xai/...`). Addresses `fal.run`, `queue.fal.run`;
  `api.fal.ai` is fal's admin API, not inference. Keys `FAL_KEY`, `FAL_*`.
- **Library (Node):** `init()` for `@fal-ai/client` and for `fetch` to fal: submits, `subscribe`, their
  results, cancels, `fal.run` calls. By hand: results sent to a webhook, `inferenceTracker.fal.webhook(body)`
  in the handler; workflows, the header `inferenceTracker.fal.WORKFLOW_ENVELOPE_HEADER: 'true'`.
- **Library (Python):** `init()` for `fal_client` and for fal over `httpx` / `requests`: submits, their results,
  `fal.run` calls. By hand:
  - results sent to a webhook: `inference_tracker.fal.webhook(body)` in the handler;
  - the team's own fal apps: wrap the endpoint in `with inference_tracker.fal.inside(self):`;
  - fal workflows: submit with the header `inference_tracker.fal.WORKFLOW_ENVELOPE_HEADER: "true"` (only to
    `workflows/...` addresses); each step is recorded with the run as its parent.
  - In a fal app, code fal ships with the app but doesn't install (the app's own helper folders) is
    imported at the top of the file, not inside a method.
- **`provider`:** `fal`.

### Modal
- **Find:** `modal.App` (searching `modal` alone finds UI dialogs), `modal.Function.from_name`,
  `.remote(`, `.spawn(`, web endpoints at `.modal.run`.
- **Library:** by hand:
  - `remote()` / `spawn()`: `inference_tracker.modal.function(app, name)` instead of
    `modal.Function.from_name`;
  - web endpoints: `init()` records them; to name the app, `inference_tracker.modal.track_http(http, apps=[...])` once;
  - inside the team's own Modal functions: wrap the work in `with inference_tracker.modal.inside():`.
  - a `spawn()` nobody waits on (the result is never fetched with `.get()`): only its start is recorded, and
    a call with no end gets no cost, since Modal's bill is shared out by running time. Record the end inside
    the function, done or failed, with the general call and `modal.current_function_call_id()` as the request
    id: it is the id `spawn()` returned, so the two records make one call.
- **Library (Node), from 0.2:** `init()` records web endpoints (`fetch` to `.modal.run`); to name the app,
  `inferenceTracker.modal.apps([...])` once. The `modal` JS SDK goes over gRPC, so wrap its functions:
  `await inferenceTracker.modal.fromName(modal, app, name)` (or `modal.track(fn, 'app/name')`) records
  `remote()` and `spawn()` (start and finish on `get()` / `cancel()`).
- **`provider`:** `modal`.

### RunPod
- **Find:** `runpod` (`runpod.Endpoint(`, `.run(`, `.run_sync(`, `AsyncioEndpoint`), `api.runpod.ai/v2/<id>/run`,
  `/runsync`, `/status/`, an OpenAI client with `base_url` `api.runpod.ai/v2/<id>/openai/v1` (vLLM); the team's workers (`runpod.serverless.start({"handler": ...})`, a Dockerfile with
  `runpod`); `RUNPOD_API_KEY`, endpoint ids in settings. A worker is a machine (list it); the code that sends it
  jobs makes the calls.
- **Library (Python), from 0.14:** `init()`: jobs sent with the `runpod` package (sync or `AsyncioEndpoint`) or over
  `httpx` / `requests` / `aiohttp`, start and finish, with the endpoint id as model and the job id as request id. A job
  sent in one process and seen ended in another (its status or a cancel) gets its finish there, joined by the job
  id. The OpenAI-compatible route is recorded as `runpod` too, with the model as sent and the endpoint id in the
  settings. Not recorded: calls to a pod's own address (`<pod>-<port>.proxy.runpod.net`): use the general call.
  By hand:
  - results sent to a webhook (`"webhook"` in the body): `inference_tracker.runpod.webhook(body)` in the handler;
  - inside the team's own worker, so the calls it makes have the job as parent: wrap the handler's work in
    `with inference_tracker.runpod.inside(job):`;
  - a job whose end no tracked process sees (sent to `/run`, never asked after; the worker saves the result
    itself): `with inference_tracker.runpod.inside(job, end=True):` in the worker records its end.
- **Library (Node), from 0.2:** `init()`: jobs sent with `runpod-sdk` or plain `fetch`, start and finish, the same
  as Python (endpoint id as model, job id as request id, ends seen in another process), and the OpenAI-compatible
  route as `runpod`. By hand: `inferenceTracker.runpod.webhook(body)`; in a worker,
  `inferenceTracker.runpod.inside(job, fn, { end: true })`.
- **`provider`:** `runpod`.

### Replicate, Baseten
- **Find:** `replicate`, `api.replicate.com`; `baseten`, `.baseten.co`. Their deploy scripts and config files.
- **Library:** not yet.

### eachlabs, Pruna
- **Find:** eachlabs and Pruna addresses over `httpx` / `requests`.
- **Library (Python):** `init()`: predictions and calls, start and finish. **Node, from 0.2:** `init()`, the same
  over `fetch` (or anything else that calls these addresses).
- **`provider`:** `eachlabs`, `pruna`.

### Higgsfield, TypeSafe
- **Find:** `api.higgsfield.ai` (a submit to `/<model>`, then `/requests/<id>/status`); `@typesafe-ai/sdk`,
  `api.typesafe.ai`.
- **Library (Node):** `init()`: Higgsfield's submit and the status that ends it (start and finish, with the
  settings sent: Higgsfield reports no usage); TypeSafe's `systemOne`, with its tokens. **Python:** not yet.
- **`provider`:** `higgsfield`, `typesafe`.

## AI inside other services

BigQuery `ML.GENERATE_TEXT` / `AI.GENERATE`, Cloudflare Workers AI, Firebase AI Logic, Supabase AI.
List them; **Library:** not yet.

## On-device models

Models that run on the user's phone or computer: Core ML, Apple's Foundation Models, ML Kit, TensorFlow
Lite, ONNX Runtime, MediaPipe, llama.cpp, WebLLM. No bill, but they're AI calls: list them, with
`tracked: no_library_yet`. Recording them comes later.

## A call nothing covers

Another package, raw HTTP to a provider not listed, or another language. Ask:

- **Record it with the library's general call (recommended):** around the call, after it returns,
  with the usage the response gives. It's recorded with the user from the context like every other call:

  ```python
  inference_tracker.record(inference_tracker.Record.new(
      "<provider>", "<model>", request_id=resp.id, status="ok",
      units={"input_tokens": ..., "output_tokens": ...},
  ))
  ```

  ```ts
  inferenceTracker.record({ provider: '<provider>', model: '<model>', requestId: resp.id, status: 'ok',
    units: { input_tokens: ..., output_tokens: ... } });
  ```

  Say in the pull request that this call is recorded by hand until the library covers it, and list the
  provider in the state's `notes`.
- **Leave it untracked for now.**

Another language (Go, Ruby, Java...): the library is Python and Node for now. List the calls with
`tracked: no_library_for_language`; nothing to add. Code in the browser or on the Edge runtime counts as
another language here: Node's library runs on a server.
