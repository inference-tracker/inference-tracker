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
- **Library:** `init()` (recorded on its own once `init()` has run: don't wrap the client), the pieces
  added by hand, or **not yet** (see "A call nothing covers").
- **`provider`:** the name used in `calls.json` and in records.

Library pieces are those of `inference-tracker` 0.11. Check its README for the version you install.

## The providers, most used first

### OpenAI (and Azure OpenAI, and anything that speaks its protocol)
- **Find:** `openai` (`OpenAI(`, `AsyncOpenAI(`, `AzureOpenAI(`), `openai` in JS; `responses.*`,
  `chat.completions.*`, `images.*`, `videos.*`, `audio.*`, `embeddings.*`, `moderations.create`, a raw
  `client.post(`, `with_raw_response`; tools inside a response (image generation, web search, file search),
  billed inside it. Addresses `api.openai.com`, `.openai.azure.com`, `.services.ai.azure.com`. Keys
  `OPENAI_*`, `AZURE_OPENAI_*`.
- **Provider by address, not by package:** an OpenAI client with a `base_url` pointed at Vertex, Azure, a
  router or a local server is that provider. Say both.
- **Library:** `init()`: responses, chat completions, images, embeddings, moderations, streams; the OpenAI
  Agents SDK too. Not yet: `videos.*` (Sora) and `audio.*`: record them with the general call (see "A call
  nothing covers"), the start when the job is created and the finish when it's fetched; and plain HTTP (`httpx`, `requests`) to OpenAI's and Azure's addresses, Foundry's own model
  routes included (`/flux-2-pro`). A raw `client.post(...)` on an openai client is recorded only when the
  client is wrapped: `inference_tracker.openai.track(client)` (images routes on any client, any inference
  route on Azure). `init()` alone leaves `client.post` alone. The plain-HTTP recording skips the openai package's own
  requests, so a method it doesn't cover isn't caught that way either.
- **`provider`:** `openai`, `azure.ai.openai`, or the provider at the address (`gcp.vertex_ai`).

### Anthropic
- **Find:** `anthropic` (`Anthropic(`, `AsyncAnthropic(`, `messages.create`, `messages.stream`,
  `AnthropicBedrock`, `AnthropicVertex`), `@anthropic-ai/sdk`; `api.anthropic.com`; `ANTHROPIC_API_KEY`.
- **Library:** through LiteLLM only. The `anthropic` package called directly: not yet.
- **`provider`:** `anthropic` (or `aws.bedrock`, `gcp.vertex_ai` when called through those).

### Google (Gemini and Vertex AI)
- **Find:** `google.genai` (`generate_content`, `generate_images`, `generate_videos`, `operations.get`,
  `embed_content`), `google.generativeai`, `vertexai`, `@google/genai`; `generativelanguage.googleapis.com`,
  `aiplatform.googleapis.com`; `GOOGLE_API_KEY`, `GEMINI_API_KEY`, service-account files. Also Cloud
  Vision, Speech, Translate.
- **Library:** `init()` for `google-genai`: generate_content, images, Veo (start and finish), embed_content.
  `vertexai` embeddings: `inference_tracker.google.track(TextEmbeddingModel.from_pretrained(...))`. The
  older `google.generativeai` and the other Cloud AI APIs: not yet.
- **`provider`:** `gcp.gemini` (Gemini API), `gcp.vertex_ai` (Vertex).

### AWS
- **Find:** `boto3` with `bedrock-runtime` (`invoke_model`, `converse`, and their stream versions),
  `@aws-sdk/client-bedrock-runtime`; `bedrock-runtime.` addresses. AWS's other AI services: Rekognition,
  Textract, Comprehend, Polly, Transcribe, SageMaker endpoints (`invoke_endpoint`).
- **Library:** through LiteLLM only. `boto3` called directly: not yet.
- **`provider`:** `aws.bedrock`, else `aws.<service>`.

### Mistral, Cohere, Groq, Together, Fireworks, DeepSeek, xAI, Perplexity
- **Find:** their own packages (`mistralai`, `cohere`, `groq`, `together`, `fireworks`), or an OpenAI
  client whose `base_url` is theirs (`api.mistral.ai`, `api.cohere.com`, `api.groq.com`,
  `api.together.xyz`, `api.fireworks.ai`, `api.deepseek.com`, `api.x.ai`, `api.perplexity.ai`). Keys
  named after them.
- **Library:** through an OpenAI client pointed at them, or through LiteLLM. Their own packages: not yet.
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
- **LangChain, LlamaIndex, Pydantic AI, the Vercel AI SDK (`ai`), DSPy:** recorded when the client
  underneath is one the library covers. Check which client each model object makes.
- **Routers and gateways:** OpenRouter (`openrouter.ai`), the Vercel AI Gateway, Cloudflare AI Gateway,
  Portkey, Helicone. A router is a provider of its own (it bills you), even though a model behind it
  answers. **Library:** through the OpenAI client pointed at it; record the router as `provider`, the
  model string as it's sent.

## Models you host yourself

GPU and serverless apps the team deploys (a model on fal, Modal, RunPod or Replicate). They bill for every
second a machine is on, even with no call running, so list each one even when nothing in the repo calls it.
For each: its name, the hardware, the minimum and maximum machines, what calls it, and the calls it makes to
others (rows "inside another call").

Only fal and Modal have their own section below. A model on RunPod, Kubernetes (GKE) or bare VMs: list it
with `kind: machine` and `tracked: no_library_yet`, without asking; its calls can't be recorded yet.

### fal
- **Find:** `fal_client` (clients, and module-level `submit` / `run` / `stream`), subclasses of its
  clients, request handles built by hand, `fal.App` (the team's own apps), `@fal-ai/client`. Endpoint ids
  don't all start with `fal-ai/` (`workflows/...`, `xai/...`). Addresses `fal.run`, `queue.fal.run`;
  `api.fal.ai` is fal's admin API, not inference. Keys `FAL_KEY`, `FAL_*`.
- **Library:** `init()` for `fal_client` and for fal over `httpx` / `requests`: submits, their results,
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
- **`provider`:** `modal`.

### RunPod, Replicate, Baseten
- **Find:** `runpod`, `api.runpod.ai`; `replicate`, `api.replicate.com`; `baseten`, `.baseten.co`. Their
  deploy scripts and config files.
- **Library:** not yet.

### eachlabs, Pruna
- **Find:** eachlabs and Pruna addresses over `httpx` / `requests`.
- **Library:** `init()`: predictions and calls, start and finish.
- **`provider`:** `eachlabs`, `pruna`.

## AI inside other services

BigQuery `ML.GENERATE_TEXT` / `AI.GENERATE`, Cloudflare Workers AI, Firebase AI Logic, Supabase AI.
List them; **Library:** not yet.

## On-device models

Models that run on the user's phone or computer: Core ML, Apple's Foundation Models, ML Kit, TensorFlow
Lite, ONNX Runtime, MediaPipe, llama.cpp, WebLLM. No bill, but they're AI calls: list them, with
`tracked: no_library_yet`. Recording them comes later.

## A call nothing covers

Another package, raw HTTP to a provider not listed, or another language. Ask:

- **Record it with the library's general call (recommended, Python):** around the call, after it returns,
  with the usage the response gives. It's recorded with the user from the context like every other call:

  ```python
  inference_tracker.record(inference_tracker.Record.new(
      "<provider>", "<model>", request_id=resp.id, status="ok",
      units={"input_tokens": ..., "output_tokens": ...},
  ))
  ```

  Say in the pull request that this call is recorded by hand until the library covers it, and list the
  provider in the state's `notes`.
- **Leave it untracked for now.**

Another language (JavaScript, Go...): the library is Python only for now. List the calls with
`tracked: no_library_for_language`; nothing to add.
