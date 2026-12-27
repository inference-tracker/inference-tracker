# Adding the tracking

Contents: the dependency · the start-up line · who each run is for · the feature · what the library records on its own ·
updating an older setup · the note for the next person · things that went wrong before

## The dependency

Add the library to every dependency list a deployed process installs from: the repo's main one, and each
app's own list (a fal app often installs from its own; in a monorepo, each deployed package's `package.json`).

- Python: `inference-tracker>=0.16,<1`.
- Node: `"inference-tracker-node": "^0.3.0"`, with the repo's own package manager (`npm`, `pnpm`, `yarn`, as
  its lock file shows).

Don't regenerate a lock file the team doesn't regenerate; add the one line the way the file already lists
packages. A repo that pins every package exactly gets the latest version pinned the same way
(`inference-tracker==0.16.0`, `"inference-tracker-node": "0.3.0"`); update its lock file only the way the team
does (the same tool and command).

## The start-up line

Once per process, at start-up, before any AI client is made:

```python
import inference_tracker

inference_tracker.init("https://<key>@<host>", environment="prod", repo="<owner>/<name>")
```

```ts
import * as inferenceTracker from 'inference-tracker-node';

inferenceTracker.init('https://<key>@<host>', { environment: 'prod', repo: '<owner>/<name>' });
```

- In Node, the line runs before the AI SDKs are imported. In code compiled to CommonJS, a first import of the
  app's tracker file does it. In ES modules, imports run before the file's own code: put `init()` in its own
  file and import it first in the entry file (or start Node with `--import`). In Next.js, `init()` goes in
  `instrumentation.ts`'s `register()`, for the Node.js runtime. A client made earlier is still recorded, but on
  Node 22 without its usage.
- **Without a line in the code**, for an app whose start command is easier to change than its code: Python
  `python -m inference_tracker run <command>`, Node `node --import inference-tracker-node/start server.js` (or
  `NODE_OPTIONS="--import inference-tracker-node/start"`). Both read `INFERENCE_TRACKER_DSN`,
  `INFERENCE_TRACKER_ENVIRONMENT` and `INFERENCE_TRACKER_REPO`, and do nothing without the first. Prefer the line in
  the code: it's seen in review and works however the app is started.
- The Node library needs Node 20 or newer. Check the Node version each deployed process runs on (`engines`,
  the runtime in the deploy file) and the one CI tests on: an older one is a question, not a silent upgrade.
- An SDK too old for the library to attach to: `init()` logs a warning saying so, and that client's calls
  aren't recorded. Wrap that client by hand (`inference_tracker.<provider>.track(client)`), and say in the
  pull request that upgrading the SDK would make the wrapper unnecessary.
- `repo` is this repo as GitHub names it. Always write it: it tells the product which repo each record
  came from.
- `environment` from the app's own setting for it (an environment variable, a config value), not hard-coded
  when the same code runs in test and production.
- A start-up line that already has a string with the same key: keep it, even when `connection` gives a
  different address for the same server (both work). A different address alone is never a reason to change
  the repo. Write the new string only when the key differs or the line is being rewritten anyway.
- The key can only send records. In a private repo it's written in the code: no secret to set. In a public
  repo, leave the string out of the code (`inference_tracker.init(repo=...)`) and set
  `INFERENCE_TRACKER_DSN` where it deploys. Without a string nothing is sent and the app runs as before.
- A string kept in a secret store that loads after start-up: call `init()` again once it's loaded (it's cheap,
  and the first call sends nothing without a string).
- **Serverless functions that freeze between requests** (Cloud Functions, Lambda, Vercel functions, Cloud Run
  by default): `init(..., background=False)` and `flush=True` on the outermost context (Node:
  `{ background: false }` and `context({ ..., flush: true }, fn)`), so records go out before the function ends.
  Where the host lets work run after the response (Next.js `after()`, Vercel's `waitUntil()`), flush there.
- A local emulator with dummy secrets: send nothing there.
- If the repo has a rule about what loads at start-up (cold starts, lazy imports), add a line to it saying
  why `init()` runs at start-up: clients made before it aren't tracked.

## Who each run is for

Find where the app knows the user and the piece of work: usually where a request is handled or a job is created.
Wrap that work, so every call inside gets them:

```python
with inference_tracker.context(user_id=user.id, run_id=job.id, feature="photo-to-video"):
    ...
```

```ts
await inferenceTracker.context({ userId: user.id, runId: job.id, feature: 'photo-to-video' }, () => work());
```

- `run_id` (`runId`) is the id your app already has for that piece of work. Without one of its own (a chat answer,
  a request that makes no job), leave it to the middleware below, or make one id per use, never one per user.
  `task_id` (`taskId`) is its old name and still works: leave it in code that has it, or rename it when you
  rewrite the line anyway.
- `customer_id` (`customerId`) is the company or account the user belongs to, when the app has one.
- **A web app that makes its AI calls inside its requests** can get the user and a run per request from one line,
  added where the app adds its other middleware:

  | Framework | Line |
  |---|---|
  | FastAPI, Starlette | `app.add_middleware(inference_tracker.asgi.Middleware)` |
  | Django | `"inference_tracker.django.middleware"` in `MIDDLEWARE`, after `AuthenticationMiddleware` |
  | Flask | `inference_tracker.flask.track(app)` |
  | Express | `app.use(inferenceTracker.express())` |
  | Hono | `app.use(inferenceTracker.hono())` |
  | Next.js route handler | `export const POST = inferenceTracker.route(handler)` |

  They read the user the framework signed in. When the app signs people in its own way, add
  `inference_tracker.set_user(user.id)` (Node: `setUser(user.id)`) where sign-in is checked. A job the request
  hands to a worker still needs its own `context` there, with the job's user and id.

- The app's own stable user id (the one its analytics and payments use). Never an email. When the app keeps
  several (a sign-in uid, a database id, a chat member id), use the one its own user records are keyed by,
  the same one everywhere; look it up from the others where needed.
- When many handlers wrap their whole body the same way, write it once: a small decorator in the app's
  tracker file that gets `(user_id, run_id)` from the arguments. If finding them fails, log it and run the
  function anyway: tracking never changes what the app does.
- Work done for something other than the run at hand gets its own inner context with that thing's run id.
  What the inner context leaves out (the user) comes from the outer one.
- A call made before the run's id exists (moderating the prompt that creates the job) gets the user and the feature only.
- Don't name calls in code. Each record carries the functions that made it, and the product names calls
  from those. Add `call_name` only where two places would otherwise look the same.
- Calls made on another thread or a background loop must still see the context: check one. A plain
  `ThreadPoolExecutor` drops it: open a `context` inside each worker, with the same user and run. In Node the
  context follows every `await` and callback started inside the block; work picked up later by a loop or a
  queue that started outside it (a poller, a job queue's worker) opens its own `context` with the job's user
  and run id. Wrap the call that starts the work, not an async generator or stream built around it: a stream
  read later is read outside the block.
- Some calls belong to another project (support tickets beside the product, say): name it in `init` and in
  that work's context (`projects={"support": ...}` and `context(project="support")`; Node: `projects: {...}`
  and `{ project: 'support' }`). Ask which calls, when the code doesn't say.

**Where the code doesn't know the user, link the call to its parent instead.** The product finds the user
by walking up: a webhook with a provider's result, a model the team hosts that is called by their own
backend, a workflow's steps. The providers list says how for each provider. A result the app ignores (the
job was already cancelled) is still recorded: the provider still billed it. Skip only one already
recorded.

## A name for whoever pays

The product shows each customer by the id on its calls, until the app says what to call them. Optional: do it only
where the app already keeps such a name, and the person agrees.

- A name is what the team already calls the customer inside the app: a company's or a workspace's name, or a
  teammate's name in an internal tool. For members of the public, send none unless the person asks. Never an email
  address or a phone number.
- Send it from the server when the record is made or renamed, with its plan when the app has one:

  ```
  POST https://<host>/api/customers
  Authorization: Bearer <key>
  Content-Type: application/json

  { "id": "acct_7", "name": "Acme", "plan": "pro" }
  ```

  `<key>` and `<host>` are the two parts of the connection string the start-up line uses. `id` is the id the calls
  carry: the `customer_id`, or the `user_id` where there's none.
- Send it after the record is saved, in the background. Never make the user wait for it, and never let it fail
  their request: log a failure and go on.
- Those already there: a script that sends them once, up to 1,000 per request (`{ "items": [ {...}, {...} ] }`).
  Show the command; the person runs it.

## The feature

A feature is what the user came to do: "Make a video from a photo", "Ask about a recording". Say it where the run
starts, in the same `context`; in a web framework's middleware, on the route: `@inference_tracker.context(feature=...)`
under the route's own decorator (Python), `inferenceTracker.express({ feature })`, `hono({ feature })` or
`route(handler, { feature })` (Node).

- **`feature`** is a fixed name: lowercase words with dashes. Don't change it later.
- **`properties`** are details that vary inside a feature: a template, a style, a length. Text, numbers, true or false.
  People read them as they are, so name them in full, with the unit: `"video-length": "10 seconds"`, not `"seconds": 10`.
- Name it as a user would, never after a model or a function.
- A step isn't a feature. A safety check or a prompt rewrite belongs to the run it serves.
- The same action with another template or style is one feature, with a detail.
- Most apps have 3 to 10.

Never put what a user wrote or uploaded, a name, or an email in a feature or a property.

Take the names from the words the app shows its users (a button, a menu, a page title), and read the features named
already, in this repo and in the app's other repos: the same action has the same name everywhere. Work no user started
(a nightly report) gets no feature unless the team thinks of it as one. List the names in the pull request.

If a use costs the user coins or credits, say how many with a property: `"coins": 10`. A free one is `"coins": 0`.

## What the library records on its own

Once `init()` has run, the clients it covers are tracked wherever they're made. Don't wrap them. What it
covers, and the pieces added by hand where it can't attach on its own, are in
[providers.md](providers.md). A call it doesn't cover: "A call nothing covers" there.

## Updating an older setup

An older setup records calls, but not the way the library does now. The rule: bring it to the latest
library with every call recorded exactly as before. Recognise it by what sends the records:

- **A library before 0.9, or a 0.9.x set up the old way:** clients wrapped one by one (`inference_tracker.<provider>.track(client)`,
  `track_http(...)`), the address and key read from `INFERENCE_TRACKER_URL` and `INFERENCE_TRACKER_KEY`,
  an `app=` name.
- **The app's own code:** a module in the app that builds records and sends them itself, or a copy of the
  library kept inside the repo.

The move:

1. Pin `inference-tracker>=0.16,<1` where the old version or the copy was.
2. Replace the old start-up with one `init("https://<key>@<host>", environment=..., repo="<owner>/<name>")`
   per process. The string replaces the old address, key and app name.
3. Remove the wrappers around clients the library now records on its own. Keep the hand-added pieces the
   providers list still lists. Remove a call recorded by hand with the general call
   (`inference_tracker.record(...)`) once the library records it on its own, and the note that said why,
   or the call is counted twice.
4. Keep every `context(...)`, decorator and parent link that says who a call is for. Rewrite one only if
   its import moves.
5. Remove the app's own sending module, and every import of it, once nothing uses it.
6. Remove the old secrets (`INFERENCE_TRACKER_KEY`, `INFERENCE_TRACKER_URL`) from the deploy files, and say
   in the pull request where to delete their values.

**Before and after:** for each call recorded before, check it is still recorded after, with the same
provider, model, usage and user: run each kind once against the real SDK with a fake network, on the old
code and the new, and compare the records. Only the kinds whose recording changes need it: going from
0.9 or later, that's what the changelog lists as recorded differently, plus anything you rewired by hand. Say in the pull request which kinds were compared. A call the
old setup recorded that the library can't: ask before the move (keep the old way for that call for now, or
record it with the general call). Never drop one silently.

## The note for the next person

Coding agents read the repo's instructions file, so add a short section in the same pull request. Use
`AGENTS.md`, unless the repo has a `CLAUDE.md` that doesn't just import `AGENTS.md`: then `CLAUDE.md`.
Create `AGENTS.md` if neither exists. Point at this repo's own code, keep it to what someone adding a call
must do, match the file's style, and update an existing section rather than adding a second:

```markdown
## AI calls are tracked

AI calls are recorded with inference-tracker (`app/tracker.py`). When you add one:
- clients are tracked once `init()` has run: make them as usual;
- where new work starts (a handler, a worker), say who it's for:
  `with inference_tracker.context(user_id=..., run_id=..., feature="..."):`
- features so far: `photo-to-video`, `ask-recording`. Use one of these, or add one named as a user would.
```

In Node, the same with `await inferenceTracker.context({ userId, runId, feature }, () => ...)`.

## Things that went wrong before

- A webhook recorded the result before checking "is this job already finished?", so a resent webhook wrote
  a second finish. Record after that check, and after the webhook's own work. "Finished" means the app
  already took a result for it (done, or past the step the result feeds). A job the app marked failed for
  another reason (its own timeout) still records the result: the provider billed the run.
- Code that stopped waiting for a provider (a timeout, a cancelled task) left it running and billing, and
  the record never finished. Cancelling the provider's request when the app gives up changes behaviour:
  suggest it in "Worth knowing", or make it in its own commit if the person agrees.
- Records sent before answering made a slow server slow the app. Send at the end of the outermost block;
  the library keeps that short.
- A test tool pointed at production apps puts its cost on production.
- A call that fails the app's own check of the answer (a structured output that doesn't fit) was still
  billed: it's still recorded.
- Text-only calls (prompt moderation, rewriting) can't be tied to a run afterwards: only recording at the
  call finds their user.
