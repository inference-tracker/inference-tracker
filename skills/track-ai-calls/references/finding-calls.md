# Finding the AI calls

Contents: what counts · read the code that ships · where to look · one row per call · is it really
tracked · models you host yourself · check the list against itself

**What counts:** every place the code sends work to an AI model, or to a machine that runs one, and every
AI model run on the user's device. [providers.md](providers.md) says how to find each provider's calls; it's
a starting point, not a limit. A vendor not listed there (a speech, vision or search API, a model
marketplace) is still an AI call.

Code reading finds candidates. It can't see a provider chosen at runtime, calls made from outside the
code with the same keys, or tell for sure live code from dead. Say so instead of guessing.

## Read the code that ships

- What ships is usually the merge branch, but read the CI and deploy files to see which branch or tag
  goes to production. Apps deployed one by one from tags may run older code: say where they differ.
- Read the remote's copy (`git fetch`, then read `origin/<branch>`), never the person's checkout.
- Look at every deployable part: backends, serverless and GPU apps, workers, mobile and web apps (they can
  call providers directly, or run models on the device), scripts, notebooks, CI, internal tools.
- Read the repo's own notes (docs, decision records) for known gaps and deliberate choices. Trust the code
  where they disagree, and say so.

## Where to look

**The rule: list every outside address the code sends requests to, and classify each one.**

- **Packages and methods** in every language the repo uses: the providers list, per provider.
- **Raw HTTP** is the easiest to miss: `requests`, `httpx`, `aiohttp`, `urllib`, `fetch`, `axios`, and
  `wss://` streams. Look for the providers' addresses, and any address read from config or an environment
  variable that ends up in a request. Auth headers give them away too: `Authorization: Bearer`,
  `Authorization: Key`, `x-api-key`.
- **Provider by address, not by package.** A client pointed at another address (a `base_url`) is the
  provider at that address. Say both.
- **Keys:** environment variables and secrets (`*_API_KEY`, `*_TOKEN`, provider prefixes, service-account
  files), and each function's own list of secrets: a function can only call providers whose keys it gets,
  which narrows a runtime choice. A default that points a test environment at production keys is worth
  reporting. Read key names only, never their values.
- **What runs where:** entry points and deploy lists (a functions file's exports, Dockerfiles, serverless
  and GPU app definitions, deploy scripts). A handler that isn't exported isn't deployed. Switches that
  look live but aren't: a split set to always one side, a flag that's off.
- **A runtime choice:** list every provider the code can pick, and where the choice is read (a database
  collection, a config file). Which one runs today can't be known from code: say so.
- **Not inference, but worth a note:** SDKs that send traces with prompts to a provider, AI in CI, dev
  scripts on production keys, keys given to functions but never read.
- **Leave out:** weight downloads, and provider calls that aren't billed (model lists, billing reads,
  status checks). List free calls (a free moderation API) but mark them free.

## One row per call

**One row per line that sends a request**, with its function. That is the unit every time, so two runs on
the same code give the same rows:

- One line that can send to several models (picked from config, or by the request) is one row; list the
  models.
- Two lines that send requests are two rows, even when they look alike.
- Asking for a submitted job's status or result is part of the submit's row, not a row of its own (the
  provider bills the job once): name where the result is fetched in the row's note.
- Callers that differ in who the call is for stay one row; say so in the row.
- Scripts, tests, evals, internal tools and code that looks dead are rows too, every run, with the reason
  in the note. Never list one in one run and drop it in the next.

For each row: what it does (a short name, lowercase with dashes, kept when the code moves), `file:line`
and that line's text copied exactly, provider and models, the kind of work (text, image, video, audio,
embedding), the language and package, what starts it (a request, a job, a webhook, a schedule), **how the
result comes back** (direct, stream, queue + webhook, polled until done, written to the database by a
worker, or inside another call), **who it's for** (where the code knows the user and the run at that point,
or what called it), how many billed calls one user action can make (retries, fallbacks, agent turns), the
account or key, whether it's live, and whether it's tracked. The fields: [calls-list.md](calls-list.md).

## Is it really tracked?

All of these, in the repo's own code and the library version it allows:

- the library covers this exact method and route (the providers list, and the library's module docs or
  source for anything unclear);
- `init()` runs in the process that makes the call, before the client is used, with its key reaching it;
- the user and the run are set around the call, or around the call that made it.

**Recorded wrong counts as not tracked:** a webhook that records the result before checking whether the
job already finished (a resent webhook records it twice), code that stops waiting on a provider without
cancelling it (the provider keeps billing, the record never finishes), sending records in a way that
slows the app's own work.

## Models you host yourself

A model the team deploys on its own GPU or serverless machines (on fal, Modal, RunPod, Replicate,
Baseten) bills for every second a machine is on, even when nothing calls it. So list each one, even when
nothing in this repo calls it: its name, the hardware, the minimum and maximum machines, what calls it, and
the calls it makes to others (rows "inside another call"). GPU work with no model still costs machine time:
list it too.

## Check the list against itself

Before finishing: every webhook handler has the call that sends work to it; every hosted model has a
caller (or is noted as called from outside); every key in the config and every secret given to a function
is used by a call on the list, or noted as unused.
