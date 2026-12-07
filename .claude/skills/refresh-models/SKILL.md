---
name: refresh-models
description: Refresh this library's model data from the providers' own pages - model constants, default models, price tables and shutdown notes for the OpenAI, Anthropic and Gemini drivers - and prove it with the paid tests. Use when a provider releases, reprices or retires a model, when a default model is about to shut down, or when asked to update models or pricing.
---

# Refreshing model data

Each driver carries a **snapshot** of its provider: model ID constants, a default model, and a
price table that turns token usage into `CompletionUsage.Cost`. Providers change all three every
few weeks. A refresh brings the snapshot back in line with the provider's pages and ends with the
paid tests green on the new defaults.

Otium is outside this: its tiers and prices are ours, changed only on the owner's word.

## 1. Read the sources

Read every page below in full for each provider being refreshed. Take IDs and prices from these
pages and the live model list only; training memory is stale by definition here.

| Provider | Prices | Lifecycle | Live IDs |
|---|---|---|---|
| OpenAI | `https://developers.openai.com/api/docs/pricing` | `https://developers.openai.com/api/docs/deprecations` | `task models/openai` |
| Anthropic | `https://platform.claude.com/docs/en/about-claude/pricing.md` | `https://platform.claude.com/docs/en/about-claude/models/overview.md` | `task models/anthropic` |
| Gemini | `https://aistudio.google.com/docs/pricing` | `https://aistudio.google.com/docs/deprecations` | `task models/gemini` |

- The Gemini pricing page is longer than one fetch returns: read on from the offset the fetch
  reports until the page ends.
- A pricing page lists models the API key cannot call, and the live list has aliases with no
  price. A model gets a constant when it is on **both**.

Done when, for each provider, you hold a table of every current text model: ID, input, cached
input and output price per million tokens, and any shutdown date or routing note.

## 2. Update each driver

Per driver, the snapshot lives in five places. Change all five together:

1. **Constants** at the top of `drivers/<provider>/driver.go`, newest first.
2. **Default model** in `New` (`defaultModel` for Gemini).
3. **Price table**: `CostPerMTokens` (`drivers/openai/driver.go`, `drivers/anthropic/client.go`),
   `costPerMTokens` (`drivers/gemini/driver.go`). Update its "checked against ... on <date>" comment.
4. **Tests**: the price table tests and `TestNew_DefaultModel`; the paid tests' model
   (`driver_paid_test.go`, `stream_paid_test.go`), which is the provider's cheapest current model.
5. **README.md**: the "Default models" table and its checked-on date.

Rules the pages do not tell you:

- **Default tier is fixed.** OpenAI and Gemini default to the smallest current model, Anthropic to
  the middle one (Sonnet). A refresh moves the default to the newest model of that tier; moving it
  to another tier is the owner's decision.
- **Retired models keep their constant and price**, with a comment giving the shutdown date and
  replacement. Callers' stored usage rows still name them.
- **A routed model is priced as its target.** When a provider serves an old ID from a newer model
  (Gemini 3.5 Flash from 3.6 Flash), the old constant shares the newer model's case.
- **A dated price change goes in the table as a date switch**, as `flashPriceRise` does in the
  Gemini driver, so the cost is right on both sides of the date without another refresh.
- **A price that depends on prompt length** is applied where usage is costed, as
  `completionUsage` does for Claude Haiku 5.5 over 100,000 tokens. Long-context surcharges not
  modelled are named in the table's comment and the README.
- **Anthropic cache-read price is not always 0.1x input.** Copy the "cache hits" column per model.
- **OpenAI model families that take no temperature** are listed by prefix in `temperatureFor`; a
  new family (`gpt-7`) is added there and to `temperature_test.go`.

Done when `gofmt -l .` prints nothing and `task` (vet and unit tests) passes.

## 3. Prove it against the live APIs

The paid tests spend real money, a few cents a run: get the owner's go-ahead once per refresh.

```
task test/paid PKG="-v ./drivers/openai/ ./drivers/anthropic/ ./drivers/gemini/"
```

The batch tests take two to five minutes each. A failure here is a finding, not noise: the pages
do not say which request shapes a model accepts, so this run is the only check that the new
default works with the driver as written. What it has caught before:

- OpenAI models that refuse function tools on Chat Completions (`gpt-6.2-sol`, `gpt-6.1-sol`), or
  accept them only at `reasoning_effort: "none"`. Record a new one in the comment above the
  OpenAI constants and keep it out of `TestStreamWithTools_Paid`.
- Gemini changing a response shape or state name under the driver.

Fix the driver when the API changed; pick another model when the model cannot do the job. Add a
unit test for whatever the paid run exposed, so it fails next time without spending money.

Done when the three packages report `ok`.

## 4. Hand over

Commit locally with the files staged by path. The report to the owner states:

- each default, old to new, and why;
- every model with a shutdown date inside the next six months, with its replacement: projects
  that use this library pin their own models, and this is their warning;
- anything left unmodelled or untested (Otium runs only with `OTIUM_API_KEY` in `.env`).

Pushing and tagging the release is the owner's.
