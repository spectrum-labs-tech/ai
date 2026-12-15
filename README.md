# github.com/spectrum-labs-tech/ai

A minimal Go library for structured AI completions. Uses a `database/sql`-style driver registry so you import only the providers you need.

## Install

```
go get github.com/spectrum-labs-tech/ai
```

Import the driver(s) you want alongside the root package:

```go
import (
    "github.com/spectrum-labs-tech/ai"
    _ "github.com/spectrum-labs-tech/ai/drivers/openai"
    // _ "github.com/spectrum-labs-tech/ai/drivers/anthropic"
    // _ "github.com/spectrum-labs-tech/ai/drivers/gemini"
    // _ "github.com/spectrum-labs-tech/ai/drivers/otium"
)
```

The `otium` driver targets an OpenAI-compatible endpoint and **requires** `Config.BaseURL`
(it is never defaulted) — set it to your Otium endpoint, e.g. `ai.New(&ai.Config{Provider:
"otium", APIKey: key, BaseURL: url, Model: otium.ModelOtiumMedium})`.

## Quick start

```go
p, err := ai.New(&ai.Config{
    Provider: "openai",
    APIKey:   os.Getenv("OPENAI_API_KEY"),
    Model:    openai.ModelGPT6Luna,
})
if err != nil {
    log.Fatal(err)
}
defer p.Close()

const schema = `{
    "type": "object",
    "properties": {
        "summary": {"type": "string"}
    },
    "required": ["summary"],
    "additionalProperties": false
}`

result, err := p.Complete(ctx, "You are a summarizer.", "Summarize: "+text, schema, ai.Options{})
```

## Structured output

Every `Complete` call accepts a JSON Schema string. The provider enforces it via its native structured-output API (OpenAI response format, Anthropic tool use, Gemini controlled generation). The return value is always a raw JSON string matching your schema.

## Token usage

Wrap your context with a `UsageRecorder` to capture tokens and estimated cost:

```go
rec := &ai.UsageRecorder{}
ctx = ai.WithUsageRecorder(ctx, rec)

result, err := p.Complete(ctx, system, user, schema, ai.Options{})

if u := rec.Usage(); u != nil {
    fmt.Printf("tokens: %d prompt / %d completion, cost: $%.6f\n",
        u.PromptTokens, u.CompletionTokens, u.Cost)
}
```

## Async batch

Drivers implement `BatchProvider` for provider-managed async batches (typically ~50 % cheaper):

```go
bp := p.(ai.BatchProvider)

job, err := bp.SubmitBatch(ctx, []ai.BatchRequest{
    {CustomID: "row-1", SystemPrompt: system, UserPrompt: user1, JSONSchema: schema},
    {CustomID: "row-2", SystemPrompt: system, UserPrompt: user2, JSONSchema: schema},
}, ai.BatchOptions{})

// Poll until job.Done, then:
results, err := bp.GetBatchResults(ctx, job.ID)
```

## Agent / tool-calling loop

Drivers that implement `AgentProvider` run a multi-turn tool loop:

```go
ap := p.(ai.AgentProvider)

result, err := ap.CompleteWithTools(ctx, system, user, schema,
    []ai.ToolDefinition{{Name: "lookup", Description: "...", Parameters: paramsSchema}},
    ai.Options{},
    func(ctx context.Context, calls []ai.ToolCallRequest) ([]ai.ToolCallResult, error) {
        // execute each tool call and return results
    },
)
```

To show the answer while it is written, use `StreamingAgentProvider` (the OpenAI driver
implements it). `StreamWithTools` is `CompleteWithTools` with callbacks: `Text` receives
each piece of the answer as it arrives, and `Discard` says the text so far was not the
answer (the model went on to call a tool), so the caller should drop it. The return value
is the whole answer, as before.

```go
sp := p.(ai.StreamingAgentProvider)

result, err := sp.StreamWithTools(ctx, system, user, schema, tools,
    ai.Options{ReasoningEffort: "none"}, execTools,
    ai.StreamCallbacks{
        Text:    func(delta string) { fmt.Print(delta) },
        Discard: func() { /* clear what was shown */ },
    },
)
```

`Options.ReasoningEffort` is passed to OpenAI as `reasoning_effort`. On Chat Completions,
which the driver uses, the GPT-5.4 and later models take function tools only at `"none"`;
left empty, the model's default applies and a tool call is refused. `gpt-6.2-sol` and
`gpt-6.1-sol` take no tools on this endpoint at any effort. Anthropic gets it as
`output_config.effort` (`"low"` to `"max"`); `"none"` sends nothing there.

## Errors

`Complete` wraps two sentinel errors for answers that are not usable, so callers can tell them
from a failed call with `errors.Is`:

- `ai.ErrRefused`: the model declined the request. Retrying the same prompt is usually refused
  again.
- `ai.ErrTruncated`: the answer hit the output token limit and is incomplete. Raise
  `Options.MaxTokens` rather than retrying at the same limit.

The Anthropic driver reports both from the response's stop reason; token usage is still recorded
for them, as both are billed.

`Options.Fallback` lets the provider answer a declined request with a fallback model in the same
call (Anthropic: `fallbacks: "default"`). `CompletionUsage.Model` names the model that answered;
`ErrRefused` then means the fallback declined too.

## Default models

A driver created without `Config.Model` uses a current model of the tier it always has:
the smallest for OpenAI and Gemini, the middle one for Anthropic and Otium.

| Driver | Default |
|---|---|
| `drivers/openai` | `gpt-6-luna` |
| `drivers/anthropic` | `claude-sonnet-5-5` |
| `drivers/gemini` | `gemini-3.5-flash-lite` |
| `drivers/otium` | `otium-medium` |

Each driver's price table (used for `CompletionUsage.Cost`) was last checked against the
provider's pricing page on 2026-12-07. Costs are at standard rates: batch discounts and
long-context surcharges are not applied, except Claude Haiku 5.5's higher price for
prompts over 100,000 tokens.

## Drivers

| Import path | Provider | Complete | Batch | Agent (tool loop) | Vision |
|---|---|:---:|:---:|:---:|:---:|
| `drivers/openai` | OpenAI | ✅ | ✅ | ✅ (and streamed) | ✅ |
| `drivers/anthropic` | Anthropic | ✅ | ✅ | ❌ | ❌ |
| `drivers/gemini` | Google Gemini | ✅ | ✅ | ❌ | ❌ |
| `drivers/otium` | Otium (OpenAI-compatible) | ✅ | ✅ | ❌ | ✅ |

Agent and vision support for Anthropic and Gemini are not yet implemented.

## Dynamic factory

`NewProviderFactory` returns a `ProviderFactory` that constructs a `BatchProvider` on demand, useful when different tasks use different models:

```go
factory := ai.NewProviderFactory("openai", os.Getenv("OPENAI_API_KEY"))

bp, err := factory(openai.ModelGPT6Luna)
```

## Testing

Unit tests require no API keys:

```
go test ./...
```

Paid integration tests hit live APIs and require the relevant `*_API_KEY` environment variable:

```
go test -tags=paid_integration ./...
```

## Roadmap

- **Streaming for the other drivers** — only OpenAI implements `StreamingAgentProvider`.
- **OpenAI Responses API** — the only way to use tools with `gpt-6.2-sol` and `gpt-6.1-sol`.
- **Agent and vision support** for Anthropic and Gemini drivers.
- **Driver support for self-hosted inference** (e.g., vLLM, Ollama).

## License

MIT — see [LICENSE](LICENSE).
