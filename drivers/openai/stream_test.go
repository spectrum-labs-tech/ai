package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/spectrum-labs-tech/ai"
)

// sse renders events as a server-sent event body, ending with [DONE].
func sse(events ...string) string {
	var b strings.Builder
	for _, e := range events {
		b.WriteString("data: " + e + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

func TestReadChatCompletionStream(t *testing.T) {
	t.Parallel()

	t.Run("content and usage", func(t *testing.T) {
		t.Parallel()
		body := sse(
			`{"model":"gpt-6-luna","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
			`{"choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}`,
			`{"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":4}}}`,
		)
		var deltas []string
		resp, err := readChatCompletionStream(strings.NewReader(body), func(d string) { deltas = append(deltas, d) })
		if err != nil {
			t.Fatalf("readChatCompletionStream() error = %v", err)
		}
		if got := strings.Join(deltas, "|"); got != "Hel|lo" {
			t.Errorf("deltas = %q, want Hel|lo", got)
		}
		choice := resp.Choices[0]
		if choice.Message.Content != "Hello" || choice.FinishReason != "stop" {
			t.Errorf("message = %q finish %q, want Hello stop", choice.Message.Content, choice.FinishReason)
		}
		if resp.Model != "gpt-6-luna" || resp.Usage.PromptTokens != 10 || resp.Usage.CompletionTokens != 2 ||
			resp.Usage.PromptTokensDetails == nil || resp.Usage.PromptTokensDetails.CachedTokens != 4 {
			t.Errorf("model %q usage %+v", resp.Model, resp.Usage)
		}
	})

	t.Run("parallel tool calls assembled by index", func(t *testing.T) {
		t.Parallel()
		body := sse(
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"search","arguments":""}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"lookup","arguments":"{\"id\""}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":\"bcg\"}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":":7}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		)
		resp, err := readChatCompletionStream(strings.NewReader(body), nil)
		if err != nil {
			t.Fatalf("readChatCompletionStream() error = %v", err)
		}
		msg := resp.Choices[0].Message
		if msg.Content != nil {
			t.Errorf("content = %v, want nil on a tool-call-only turn", msg.Content)
		}
		want := []ToolCall{
			{ID: "call_a", Type: "function", Function: ToolCallFunction{Name: "search", Arguments: `{"q":"bcg"}`}},
			{ID: "call_b", Type: "function", Function: ToolCallFunction{Name: "lookup", Arguments: `{"id":7}`}},
		}
		if len(msg.ToolCalls) != len(want) {
			t.Fatalf("tool calls = %+v, want %+v", msg.ToolCalls, want)
		}
		for i := range want {
			if msg.ToolCalls[i] != want[i] {
				t.Errorf("tool call %d = %+v, want %+v", i, msg.ToolCalls[i], want[i])
			}
		}
	})

	failures := []struct {
		name string
		body string
	}{
		{"cut off before DONE", "data: " + `{"choices":[{"index":0,"delta":{"content":"Hel"}}]}` + "\n\n"},
		{"error event", sse(`{"error":{"message":"overloaded","type":"server_error"}}`)},
		{"malformed chunk", sse(`{"choices":[`)},
	}
	for _, tt := range failures {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if _, err := readChatCompletionStream(strings.NewReader(tt.body), nil); err == nil {
				t.Error("readChatCompletionStream() error = nil, want an error")
			}
		})
	}
}

// TestStreamWithTools runs a turn of one tool round and a final answer, and checks what the
// model was sent, what the caller was streamed and the usage recorded across both requests.
func TestStreamWithTools(t *testing.T) {
	t.Parallel()

	provider, err := New(&ai.Config{APIKey: "test-key", BaseURL: "https://example.invalid/v1", Model: ModelGPT6Luna})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	driver := provider.(*Driver)

	var requests []ChatCompletionRequest
	driver.client.httpClient.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		_ = r.Body.Close()
		var req ChatCompletionRequest
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Errorf("request body: %v", err)
		}
		requests = append(requests, req)

		body := sse(
			`{"choices":[{"index":0,"delta":{"content":"Let me check."}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search","arguments":"{\"q\":\"bcg\"}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110}}`,
		)
		if len(requests) == 2 {
			body = sse(
				`{"choices":[{"index":0,"delta":{"content":"{\"response\":"}}]}`,
				`{"choices":[{"index":0,"delta":{"content":"\"ok\"}"}}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				`{"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":20,"total_tokens":220}}`,
			)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader(body)),
		}, nil
	})

	var events []string
	var toolCalls []ai.ToolCallRequest
	recorder := &ai.UsageRecorder{}
	got, err := driver.StreamWithTools(
		ai.WithUsageRecorder(context.Background(), recorder),
		"system", "user", "",
		[]ai.ToolDefinition{{Name: "search", Parameters: json.RawMessage(`{"type":"object"}`)}},
		ai.Options{ReasoningEffort: "none"},
		func(_ context.Context, calls []ai.ToolCallRequest) ([]ai.ToolCallResult, error) {
			toolCalls = calls
			events = append(events, "tools")
			return []ai.ToolCallResult{{ID: calls[0].ID, Content: `{"results":[]}`}}, nil
		},
		ai.StreamCallbacks{
			Text:    func(d string) { events = append(events, "text:"+d) },
			Discard: func() { events = append(events, "discard") },
		},
	)
	if err != nil {
		t.Fatalf("StreamWithTools() error = %v", err)
	}
	if got != `{"response":"ok"}` {
		t.Errorf("answer = %q", got)
	}
	wantEvents := `text:Let me check.,discard,tools,text:{"response":,text:"ok"}`
	if gotEvents := strings.Join(events, ","); gotEvents != wantEvents {
		t.Errorf("events = %s\n       want %s", gotEvents, wantEvents)
	}
	if len(toolCalls) != 1 || toolCalls[0].Name != "search" || toolCalls[0].ArgsJSON != `{"q":"bcg"}` {
		t.Errorf("tool calls = %+v", toolCalls)
	}

	if len(requests) != 2 {
		t.Fatalf("requests = %d, want 2", len(requests))
	}
	for i, req := range requests {
		if !req.Stream || req.StreamOptions == nil || !req.StreamOptions.IncludeUsage {
			t.Errorf("request %d: stream %v options %+v, want a stream with usage", i, req.Stream, req.StreamOptions)
		}
		if req.ReasoningEffort != "none" {
			t.Errorf("request %d: reasoning_effort = %q, want none", i, req.ReasoningEffort)
		}
	}
	// The second request carries the tool round: system, user, assistant tool call, tool result.
	if msgs := requests[1].Messages; len(msgs) != 4 || msgs[2].ToolCalls[0].ID != "call_1" || msgs[3].ToolCallID != "call_1" {
		t.Errorf("second request messages = %+v", requests[1].Messages)
	}

	usage := recorder.Usage()
	if usage == nil || usage.PromptTokens != 300 || usage.CompletionTokens != 30 {
		t.Fatalf("usage = %+v, want 300 prompt and 30 completion tokens", usage)
	}
	if usage.Cost <= 0 {
		t.Errorf("cost = %v, want a price for %s", usage.Cost, ModelGPT6Luna)
	}
}

func TestReasoningEffortIsSentOnlyWhenSet(t *testing.T) {
	t.Parallel()
	d := &Driver{model: ModelGPT6Luna}
	for _, tt := range []struct {
		effort string
		want   bool
	}{{"none", true}, {"", false}} {
		raw, err := json.Marshal(d.buildChatCompletionRequest("s", "u", "", ai.Options{ReasoningEffort: tt.effort}))
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Contains(string(raw), `"reasoning_effort":"none"`); got != tt.want {
			t.Errorf("effort %q: body %s", tt.effort, raw)
		}
		if strings.Contains(string(raw), "stream") {
			t.Errorf("effort %q: an unstreamed request mentions stream: %s", tt.effort, raw)
		}
	}
}
