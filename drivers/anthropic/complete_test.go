package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/spectrum-labs-tech/ai"
)

// fakeMessages answers /messages with the given stop reason and text, and hands back the
// request it received.
func fakeMessages(t *testing.T, stopReason, text string) (*Driver, *map[string]any) {
	t.Helper()
	d, got, _ := fakeServer(t, stopReason, text, "m")
	return d, got
}

// fakeServer is fakeMessages that also names the answering model and hands back the
// request's beta header.
func fakeServer(t *testing.T, stopReason, text, model string) (*Driver, *map[string]any, *string) {
	t.Helper()
	var got map[string]any
	var beta string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		beta = r.Header.Get("anthropic-beta")
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("decode request: %v", err)
		}
		content := []map[string]any{{"type": "thinking", "thinking": "..."}}
		if text != "" {
			content = append(content, map[string]any{"type": "text", "text": text})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_1", "type": "message", "role": "assistant", "model": model,
			"content": content, "stop_reason": stopReason,
			"usage": map[string]any{"input_tokens": 10, "output_tokens": 5},
		})
	}))
	t.Cleanup(srv.Close)
	p, err := New(&ai.Config{APIKey: "k", Model: ModelClaudeOpus55, BaseURL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	return p.(*Driver), &got, &beta
}

func TestCompleteSendsEffort(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		effort string
		want   any // output_config in the request, nil when absent
	}{
		{"high", map[string]any{"effort": "high"}},
		{"", nil},
		{"none", nil},
	} {
		d, got := fakeMessages(t, "end_turn", "hello")
		text, err := d.Complete(context.Background(), "sys", "user", "", ai.Options{ReasoningEffort: c.effort})
		if err != nil || text != "hello" {
			t.Fatalf("effort %q: Complete = %q, %v", c.effort, text, err)
		}
		oc, ok := (*got)["output_config"]
		if c.want == nil && ok {
			t.Errorf("effort %q: sent output_config %v", c.effort, oc)
		}
		if c.want != nil {
			if b1, _ := json.Marshal(oc); string(b1) != mustJSON(c.want) {
				t.Errorf("effort %q: output_config = %s, want %s", c.effort, b1, mustJSON(c.want))
			}
		}
	}
}

func TestCompleteStopReasons(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		stop, text string
		want       error
	}{
		{"refusal", "", ai.ErrRefused},
		{"max_tokens", "half a sente", ai.ErrTruncated},
	} {
		d, _ := fakeMessages(t, c.stop, c.text)
		rec := &ai.UsageRecorder{}
		ctx := ai.WithUsageRecorder(context.Background(), rec)
		text, err := d.Complete(ctx, "sys", "user", "", ai.Options{})
		if !errors.Is(err, c.want) || text != "" {
			t.Errorf("stop %s: Complete = %q, %v; want %v", c.stop, text, err, c.want)
		}
		if u := rec.Usage(); u == nil || u.CompletionTokens != 5 {
			t.Errorf("stop %s: usage = %+v, want it recorded", c.stop, u)
		}
	}
}

func mustJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func TestCompleteFallback(t *testing.T) {
	t.Parallel()
	d, got, beta := fakeServer(t, "end_turn", "rescued", ModelClaudeOpus48)
	rec := &ai.UsageRecorder{}
	text, err := d.Complete(ai.WithUsageRecorder(context.Background(), rec), "sys", "user", "", ai.Options{Fallback: true})
	if err != nil || text != "rescued" {
		t.Fatalf("Complete = %q, %v", text, err)
	}
	if (*got)["fallbacks"] != "default" || *beta != fallbackBeta {
		t.Errorf("fallbacks = %v, beta = %q", (*got)["fallbacks"], *beta)
	}
	if u := rec.Usage(); u == nil || u.Model != ModelClaudeOpus48 {
		t.Errorf("usage = %+v, want the answering model", u)
	}

	d, got, beta = fakeServer(t, "end_turn", "plain", ModelClaudeOpus55)
	if _, err := d.Complete(context.Background(), "sys", "user", "", ai.Options{}); err != nil {
		t.Fatal(err)
	}
	if _, ok := (*got)["fallbacks"]; ok || *beta != "" {
		t.Errorf("without Fallback: fallbacks %v, beta %q", (*got)["fallbacks"], *beta)
	}
}

func TestTimeoutConfig(t *testing.T) {
	t.Parallel()
	p, err := New(&ai.Config{APIKey: "k", Timeout: 10 * time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.(*Driver).client.httpClient.Timeout; got != 10*time.Minute {
		t.Errorf("timeout = %v, want 10m", got)
	}
	p, _ = New(&ai.Config{APIKey: "k"})
	if got := p.(*Driver).client.httpClient.Timeout; got != 60*time.Second {
		t.Errorf("default timeout = %v, want 60s", got)
	}
}
