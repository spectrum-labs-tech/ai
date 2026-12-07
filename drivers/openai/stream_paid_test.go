//go:build paid_integration

package openai_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/spectrum-labs-tech/ai"
	"github.com/spectrum-labs-tech/ai/drivers/openai"
)

// TestStreamWithTools_Paid runs one streamed turn with a tool round against each model a
// chat product would use, at the lowest reasoning effort the model takes. It is the check
// that a model accepts tools, a JSON answer, streaming and that effort together on Chat
// Completions, which the model pages do not state consistently.
func TestStreamWithTools_Paid(t *testing.T) {
	t.Parallel()

	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		t.Fatal("OPENAI_API_KEY env var is required for paid integration tests")
	}

	tests := []struct {
		model  string
		effort string
	}{
		{openai.ModelGPT6Luna, "none"},
		{openai.ModelGPT61Terra, "none"},
		// Not gpt-6.2-sol or gpt-6.1-sol: they refuse function tools on this endpoint.
		{openai.ModelGPT6Sol, "none"},
		{openai.ModelGPT56Luna, "none"},
	}
	for _, tt := range tests {
		t.Run(tt.model+"/"+tt.effort, func(t *testing.T) {
			t.Parallel()

			provider, err := ai.New(&ai.Config{Provider: "openai", APIKey: apiKey, Model: tt.model})
			if err != nil {
				t.Fatalf("create provider: %v", err)
			}
			defer func() { _ = provider.Close() }()
			streamer, ok := provider.(ai.StreamingAgentProvider)
			if !ok {
				t.Fatal("openai driver does not implement ai.StreamingAgentProvider")
			}

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			recorder := &ai.UsageRecorder{}
			ctx = ai.WithUsageRecorder(ctx, recorder)

			var (
				start     = time.Now()
				firstText time.Duration
				streamed  strings.Builder
				toolRuns  int
			)
			answer, err := streamer.StreamWithTools(ctx,
				`Answer with one JSON object: {"response": string}. Use the lookup_price tool for any price.`,
				"How much is the part with SKU A-17?", "",
				[]ai.ToolDefinition{{
					Name:        "lookup_price",
					Description: "Price in USD of a part by SKU.",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"],"additionalProperties":false}`),
				}},
				ai.Options{ReasoningEffort: tt.effort},
				func(_ context.Context, calls []ai.ToolCallRequest) ([]ai.ToolCallResult, error) {
					toolRuns++
					results := make([]ai.ToolCallResult, len(calls))
					for i, c := range calls {
						results[i] = ai.ToolCallResult{ID: c.ID, Content: `{"sku":"A-17","price_usd":41.5}`}
					}
					return results, nil
				},
				ai.StreamCallbacks{
					Text: func(d string) {
						if firstText == 0 {
							firstText = time.Since(start)
						}
						streamed.WriteString(d)
					},
					Discard: func() { streamed.Reset(); firstText = 0 },
				},
			)
			if err != nil {
				t.Fatalf("StreamWithTools() error = %v", err)
			}
			if toolRuns == 0 {
				t.Error("the model answered without calling the tool")
			}
			if streamed.String() != answer {
				t.Errorf("streamed text %q differs from the answer %q", streamed.String(), answer)
			}
			var out struct {
				Response string `json:"response"`
			}
			if err := json.Unmarshal([]byte(answer), &out); err != nil || !strings.Contains(out.Response, "41.5") {
				t.Errorf("answer = %q (parse error %v), want the tool's price", answer, err)
			}
			usage := recorder.Usage()
			if usage == nil || usage.Cost <= 0 {
				t.Errorf("usage = %+v, want tokens and a cost", usage)
			}
			t.Logf("%s effort=%s: first text %v, total %v, usage %+v",
				tt.model, tt.effort, firstText.Round(10*time.Millisecond), time.Since(start).Round(10*time.Millisecond), usage)
		})
	}
}

// TestStreamWithTools_Image_Paid sends an image with tools defined to the models a chat
// product uses for vision turns: the combination of image input, function tools and effort
// "none" on Chat Completions. The image is generated here and sent inline, so the result
// does not depend on the API fetching a URL.
func TestStreamWithTools_Image_Paid(t *testing.T) {
	t.Parallel()

	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		t.Fatal("OPENAI_API_KEY env var is required for paid integration tests")
	}

	img := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			img.Set(x, y, color.RGBA{R: 0xff, A: 0xff})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	imageURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())

	for _, model := range []string{openai.ModelGPT6Sol, openai.ModelGPT6Luna} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			provider, err := ai.New(&ai.Config{Provider: "openai", APIKey: apiKey, Model: model})
			if err != nil {
				t.Fatalf("create provider: %v", err)
			}
			defer func() { _ = provider.Close() }()

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			answer, err := provider.(ai.StreamingAgentProvider).StreamWithTools(ctx,
				`Answer with one JSON object: {"response": string}.`,
				"What single color fills this image? One word.", "",
				[]ai.ToolDefinition{{
					Name:        "lookup_price",
					Description: "Price in USD of a part by SKU.",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"],"additionalProperties":false}`),
				}},
				ai.Options{ReasoningEffort: "none", ImageURL: imageURL},
				func(_ context.Context, calls []ai.ToolCallRequest) ([]ai.ToolCallResult, error) {
					results := make([]ai.ToolCallResult, len(calls))
					for i, c := range calls {
						results[i] = ai.ToolCallResult{ID: c.ID, Content: `{"error":"not needed"}`}
					}
					return results, nil
				},
				ai.StreamCallbacks{},
			)
			if err != nil {
				t.Fatalf("StreamWithTools() error = %v", err)
			}
			if !strings.Contains(strings.ToLower(answer), "red") {
				t.Errorf("answer = %q, want it to name red", answer)
			}
		})
	}
}
