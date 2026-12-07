package anthropic

import (
	"testing"

	"github.com/spectrum-labs-tech/ai"
)

func TestNew_MissingAPIKey(t *testing.T) {
	t.Parallel()

	_, err := New(&ai.Config{APIKey: ""})
	if err == nil {
		t.Fatal("expected error for missing API key, got nil")
	}
}

func TestNew_DefaultModel(t *testing.T) {
	t.Parallel()

	p, err := New(&ai.Config{APIKey: "test-key"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	d, ok := p.(*Driver)
	if !ok {
		t.Fatal("expected *Driver type")
	}
	if d.model != ModelClaudeSonnet55 {
		t.Errorf("model = %q, want %q", d.model, ModelClaudeSonnet55)
	}
}

func TestDriverName(t *testing.T) {
	t.Parallel()

	p, err := New(&ai.Config{APIKey: "test-key"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := p.ProviderName(); got != "anthropic" {
		t.Errorf("ProviderName() = %q, want %q", got, "anthropic")
	}
	if got := p.ModelName(); got != ModelClaudeSonnet55 {
		t.Errorf("ModelName() = %q, want %q", got, ModelClaudeSonnet55)
	}
}

func TestMapBatchStatus(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name             string
		processingStatus string
		wantStatus       string
		wantDone         bool
	}{
		{
			name:             "in_progress maps to in_progress",
			processingStatus: "in_progress",
			wantStatus:       "in_progress",
			wantDone:         false,
		},
		{
			name:             "ended maps to completed",
			processingStatus: "ended",
			wantStatus:       "completed",
			wantDone:         true,
		},
		{
			name:             "unknown passes through",
			processingStatus: "canceling",
			wantStatus:       "canceling",
			wantDone:         false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			resp := &batchStatusResponse{
				ID:               "batch-123",
				ProcessingStatus: tc.processingStatus,
				CreatedAt:        "2026-01-01T00:00:00Z",
			}
			job := mapBatchStatus(resp, "claude-sonnet-4-6")
			if job.Status != tc.wantStatus {
				t.Errorf("Status = %q, want %q", job.Status, tc.wantStatus)
			}
			if job.Done != tc.wantDone {
				t.Errorf("Done = %v, want %v", job.Done, tc.wantDone)
			}
		})
	}
}

func TestCostPerMTokens(t *testing.T) {
	t.Parallel()

	tests := []struct {
		model             string
		wantInputPerM     float64
		wantCacheReadPerM float64
		wantOutputPerM    float64
	}{
		{ModelClaudeFable52, 8.00, 0.20, 40.00},
		{ModelClaudeFable51, 10.00, 0.25, 50.00},
		{ModelClaudeFable5, 10.00, 1.00, 50.00},
		{ModelClaudeOpus55, 4.00, 0.20, 20.00},
		{ModelClaudeOpus5, 5.00, 0.50, 25.00},
		{ModelClaudeSonnet55, 2.00, 0.10, 10.00},
		{ModelClaudeSonnet5, 2.00, 0.20, 10.00},
		{ModelClaudeHaiku55, 0.10, 0.01, 0.50},
		{ModelClaudeOpus48, 5.00, 0.50, 25.00},
		{ModelClaudeOpus47, 5.00, 0.50, 25.00},
		{ModelClaudeOpus46, 5.00, 0.50, 25.00},
		{ModelClaudeOpus45, 5.00, 0.50, 25.00},
		{ModelClaudeOpus41, 15.00, 1.50, 75.00},
		{ModelClaudeSonnet46, 3.00, 0.30, 15.00},
		{ModelClaudeSonnet45, 3.00, 0.30, 15.00},
		{ModelClaudeHaiku45, 1.00, 0.10, 5.00},
		{"unknown-model", 0, 0, 0},
	}

	for _, tc := range tests {
		t.Run(tc.model, func(t *testing.T) {
			t.Parallel()
			inputPerM, cacheReadPerM, outputPerM := CostPerMTokens(tc.model)
			if inputPerM != tc.wantInputPerM {
				t.Errorf("inputPerM = %v, want %v", inputPerM, tc.wantInputPerM)
			}
			if cacheReadPerM != tc.wantCacheReadPerM {
				t.Errorf("cacheReadPerM = %v, want %v", cacheReadPerM, tc.wantCacheReadPerM)
			}
			if outputPerM != tc.wantOutputPerM {
				t.Errorf("outputPerM = %v, want %v", outputPerM, tc.wantOutputPerM)
			}
		})
	}
}

func TestExtractTextContent(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		blocks []contentBlock
		want   string
	}{
		{
			name:   "single text block",
			blocks: []contentBlock{{Type: "text", Text: "hello"}},
			want:   "hello",
		},
		{
			name:   "first text block returned",
			blocks: []contentBlock{{Type: "text", Text: "first"}, {Type: "text", Text: "second"}},
			want:   "first",
		},
		{
			name:   "no text blocks returns empty",
			blocks: []contentBlock{{Type: "tool_use", Text: ""}},
			want:   "",
		},
		{
			name:   "empty blocks returns empty",
			blocks: []contentBlock{},
			want:   "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := extractTextContent(tc.blocks)
			if got != tc.want {
				t.Errorf("extractTextContent() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestUnwrapMarkdownJSONFence(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "json fenced with language",
			in:   "```json\n{\n  \"ok\": true\n}\n```",
			want: "{\n  \"ok\": true\n}",
		},
		{
			name: "json fenced without language",
			in:   "```\n{\"ok\":true}\n```",
			want: "{\"ok\":true}",
		},
		{
			name: "invalid json not unwrapped",
			in:   "```json\nnot-json\n```",
			want: "```json\nnot-json\n```",
		},
		{
			name: "non-json language not unwrapped",
			in:   "```text\n{\"ok\":true}\n```",
			want: "```text\n{\"ok\":true}\n```",
		},
		{
			name: "plain text unchanged",
			in:   "hello",
			want: "hello",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := unwrapMarkdownJSONFence(tc.in)
			if got != tc.want {
				t.Errorf("unwrapMarkdownJSONFence() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestCompletionUsage(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		model      string
		usage      anthropicUsage
		wantPrompt int
		wantCost   float64
	}{
		{
			name:       "the three prompt parts add up and are priced apart",
			model:      ModelClaudeSonnet55,
			usage:      anthropicUsage{InputTokens: 1_000_000, CacheCreationInputTokens: 1_000_000, CacheReadInputTokens: 1_000_000, OutputTokens: 1_000_000},
			wantPrompt: 3_000_000,
			wantCost:   2.00 + 2.50 + 0.10 + 10.00,
		},
		{
			name:       "haiku 5.5 at the long-prompt threshold",
			model:      ModelClaudeHaiku55,
			usage:      anthropicUsage{InputTokens: 40_000, CacheReadInputTokens: 60_000, OutputTokens: 1_000_000},
			wantPrompt: 100_000,
			wantCost:   0.004 + 0.0006 + 0.50,
		},
		{
			name:       "haiku 5.5 over it, cache reads counted",
			model:      ModelClaudeHaiku55,
			usage:      anthropicUsage{InputTokens: 40_001, CacheReadInputTokens: 60_000, OutputTokens: 1_000_000},
			wantPrompt: 100_001,
			wantCost:   40_001.0/1e6*0.50 + 0.003 + 2.50,
		},
		{
			name:       "unknown model",
			model:      "claude-next",
			usage:      anthropicUsage{InputTokens: 10, OutputTokens: 5},
			wantPrompt: 10,
			wantCost:   0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := completionUsage(tt.model, tt.usage)
			if got.PromptTokens != tt.wantPrompt || got.TotalTokens != tt.wantPrompt+tt.usage.OutputTokens {
				t.Errorf("prompt %d, total %d; want prompt %d", got.PromptTokens, got.TotalTokens, tt.wantPrompt)
			}
			if diff := got.Cost - tt.wantCost; diff > 1e-9 || diff < -1e-9 {
				t.Errorf("cost = %v, want %v", got.Cost, tt.wantCost)
			}
		})
	}
}
