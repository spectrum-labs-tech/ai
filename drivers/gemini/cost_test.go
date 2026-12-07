package gemini

import (
	"encoding/json"
	"testing"
	"time"
)

func TestCostPerMTokens(t *testing.T) {
	t.Parallel()

	in2026 := time.Date(2026, time.December, 31, 23, 59, 0, 0, time.UTC)
	in2027 := time.Date(2027, time.January, 1, 0, 0, 0, 0, time.UTC)
	tests := []struct {
		model                 string
		at                    time.Time
		input, cached, output float64
	}{
		{ModelGemini4Carbon, in2026, 4.00, 0.20, 20.00},
		{ModelGemini4Neon, in2026, 3.00, 0.15, 15.00},
		{ModelGemini4Hydrogen, in2026, 1.50, 0.075, 7.50},
		{ModelGemini38Flash, in2026, 0.75, 0.075, 3.75},
		{ModelGemini38Flash, in2027, 1.50, 0.15, 7.50},
		{ModelGemini36Flash, in2027, 1.50, 0.15, 7.50},
		{ModelGemini35Flash, in2026, 0.75, 0.075, 3.75}, // served by 3.6 Flash
		{ModelGemini35FlashLite, in2027, 0.30, 0.03, 2.50},
		{ModelGemini31FlashLite, in2026, 0.25, 0.025, 1.50},
		{ModelGemini31ProPreview, in2026, 2.00, 0.20, 12.00},
		{"gemini-next", in2026, 0, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.model+"/"+tt.at.Format("2006"), func(t *testing.T) {
			t.Parallel()
			input, cached, output := costPerMTokens(tt.model, tt.at)
			if input != tt.input || cached != tt.cached || output != tt.output {
				t.Errorf("got %v/%v/%v, want %v/%v/%v", input, cached, output, tt.input, tt.cached, tt.output)
			}
		})
	}
}

func TestGeminiInlinedResponsesUnmarshal(t *testing.T) {
	t.Parallel()

	item := `{"metadata":{"key":"a"},"response":{"candidates":[{"content":{"parts":[{"text":"{}"}]}}]}}`
	tests := []struct {
		name string
		body string
		want int
	}{
		{"wrapped in an object, as the API returns it", `{"inlinedResponses":{"inlinedResponses":[` + item + `]}}`, 1},
		{"bare list", `{"inlinedResponses":[` + item + `,` + item + `]}`, 2},
		{"a results file instead", `{"responsesFile":"files/x"}`, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var got GeminiBatchResponseObj
			if err := json.Unmarshal([]byte(tt.body), &got); err != nil {
				t.Fatalf("Unmarshal() error = %v", err)
			}
			if len(got.InlinedResponses) != tt.want {
				t.Fatalf("got %d responses, want %d", len(got.InlinedResponses), tt.want)
			}
			if tt.want > 0 && got.InlinedResponses[0].Metadata.Key != "a" {
				t.Errorf("first key = %q, want a", got.InlinedResponses[0].Metadata.Key)
			}
		})
	}
}

func TestMapGeminiBatchStatus(t *testing.T) {
	t.Parallel()

	tests := []struct {
		state      string
		done       bool
		wantStatus string
		completed  bool
		failed     bool
	}{
		{"BATCH_STATE_PENDING", false, "in_progress", false, false},
		{"BATCH_STATE_RUNNING", false, "in_progress", false, false},
		{"BATCH_STATE_SUCCEEDED", true, "completed", true, false},
		{"JOB_STATE_SUCCEEDED", true, "completed", true, false},
		{"BATCH_STATE_FAILED", true, "failed", false, true},
		{"BATCH_STATE_EXPIRED", true, "expired", false, false},
		{"BATCH_STATE_NEW_THING", false, "BATCH_STATE_NEW_THING", false, false},
	}
	for _, tt := range tests {
		t.Run(tt.state, func(t *testing.T) {
			t.Parallel()
			op := &GeminiBatchOperation{Name: "batches/x", Done: tt.done}
			op.Metadata.State = tt.state
			job := mapGeminiBatch(op, defaultModel)
			if job.Status != tt.wantStatus {
				t.Errorf("Status = %q, want %q", job.Status, tt.wantStatus)
			}
			if (job.CompletedAt != nil) != tt.completed || (job.FailedAt != nil) != tt.failed {
				t.Errorf("CompletedAt set %v, FailedAt set %v", job.CompletedAt != nil, job.FailedAt != nil)
			}
		})
	}
}
