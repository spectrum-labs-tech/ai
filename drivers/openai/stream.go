package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// maxStreamLine bounds one server-sent event. A chunk carries a few tokens, so this is
// far above anything the API sends.
const maxStreamLine = 4 << 20

// chatCompletionChunk is one event of a streamed chat completion.
type chatCompletionChunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Delta struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *Usage          `json:"usage"`
	Error json.RawMessage `json:"error"`
}

// StreamChatCompletion calls the chat completions API with streaming on and returns the
// same response CreateChatCompletion would, assembled from the stream. onContent, when not
// nil, receives each piece of the message content as it arrives.
//
// Only the request is retried (by the transport, on 429 and 5xx before any body is read);
// a stream that breaks part-way is an error, since the pieces already delivered cannot be
// taken back.
func (c *Client) StreamChatCompletion(ctx context.Context, req *ChatCompletionRequest, onContent func(delta string)) (*ChatCompletionResponse, error) {
	streamReq := *req
	streamReq.Stream = true
	streamReq.StreamOptions = &StreamOptions{IncludeUsage: true}

	bodyBytes, err := json.Marshal(&streamReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, "POST", c.baseURL+"/chat/completions", bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("HTTP request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return nil, &APIError{StatusCode: resp.StatusCode, Body: string(respBody)}
	}
	return readChatCompletionStream(resp.Body, onContent)
}

// readChatCompletionStream assembles a streamed chat completion. A stream that ends
// without its [DONE] event was cut off, and is an error.
func readChatCompletionStream(body io.Reader, onContent func(delta string)) (*ChatCompletionResponse, error) {
	var (
		out       ChatCompletionResponse
		content   strings.Builder
		toolCalls []ToolCall
		finish    string
		done      bool
	)

	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64<<10), maxStreamLine)
	for scanner.Scan() && !done {
		data, ok := strings.CutPrefix(scanner.Text(), "data:")
		if !ok {
			continue // blank separators, comments and other SSE fields
		}
		data = strings.TrimSpace(data)
		if data == "[DONE]" {
			done = true
			break
		}

		var chunk chatCompletionChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil, fmt.Errorf("failed to parse stream chunk: %w", err)
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			return nil, &APIError{StatusCode: http.StatusOK, Body: string(chunk.Error)}
		}
		if chunk.Model != "" {
			out.Model = chunk.Model
		}
		if chunk.Usage != nil {
			out.Usage = *chunk.Usage
		}
		if len(chunk.Choices) == 0 {
			continue
		}

		choice := chunk.Choices[0]
		if choice.FinishReason != "" {
			finish = choice.FinishReason
		}
		if choice.Delta.Content != "" {
			content.WriteString(choice.Delta.Content)
			if onContent != nil {
				onContent(choice.Delta.Content)
			}
		}
		// A tool call arrives as a first piece carrying its id and name, then pieces of
		// its arguments, each addressed by the call's index.
		for _, tc := range choice.Delta.ToolCalls {
			if tc.Index < 0 {
				continue
			}
			for len(toolCalls) <= tc.Index {
				toolCalls = append(toolCalls, ToolCall{Type: "function"})
			}
			call := &toolCalls[tc.Index]
			if tc.ID != "" {
				call.ID = tc.ID
			}
			call.Function.Name += tc.Function.Name
			call.Function.Arguments += tc.Function.Arguments
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("failed to read stream: %w", err)
	}
	if !done {
		return nil, fmt.Errorf("stream ended before it was complete")
	}

	msg := Message{Role: "assistant", ToolCalls: toolCalls}
	// A tool-call-only turn has null content, as in the unstreamed API.
	if content.Len() > 0 || len(toolCalls) == 0 {
		msg.Content = content.String()
	}
	out.Choices = []Choice{{Message: msg, FinishReason: finish}}
	return &out, nil
}
