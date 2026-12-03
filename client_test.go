package godeepseek_test

import (
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	godeepseek "github.com/ndx-technologies/go-deepseek"
)

func TestClient_ChatCompletions(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	t.Run("hello", func(t *testing.T) {
		req := godeepseek.ChatCompletionRequest{
			Messages: []godeepseek.Message{
				{Content: "Say hi", Role: godeepseek.User},
			},
			MaxTokens: 1000,
			Model:     godeepseek.DeepSeekFlash,
		}

		resp, err := client.ChatCompletions(t.Context(), req)
		if err != nil {
			t.Error(err)
		}

		t.Log(resp)

		if resp == nil {
			t.Error("got nil response")
		}
		if len(resp.Choices) == 0 {
			t.Error("got empty choices")
		}
		if got := resp.Choices[0].Message.Content; got == "" {
			t.Error("got empty content")
		}
	})

	t.Run("tool", func(t *testing.T) {
		terminalTool := godeepseek.Tool{
			Type: godeepseek.FunctionToolType,
			Function: godeepseek.Function{
				Name:        "terminal",
				Description: "Run a shell command in the terminal",
				Parameters: godeepseek.FunctionParameters{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{
							"type":        "string",
							"description": "the command to run",
						},
					},
					"required": []string{"command"},
				},
			},
		}

		req := godeepseek.ChatCompletionRequest{
			Messages: []godeepseek.Message{
				{Role: godeepseek.System, Content: "You are testing assistant. Perform simple single test call for tools user asks."},
				{Role: godeepseek.User, Content: "lets test terminal"},
			},
			Model:     godeepseek.DeepSeekFlash,
			MaxTokens: 1000,
			Tools:     []godeepseek.Tool{terminalTool},
		}

		// hop 1: model should respond with a tool call
		resp, err := client.ChatCompletions(t.Context(), req)
		if err != nil {
			t.Fatal(err)
		}

		if resp == nil || len(resp.Choices) == 0 {
			t.Fatal("got empty response")
		}

		choice := resp.Choices[0]
		t.Logf("hop1: finish=%s content=%q usage=%+v", choice.FinishReason, choice.Message.Content, resp.Usage)

		if len(choice.Message.ToolCalls) == 0 {
			t.Fatalf("expected tool call, got finish=%s content=%q", choice.FinishReason, choice.Message.Content)
		}

		if resp.Usage.CompletionTokens == 0 {
			t.Error("usage tokens empty: copmletion")
		}
		if resp.Usage.PromptTokens == 0 {
			t.Error("usage tokens empty: prompt")
		}
		if resp.Usage.TotalTokens == 0 {
			t.Error("usage tokens empty: total")
		}
		if resp.Usage.TotalTokens != (resp.Usage.PromptTokens + resp.Usage.CompletionTokens) {
			t.Error(resp.Usage.TotalTokens, "!=", resp.Usage.PromptTokens, "+", resp.Usage.CompletionTokens)
		}

		var call *godeepseek.ToolCall
		for i := range choice.Message.ToolCalls {
			if choice.Message.ToolCalls[i].Function.Name == "terminal" {
				call = &choice.Message.ToolCalls[i]
				break
			}
		}
		if call == nil {
			t.Fatalf("expected terminal tool call, got %+v", choice.Message.ToolCalls)
		}
		t.Logf("tool call: id=%s name=%s args=%s", call.ID, call.Function.Name, call.Function.Arguments)

		// hop 2: send the tool result back and get the final answer
		messages := append(append([]godeepseek.Message{}, req.Messages...), choice.Message)
		messages = append(messages, godeepseek.Message{
			Role:       godeepseek.ToolRole,
			ToolCallID: call.ID,
			Content:    `{"result":"not available"}`,
		})

		resp2, err := client.ChatCompletions(t.Context(), godeepseek.ChatCompletionRequest{
			Messages:  messages,
			Model:     godeepseek.DeepSeekFlash,
			MaxTokens: 1000,
		})
		if err != nil {
			t.Fatal(err)
		}

		if resp2 == nil || len(resp2.Choices) == 0 {
			t.Fatal("got empty final response")
		}
		t.Logf("hop2: finish=%s content=%q usage=%+v", resp2.Choices[0].FinishReason, resp2.Choices[0].Message.Content, resp2.Usage)

		if got := resp2.Choices[0].Message.Content; got == "" {
			t.Error("got empty final content")
		}
	})
}

func TestClient_Search(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	resp, err := client.Search(t.Context(), godeepseek.SearchRequest{
		Query: "DeepSeek API documentation",
		Count: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("got nil response")
	}

	t.Logf("results: %d", len(resp.Results))
	for i, r := range resp.Results {
		t.Logf("result[%d]: score=%.2f authority=%d date=%v title=%q url=%q", i, r.RerankScore, r.Authority, r.Date, r.Title, r.URL)
	}

	if len(resp.Results) == 0 {
		t.Fatal("got empty results")
	}

	for i, r := range resp.Results {
		if r.Title == "" {
			t.Errorf("result[%d]: empty title", i)
		}
		if r.URL == "" {
			t.Errorf("result[%d]: empty url", i)
		}
		if r.Snippet == "" && r.Summary == "" {
			t.Errorf("result[%d]: empty snippet and summary", i)
		}
	}
}

func TestClient_Search_Date(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	resp, err := client.Search(t.Context(), godeepseek.SearchRequest{
		Query: "DeepSeek V4 release news",
		Count: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("got nil response")
	}

	var dated int
	for i, r := range resp.Results {
		t.Logf("result[%d]: date=%v site=%q title=%q", i, r.Date, r.SiteName, r.Title)
		if r.Date == nil {
			continue
		}
		dated++
		if r.Date.Year() < 2000 {
			t.Errorf("result[%d]: implausible date %v", i, r.Date)
		}
	}
	if dated == 0 {
		t.Error("no result had a date")
	}
}

func TestClient_Search_NeedContent(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	resp, err := client.Search(t.Context(), godeepseek.SearchRequest{
		Query:       "DeepSeek API documentation site:api-docs.deepseek.com",
		Count:       1,
		NeedContent: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("got nil response")
	}
	if len(resp.Results) == 0 {
		t.Fatal("got empty results")
	}

	r := resp.Results[0]
	t.Logf("title=%q url=%q content=%d bytes", r.Title, r.URL, len(r.Content))

	if r.Content == "" {
		t.Error("got empty content with need_content=true")
	}
}

func TestSearchResponse_Date(t *testing.T) {
	for _, tc := range []struct {
		name    string
		input   string
		want    time.Time
		wantNil bool
	}{
		{
			name:  "rfc3339",
			input: `{"results":[{"date":"2026-06-01T00:00:00+00:00"}]}`,
			want:  time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC),
		},
		{
			name:    "null",
			input:   `{"results":[{"date":null}]}`,
			wantNil: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var resp godeepseek.SearchResponse
			if err := json.Unmarshal([]byte(tc.input), &resp); err != nil {
				t.Fatal(err)
			}
			if len(resp.Results) != 1 {
				t.Fatalf("got %d results", len(resp.Results))
			}

			got := resp.Results[0].Date
			if tc.wantNil {
				if got != nil {
					t.Fatalf("date = %v, want nil", got)
				}
				return
			}
			if got == nil {
				t.Fatal("date = nil")
			}
			if !got.Equal(tc.want) {
				t.Errorf("date = %v, want %v", got.UTC(), tc.want)
			}
		})
	}
}

func TestClient_Fetch(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	resp, err := client.Fetch(t.Context(), godeepseek.FetchRequest{
		URL: "https://example.com",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("got nil response")
	}

	t.Logf("title=%q\ncontent:\n%s", resp.Title, resp.Content)

	if resp.Title == "" {
		t.Error("got empty title")
	}
	if resp.Content == "" {
		t.Error("got empty content")
	}
	// The fetched page is localized, so only assert on a language-independent marker.
	if !strings.Contains(strings.ToLower(resp.Content), "domain") {
		t.Errorf("content does not mention domain: %q", resp.Content)
	}
}

func TestClient_Models(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	models, err := client.Models(t.Context())
	if err != nil {
		t.Error(err)
	}

	t.Log(models)

	if len(models) == 0 {
		t.Error("got empty models")
	}
}

func TestClient_UserBalance(t *testing.T) {
	if testing.Short() {
		t.Skip("network")
	}

	var config godeepseek.Config
	config = config.WithDefaults()

	var secrets godeepseek.Secrets
	secrets.Token = os.Getenv("DEEPSEEK_TOKEN")

	client := godeepseek.Client{Config: config, Secrets: secrets, HTTPClient: http.DefaultClient}

	balance, err := client.UserBalance(t.Context())
	if err != nil {
		t.Error(err)
	}

	t.Log(balance)

	if balance == nil {
		t.Error("got nil balance")
	}
	if !balance.IsAvailable {
		t.Error("balance is not available")
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func newErrorClient(statusCode int, body string) godeepseek.Client {
	return godeepseek.Client{
		Config:  godeepseek.Config{}.WithDefaults(),
		Secrets: godeepseek.Secrets{Token: "test-token"},
		HTTPClient: &http.Client{Transport: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: statusCode,
				Status:     fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode)),
				Body:       io.NopCloser(strings.NewReader(body)),
				Header:     make(http.Header),
			}, nil
		})},
	}
}

func TestClient_ChatCompletions_Error(t *testing.T) {
	client := newErrorClient(http.StatusBadRequest, `{"error":{"message":"boom"}}`)

	_, err := client.ChatCompletions(t.Context(), godeepseek.ChatCompletionRequest{Model: godeepseek.DeepSeekFlash})
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var apiErr *godeepseek.Error
	if !errors.As(err, &apiErr) {
		t.Errorf("errors.As: got %T (%v), want *godeepseek.Error", err, err)
	}
	if apiErr.HTTPStatusCode != http.StatusBadRequest {
		t.Error(apiErr.HTTPStatusCode)
	}
}

func TestClient_Models_Error(t *testing.T) {
	client := newErrorClient(http.StatusBadRequest, `{"error":{"message":"boom"}}`)

	_, err := client.Models(t.Context())
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var apiErr *godeepseek.Error
	if !errors.As(err, &apiErr) {
		t.Errorf("errors.As: got %T (%v), want *godeepseek.Error", err, err)
	}
	if apiErr.HTTPStatusCode != http.StatusBadRequest {
		t.Error(apiErr.HTTPStatusCode)
	}
}

func TestClient_UserBalance_Error(t *testing.T) {
	client := newErrorClient(http.StatusBadRequest, `{"error":{"message":"boom"}}`)

	_, err := client.UserBalance(t.Context())
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var apiErr *godeepseek.Error
	if !errors.As(err, &apiErr) {
		t.Errorf("errors.As: got %T (%v), want *godeepseek.Error", err, err)
	}
	if apiErr.HTTPStatusCode != http.StatusBadRequest {
		t.Error(apiErr.HTTPStatusCode)
	}
}

func TestClient_Search_Error(t *testing.T) {
	client := newErrorClient(http.StatusTooManyRequests, `{"error":{"message":"rate limited"}}`)

	_, err := client.Search(t.Context(), godeepseek.SearchRequest{Query: "test"})
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var apiErr *godeepseek.Error
	if !errors.As(err, &apiErr) {
		t.Errorf("errors.As: got %T (%v), want *godeepseek.Error", err, err)
	}
	if apiErr.HTTPStatusCode != http.StatusTooManyRequests {
		t.Error(apiErr.HTTPStatusCode)
	}
}

func TestClient_Fetch_Error(t *testing.T) {
	client := newErrorClient(http.StatusNotFound, `{"error":{"message":"no content"}}`)

	_, err := client.Fetch(t.Context(), godeepseek.FetchRequest{URL: "https://example.com"})
	if err == nil {
		t.Fatal("expected error, got nil")
	}

	var apiErr *godeepseek.Error
	if !errors.As(err, &apiErr) {
		t.Errorf("errors.As: got %T (%v), want *godeepseek.Error", err, err)
	}
	if apiErr.HTTPStatusCode != http.StatusNotFound {
		t.Error(apiErr.HTTPStatusCode)
	}
}

// ExampleSearchRequest shows the query operators supported by the Search API.
// https://api-docs.deepseek.com/guides/search#query-operators
func ExampleSearchRequest() {
	requests := []godeepseek.SearchRequest{
		// Restrict results to the given site.
		{Query: "DeepSeek site:github.com"},
		// Target multiple sites by separating site: clauses with spaces and joining them with OR.
		{Query: "DeepSeek site:github.com OR site:huggingface.co"},
		// Exclude the given site; separate multiple sites with spaces.
		{Query: "DeepSeek -site:example.com"},
		// Exclude pages containing the term; separate multiple terms with spaces.
		{Query: "DeepSeek -advertisement"},
		// Exclude pages containing the exact phrase.
		{Query: `DeepSeek -"release notes"`},
		// Match an exact phrase.
		{Query: `DeepSeek "exact phrase"`},
		// Restrict results to the given language codes, separating multiple codes with commas.
		{Query: "DeepSeek lang:zh,en"},
		// Restrict results to pages published after a date.
		{Query: "DeepSeek after:2025"},
		{Query: "DeepSeek after:2025-01-01"},
		// Restrict results to pages published before a date.
		{Query: "DeepSeek before:2026"},
		{Query: "DeepSeek before:2026-06-01"},
	}

	for _, r := range requests {
		b, err := json.Marshal(r)
		if err != nil {
			panic(err)
		}
		fmt.Println(string(b))
	}

	// Output:
	// {"query":"DeepSeek site:github.com"}
	// {"query":"DeepSeek site:github.com OR site:huggingface.co"}
	// {"query":"DeepSeek -site:example.com"}
	// {"query":"DeepSeek -advertisement"}
	// {"query":"DeepSeek -\"release notes\""}
	// {"query":"DeepSeek \"exact phrase\""}
	// {"query":"DeepSeek lang:zh,en"}
	// {"query":"DeepSeek after:2025"}
	// {"query":"DeepSeek after:2025-01-01"}
	// {"query":"DeepSeek before:2026"}
	// {"query":"DeepSeek before:2026-06-01"}
}

// DeepSeek's context cache hits only when the request token prefix is byte
// identical across calls. Tool parameter schemas are maps, so the default
// json/v2 marshaling order would otherwise change on every request and every
// tool-call iteration would be billed as a cache miss.
func TestClient_ChatCompletions_DeterministicPayload(t *testing.T) {
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
		}
		bodies = append(bodies, string(b))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"x","model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer srv.Close()

	client := godeepseek.Client{
		Config:     godeepseek.Config{BaseURL: srv.URL},
		Secrets:    godeepseek.Secrets{Token: "test"},
		HTTPClient: srv.Client(),
	}

	req := godeepseek.ChatCompletionRequest{
		Messages: []godeepseek.Message{{Role: godeepseek.User, Content: "hi"}},
		Model:    godeepseek.DeepSeekFlash,
		Tools: []godeepseek.Tool{{
			Type: godeepseek.FunctionToolType,
			Function: godeepseek.Function{
				Name: "terminal",
				Parameters: godeepseek.FunctionParameters{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{"type": "string", "b": 1, "a": 2, "c": 3},
						"other":   map[string]any{"type": "string", "z": 1, "y": 2, "x": 3},
					},
					"required": []string{"command"},
				},
			},
		}},
	}

	const calls = 1000
	for range calls {
		if _, err := client.ChatCompletions(t.Context(), req); err != nil {
			t.Fatal(err)
		}
	}
	if len(bodies) != calls {
		t.Fatalf("got %d bodies, want %d", len(bodies), calls)
	}
	for i := 1; i < len(bodies); i++ {
		if bodies[i] != bodies[0] {
			t.Fatalf("request %d payload differs from request 0:\n%s\n%s", i, bodies[0], bodies[i])
		}
	}
}

// recordBodies returns a client pointed at a server that records every request
// payload and replies with response. Deterministic request bytes are what keeps
// DeepSeek's prefix cache warm; these tests assert the property directly.
func recordBodies(t *testing.T, response string) (*godeepseek.Client, func() []string) {
	t.Helper()

	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
			return
		}
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, response)
	}))
	t.Cleanup(srv.Close)

	client := &godeepseek.Client{
		Config:     godeepseek.Config{BaseURL: srv.URL},
		Secrets:    godeepseek.Secrets{Token: "test"},
		HTTPClient: srv.Client(),
	}
	return client, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), bodies...)
	}
}

func assertAllBodiesEqual(t *testing.T, bodies []string, want int) {
	t.Helper()
	if len(bodies) != want {
		t.Fatalf("got %d bodies, want %d", len(bodies), want)
	}
	for i := 1; i < len(bodies); i++ {
		if bodies[i] != bodies[0] {
			t.Fatalf("request %d payload differs from request 0:\n%s\n%s", i, bodies[0], bodies[i])
		}
	}
}

func TestClient_Search_DeterministicPayload(t *testing.T) {
	client, bodies := recordBodies(t, `{"results":[]}`)

	req := godeepseek.SearchRequest{
		Query:        "illy coffee",
		Count:        10,
		OriQuestion:  "which coffee should I buy",
		Localization: "13.7563,100.5018",
		NeedContent:  true,
	}

	const calls = 1000
	for range calls {
		if _, err := client.Search(t.Context(), req); err != nil {
			t.Fatal(err)
		}
	}
	assertAllBodiesEqual(t, bodies(), calls)
}

func TestClient_Fetch_DeterministicPayload(t *testing.T) {
	client, bodies := recordBodies(t, `{"title":"Example","content":"hi"}`)

	req := godeepseek.FetchRequest{URL: "https://example.com/page?b=2&a=1"}

	const calls = 1000
	for range calls {
		if _, err := client.Fetch(t.Context(), req); err != nil {
			t.Fatal(err)
		}
	}
	assertAllBodiesEqual(t, bodies(), calls)
}
