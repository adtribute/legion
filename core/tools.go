package core

import (
	"context"
	"encoding/json"
	"errors"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/responses"
)

type AsyncToolResponse struct {
	Expires time.Time
}

type SyncToolResponse struct {
	Result  map[string]any
	IsError bool
}

type ToolCaller func(ctx context.Context, args map[string]any) (*AsyncToolResponse, *SyncToolResponse, error)

type ToolSpec struct {
	// the tool provider: "mcp", "computer_use", "tool_search"
	Type string `json:"type"`
	// the name recognized by the tool provider
	Name string `json:"name"`
	// if set, the name of the tool presented to the model
	Alias string `json:"alias,omitempty"`
	// if tool is only available through tool_search
	Deferred bool `json:"deferred,omitempty"`

	// whether re-calling the same tool with the same parameters
	// has no effect. set explicitly or loaded by tool provider
	Idempotent bool `json:"idempotent,omitempty"`

	// loaded by tool provider
	caller      ToolCaller
	inputSchema map[string]any
	description string

	// full mcp path hosting this tool
	McpServerUrl string `json:"mcp_url,omitempty"`
}

func (t ToolSpec) ModelName() string {
	if t.Alias != "" {
		return t.Alias
	}
	return t.Name
}

func (t ToolSpec) IsLoaded() bool {
	return t.caller != nil
}

func (t ToolSpec) Call(ctx context.Context, args map[string]any) (*AsyncToolResponse, *SyncToolResponse, error) {
	if t.caller == nil {
		return nil, nil, errors.New("tool not loaded")
	}
	return t.caller(ctx, args)
}

func (t ToolSpec) AsParam() responses.ToolUnionParam {
	if t.Type == "tool_search" && t.Name == "ToolSearch" {
		return responses.ToolUnionParam{
			OfToolSearch: &responses.ToolSearchToolParam{
				Execution: responses.ToolSearchToolExecutionClient,
				Description: openai.String(
					"Discover tools relevant to the current task.",
				),
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query": map[string]any{
							"type":        "string",
							"description": "Keywords describing the desired capability",
						},
					},
					"required":             []string{"query"},
					"additionalProperties": false,
				},
			},
		}
	}

	return responses.ToolUnionParam{
		OfFunction: &responses.FunctionToolParam{
			Name:        t.ModelName(),
			Description: openai.String(t.description),
			Parameters:  t.inputSchema,
			Strict:      openai.Bool(true),
		},
	}
}

func ToolSearch(spec *AgentSpec, query string, limit int) []ToolSpec {
	if limit <= 0 {
		return nil
	}

	type match struct {
		tool  ToolSpec
		score int
	}

	tokens := strings.FieldsFunc(strings.ToLower(query), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})

	var mm []match

	for _, t := range spec.ToolConfig {
		if !t.Deferred || !t.IsLoaded() {
			continue
		}

		name := strings.ToLower(t.Name + " " + t.Alias)
		desc := strings.ToLower(t.description)

		score := 0

		for _, q := range tokens {
			if strings.Contains(name, q) {
				score += 5
			}
			if strings.Contains(desc, q) {
				score += 1
			}
		}

		if score > 0 {
			mm = append(mm, match{t, score})
		}
	}

	sort.SliceStable(mm, func(i, j int) bool {
		return mm[i].score > mm[j].score
	})

	out := make([]ToolSpec, 0, min(limit, len(mm)))

	for _, m := range mm[:min(limit, len(mm))] {
		out = append(out, m.tool)
	}

	return out
}

func ParseToolArgs(call responses.ResponseOutputItemUnion) map[string]any {
	var m map[string]any
	if s := call.Arguments.OfString; s != "" {
		_ = json.Unmarshal([]byte(s), &m)
		return m
	}
	if fn := call.AsFunctionCall(); fn.Arguments != "" {
		_ = json.Unmarshal([]byte(fn.Arguments), &m)
		return m
	}
	if ts := call.AsToolSearchCall(); ts.Arguments != nil {
		if argsMap, ok := ts.Arguments.(map[string]any); ok {
			return argsMap
		}
		if s, ok := ts.Arguments.(string); ok {
			_ = json.Unmarshal([]byte(s), &m)
			return m
		}
		b, _ := json.Marshal(ts.Arguments)
		_ = json.Unmarshal(b, &m)
		return m
	}
	return m
}

type ToolProvider interface {
	Resolve(ctx context.Context, tenantId string, tool *ToolSpec) error
}
