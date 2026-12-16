package core

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/responses"
	"github.com/openai/openai-go/v4/shared"
)

type Status uint64

const (
	Idle Status = iota
	AwaitingLLM
	CallingTools
	Errored
)

const MaxLlmRetries = 3

var (
	ErrInvalidState    = errors.New("agent entered an invalid state")
	ErrSessionNotFound = errors.New("session not found")
)

type State struct {
	SessionId string
	TenantId  string

	// incremented after each FSM Step to tie break
	Version int

	Status Status

	Items []responses.ResponseInputItemUnionParam

	LlmCalls    int64
	LlmCallId   string
	LlmFailures int

	PendingTools []responses.ResponseOutputItemUnion

	PromisedTools map[string]time.Time

	TerminatingError string
}

// agent finite state machine
func (s *State) Step(e Event) error {
	switch e := e.(type) {
	case Input:
		s.infer()

	case ToolCompleted:
		if !s.toolEvent(e.CallId) {
			return nil
		}

	case ToolSearchResults:
		if !s.toolEvent(e.CallId) {
			return nil
		}

	case AsyncToolPromise:
		if s.PromisedTools == nil {
			s.PromisedTools = make(map[string]time.Time)
		}
		s.PromisedTools[e.CallId] = e.Expires

	case LlmCompleted:
		if e.CallId != s.LlmCallId {
			return nil
		}
		for _, res := range e.Output {
			if res.Type == "function_call" || res.Type == "tool_search_call" {
				s.PendingTools = append(s.PendingTools, res)
			}
		}
		s.LlmCallId = ""
		s.LlmFailures = 0

		if len(s.PendingTools) > 0 {
			s.Status = CallingTools
		} else {
			s.Status = Idle
		}

	case LlmFailed:
		if e.CallId != s.LlmCallId {
			return nil
		}
		s.LlmFailures++
		if s.LlmFailures > MaxLlmRetries {
			s.LlmCallId = ""
			s.Status = Errored
			if e.Err != nil {
				s.TerminatingError = e.Err.Error()
			} else {
				s.TerminatingError = "llm call failed"
			}
		} else {
			s.infer()
		}
	}

	added := e.Items()
	if added != nil {
		s.Items = append(s.Items, added...)
	}

	s.Version++
	return nil
}

func (s *State) toolEvent(callId string) bool {
	i := slices.IndexFunc(s.PendingTools, func(t responses.ResponseOutputItemUnion) bool {
		return t.CallID == callId
	})
	if i < 0 {
		return false
	}

	s.PendingTools = slices.Delete(s.PendingTools, i, i+1)
	delete(s.PromisedTools, callId)

	if len(s.PendingTools) == 0 {
		s.infer()
	}
	return true
}

func (s *State) infer() {
	s.LlmCallId = fmt.Sprintf("%s:%d", s.SessionId, s.LlmCalls)
	s.LlmCalls++
	s.Status = AwaitingLLM
}

func (s *State) LlmCall(spec *AgentSpec) (LlmRequest, error) {
	if s.Status != AwaitingLLM || spec == nil {
		return LlmRequest{}, ErrInvalidState
	}

	var text responses.ResponseTextConfigParam
	if spec.OutputSchema != nil {
		text = responses.ResponseTextConfigParam{
			Format: responses.ResponseFormatTextConfigUnionParam{
				OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
					Name:   "output",
					Schema: spec.OutputSchema,
					Strict: openai.Bool(true),
				},
			},
		}
	}

	return LlmRequest{
		CallId:    s.LlmCallId,
		SessionId: s.SessionId,
		TenantId:  s.TenantId,
		RawRequest: responses.ResponseNewParams{
			Model:        spec.Model,
			Instructions: openai.String(strings.Join(spec.Instructions, "\n")),
			Input: responses.ResponseNewParamsInputUnion{
				OfInputItemList: s.Items,
			},
			Tools: spec.Tools,
			Reasoning: shared.ReasoningParam{
				Effort:  shared.ReasoningEffort(spec.EffortLevel),
				Summary: responses.ReasoningSummaryAuto,
			},
			Text:  text,
			Store: openai.Bool(false),
			Include: []responses.ResponseIncludable{
				"reasoning.encrypted_content",
			},
		},
	}, nil
}

type DeliverableEvent interface {
	Event
	EventSessionId() string
}

type Event interface {
	Items() []responses.ResponseInputItemUnionParam
}

type Input struct {
	SessionId string
	Item      responses.ResponseInputItemMessageParam
}

func (i Input) EventSessionId() string { return i.SessionId }

func (i Input) Items() []responses.ResponseInputItemUnionParam {
	return []responses.ResponseInputItemUnionParam{
		responses.ResponseInputItemUnionParam{
			OfInputMessage: &i.Item,
		},
	}
}

type LlmCompleted struct {
	SessionId string
	CallId    string
	Output    []responses.ResponseOutputItemUnion
}

func (c LlmCompleted) EventSessionId() string { return c.SessionId }

func (c LlmCompleted) Items() []responses.ResponseInputItemUnionParam {
	results := make([]responses.ResponseInputItemUnionParam, len(c.Output))
	for i, res := range c.Output {
		results[i] = param.Override[responses.ResponseInputItemUnionParam](json.RawMessage(res.RawJSON()))
	}
	return results
}

type LlmFailed struct {
	SessionId string
	CallId    string
	Err       error
}

func (c LlmFailed) EventSessionId() string { return c.SessionId }

func (c LlmFailed) Items() []responses.ResponseInputItemUnionParam {
	return nil
}

type ToolCompleted struct {
	SessionId string
	CallId    string
	Result    map[string]any
	IsError   bool

	// if IsError is true, whether the tool call should be automatically retried by the harness
	ShouldRetry bool
}

func (c ToolCompleted) EventSessionId() string { return c.SessionId }

func (c ToolCompleted) Items() []responses.ResponseInputItemUnionParam {
	b, err := json.Marshal(c.Result)
	if err != nil {
		b, _ = json.Marshal(map[string]string{
			"error": err.Error(),
		})
	}

	return []responses.ResponseInputItemUnionParam{
		param.Override[responses.ResponseInputItemUnionParam](
			map[string]any{
				"type":    "function_call_output",
				"call_id": c.CallId,
				"output":  string(b),
			},
		),
	}
}

type ToolSearchResults struct {
	CallId     string
	FoundTools []ToolSpec
}

func (r ToolSearchResults) Items() []responses.ResponseInputItemUnionParam {
	tools := make([]responses.ToolUnionParam, len(r.FoundTools))

	for i, t := range r.FoundTools {
		tools[i] = t.AsParam()
	}

	return []responses.ResponseInputItemUnionParam{
		param.Override[responses.ResponseInputItemUnionParam](
			map[string]any{
				"type":      "tool_search_output",
				"execution": "client",
				"call_id":   r.CallId,
				"tools":     tools,
			},
		),
	}
}

type AsyncToolPromise struct {
	CallId  string
	Expires time.Time
}

func (p AsyncToolPromise) Items() []responses.ResponseInputItemUnionParam {
	return nil
}
