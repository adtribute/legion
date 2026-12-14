package core

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/openai/openai-go/v4/packages/param"
	"github.com/openai/openai-go/v4/responses"
)

type Status uint64

const (
	Idle Status = iota
	AwaitingLLM
	CallingTools
	Errored
)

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

	LlmCalls  int64
	LlmCallId string

	PendingTools []responses.ResponseFunctionToolCall

	TerminatingError string
}

// agent finite state machine
func (s *State) Step(e Event) error {
	switch e := e.(type) {
	case Input:
		s.Items = append(s.Items, responses.ResponseInputItemUnionParam{OfInputMessage: &e.Item})
		s.infer()

	case LlmCompleted:
		if e.CallId != s.LlmCallId {
			return nil
		}
		results := make([]responses.ResponseInputItemUnionParam, len(e.Items))
		for i, res := range e.Items {
			if res.Type == "function_call" {
				s.PendingTools = append(s.PendingTools, res.AsFunctionCall())
			}
			results[i] = param.Override[responses.ResponseInputItemUnionParam](json.RawMessage(res.RawJSON()))
		}
		s.Items = append(s.Items, results...)
		s.LlmCallId = ""

		if len(s.PendingTools) > 0 {
			s.Status = CallingTools
		} else {
			s.Status = Idle
		}
	}

	s.Version++
	return nil
}

func (s *State) infer() {
	s.LlmCallId = fmt.Sprintf("%s:%d", s.SessionId, s.LlmCalls)
	s.LlmCalls++
	s.Status = AwaitingLLM
}

func (s *State) LlmCall(spec *AgentSpec) (LlmRequest, error) {
	if s.Status != AwaitingLLM {
		return LlmRequest{}, ErrInvalidState
	}

	//  return LLMRequest{
	//  	CallId:    s.LlmCallId,
	//  	SessionId: s.SessionId,
	//  	TenantId:  s.TenantId,
	//  	RawRequest: responses.ResponseNewParams{
	//  		Model:        spec.Model,
	//  		Instructions: openai.String(spec.Instructions),
	//  		Input: responses.ResponseNewParamsInputUnion{
	//  			OfInputItemList: s.Items,
	//  		},
	//  		Tools:           spec.Tools,
	//  		Reasoning:       spec.Reasoning,
	//  		Text:            spec.Text,
	//  		MaxOutputTokens: spec.MaxOutputTokens,
	//  		Store:           openai.Bool(false),
	//  		Include: []responses.ResponseIncludable{
	//  			"reasoning.encrypted_content",
	//  		},
	//  	},
	//  }, nil
}

type Event interface {
	EventSessionId() string
}

type Input struct {
	SessionId string
	Item      responses.ResponseInputItemMessageParam
}

func (i Input) EventSessionId() string { return i.SessionId }

type LlmCompleted struct {
	SessionId string
	CallId    string
	Items     []responses.ResponseOutputItemUnion
}

func (c LlmCompleted) EventSessionId() string { return c.SessionId }

type LlmFailed struct {
	SessionId string
	CallId    string
	Err       error
}

func (c LlmFailed) EventSessionId() string { return c.SessionId }

type ToolCompleted struct {
	SessionId string
	CallId    string
	Result    map[string]any
}

func (c ToolCompleted) EventSessionId() string { return c.SessionId }
