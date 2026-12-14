package core

import (
	"fmt"

	"github.com/openai/openai-go/v4/responses"
)

type Status uint64

const (
	Idle Status = iota
	AwaitingLLM
	CallingTools
	Errored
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

		// TODO
	}

	s.Version++
	return nil
}

func (s *State) infer() {
	s.LlmCallId = fmt.Sprintf("%s:%d", s.SessionId, s.LlmCalls)
	s.LlmCalls++
	s.Status = AwaitingLLM
}

func (s *State) LlmCall(spec *AgentSpec) (LLMRequest, error) {
	// TODO
}

type Event interface {
	eventSessionId() string
}

type Input struct {
	SessionId string
	Item      responses.ResponseInputItemMessageParam
}

func (i Input) eventSessionId() string { return i.SessionId }

type LlmCompleted struct {
	SessionId string
	CallId    string
	Items     []responses.ResponseOutputItemUnion
}

func (c LlmCompleted) eventSessionId() string { return c.SessionId }

type LlmFailed struct {
	SessionId string
	CallId    string
	Err       error
}

func (c LlmFailed) eventSessionId() string { return c.SessionId }

type ToolCompleted struct {
	SessionId string
	CallId    string
	Result    map[string]any
}

func (c ToolCompleted) eventSessionId() string { return c.SessionId }
