package core

import (
	"github.com/openai/openai-go/v4/responses"
)

type AgentSpec struct {
	Instructions []string
	Model        string
	ToolConfig   []ToolSpec
	EffortLevel  string
	OutputSchema map[string]any

	Tools []responses.ToolUnionParam
}

func (s *AgentSpec) FindTool(name string) *ToolSpec {
	if s == nil {
		return nil
	}
	for i := range s.ToolConfig {
		t := &s.ToolConfig[i]
		if t.ModelName() == name {
			return t
		}
	}
	return nil
}

type LlmRequest struct {
	CallId     string
	SessionId  string
	TenantId   string
	RawRequest responses.ResponseNewParams
	Bytes      int
}

type LlmResult struct {
	CallId      string
	SessionId   string
	TenantId    string
	RawResponse responses.Response
}
