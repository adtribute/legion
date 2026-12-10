package core

import (
	"context"

	"github.com/openai/openai-go/v4/responses"
)

type LLMRequest struct {
	CallId     string
	SessionId  string
	TenantId   string
	RawRequest responses.ResponseNewParams
}

type BatchStatus uint64

const (
	Waiting BatchStatus = iota
	Completed
	Failed
)

type LLMResult struct {
	CallId      string
	SessionId   string
	TenantId    string
	RawResponse responses.Response
}

type BatchMeta struct {
	Id     string
	Status BatchStatus
}

type BatchProvider interface {
	Submit(ctx context.Context, reqs []LLMRequest) (string, error)
	Status(ctx context.Context, id string) (BatchMeta, error)
	Results(ctx context.Context, id string) ([]LLMResult, error)
	List(ctx context.Context) ([]BatchMeta, error)
}

type LlmBatchManager struct {
}
