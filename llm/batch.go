package llm

import (
	"context"
	"encoding/json/v2"
	"errors"
	"sync"
	"time"

	"github.com/openai/openai-go/v4/responses"
)

type LLMRequest struct {
	CallId     string
	SessionId  string
	TenantId   string
	RawRequest responses.ResponseNewParams
	size       int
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

type Batch struct {
	ProviderId string // External batch ID
	Model      string
	TenantId   string
	Entries    []string
	CreatedAt  time.Time
	Handled    bool
}

type BatchProvider interface {
	Submit(ctx context.Context, reqs []LLMRequest) (string, error)
	Status(ctx context.Context, id string) (BatchMeta, error)
	Results(ctx context.Context, id string) ([]LLMResult, error)
	List(ctx context.Context) ([]BatchMeta, error)
}

type BatchKey struct {
	Model    string
	TenantId string
}

type buffer struct {
	requests []LLMRequest
	bytes    int
	first    time.Time
	last     time.Time
}

type BatchPolicy struct {
	MinRequests int
	MaxRequests int
	MaxBytes    int
	Debounce    time.Duration
	MaxWait     time.Duration
	PollEvery   time.Duration
}

type LlmBatchManager struct {
	mu      sync.Mutex
	buffers map[BatchKey]*buffer
	batches map[string]struct{}
	calls   map[string]struct{}

	provider BatchProvider
	policy   BatchPolicy
	store    Store
}

func NewLlmBatchManager(
	ctx context.Context,
	provider BatchProvider,
	store Store,
	policy BatchPolicy,
) (*LlmBatchManager, error) {
	if policy.MinRequests <= 0 ||
		policy.MaxRequests < policy.MinRequests ||
		policy.MaxBytes <= 0 ||
		policy.Debounce <= 0 ||
		policy.MaxWait <= 0 ||
		policy.PollEvery <= 0 {
		return nil, errors.New("invalid batch policy")
	}

	m := &LlmBatchManager{
		provider: provider,
		store:    store,
		policy:   policy,
		buffers:  make(map[BatchKey]*buffer),
		batches:  make(map[string]struct{}),
		calls:    make(map[string]struct{}),
	}

	batches, err := store.LoadUnhandledBatches(ctx)
	if err != nil {
		return nil, err
	}

	for _, b := range batches {
		m.batches[b.ProviderId] = struct{}{}

		for _, e := range b.Entries {
			m.calls[e] = struct{}{}
		}
	}

	return m, nil
}

var ErrRequestTooLarge = errors.New("request too large")

func (m *LlmBatchManager) Submit(request LLMRequest) error {
	m.mu.Lock()
	_, exists := m.calls[request.CallId]
	m.mu.Unlock()

	if exists {
		return nil
	}

	data, err := json.Marshal(request.RawRequest)
	if err != nil {
		return err
	}

	request.size = len(data) + len(request.CallId) + 128
	if request.size > m.policy.MaxBytes {
		return ErrRequestTooLarge
	}

	k := BatchKey{
		Model:    string(request.RawRequest.Model),
		TenantId: request.TenantId,
	}

	now := time.Now()

	m.mu.Lock()
	if _, exists := m.calls[request.CallId]; exists {
		m.mu.Unlock()
		return nil
	}

	b := m.buffers[k]
	if b == nil {
		b = &buffer{first: now}
		m.buffers[k] = b
	}

	b.requests = append(b.requests, request)
	b.bytes += request.size
	b.last = now

	m.calls[request.CallId] = struct{}{}

	m.mu.Unlock()

	return nil
}

func (m *LlmBatchManager) shouldFlush(b *buffer, now time.Time) bool {
	n := len(b.requests)
	p := m.policy

	return n > 0 && n >= p.MinRequests && (n >= p.MaxRequests ||
		b.bytes >= p.MaxBytes ||
		now.Sub(b.first) >= p.MaxWait ||
		now.Sub(b.last) >= p.Debounce)
}

func (m *LlmBatchManager) flush(ctx context.Context, k BatchKey, reqs []LLMRequest) error {
	id, err := m.provider.Submit(ctx, reqs)
	if err != nil {
		return err
	}

	b := Batch{
		ProviderId: id,
		Model:      k.Model,
		TenantId:   k.TenantId,
		Entries:    make([]string, len(reqs)),
		CreatedAt:  time.Now(),
	}

	for i, req := range reqs {
		b.Entries[i] = req.CallId
	}

	err = m.store.InsertBatch(ctx, b)
	if err != nil {
		// money spent at this point, might as well try to let it go e2e just in memory
		// but would like this to be more durable, maybe recover from BatchProvider.List

		// TODO logging
	}

	return nil
}

func (m *LlmBatchManager) flushLoop(ctx context.Context) {
	t := time.NewTicker(time.Second)
	for {
		select {
		case <-t.C:
		case <-ctx.Done():
			return
		}

		m.mu.Lock()
		now := time.Now()

		for k, b := range m.buffers {
			if !m.shouldFlush(b, now) {
				continue
			}

			var n, size int

			for _, r := range b.requests {
				if n >= m.policy.MaxRequests || size+r.size > m.policy.MaxBytes {
					break
				}

				n++
				size += r.size
			}

			err := m.flush(ctx, k, b.requests[:n])
			if err != nil {
				// TODO logging

				// retry later
				continue
			}

			clear(b.requests[:n])
			b.requests = b.requests[n:]
			b.bytes -= size

			if len(b.requests) == 0 {
				delete(m.buffers, k)
			}
		}

		m.mu.Unlock()
	}
}
