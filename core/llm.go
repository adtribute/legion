package core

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
	Entries    []batchKey
	CreatedAt  time.Time
	Handled    bool
}

type batchKey struct {
	callId    string
	sessionId string
}

type BatchProvider interface {
	Submit(ctx context.Context, reqs []LLMRequest) (string, error)
	Status(ctx context.Context, id string) (BatchMeta, error)
	Results(ctx context.Context, id string) ([]LLMResult, error)
	List(ctx context.Context) ([]BatchMeta, error)
}

type bufferKey struct {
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

type EventReceiver func(context.Context, []Event) error

type LlmBatchManager struct {
	mu      sync.Mutex
	buffers map[bufferKey]*buffer
	batches map[string]*Batch
	calls   map[string]struct{}

	provider BatchProvider
	policy   BatchPolicy
	store    Store
	deliver  EventReceiver
}

func NewLlmBatchManager(
	ctx context.Context,
	provider BatchProvider,
	store Store,
	deliver EventReceiver,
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
		buffers:  make(map[bufferKey]*buffer),
		batches:  make(map[string]*Batch),
		calls:    make(map[string]struct{}),
		deliver:  deliver,
	}

	batches, err := store.LoadUnhandledBatches(ctx)
	if err != nil {
		return nil, err
	}

	for _, b := range batches {
		m.batches[b.ProviderId] = b

		for _, e := range b.Entries {
			m.calls[e.callId] = struct{}{}
		}
	}

	return m, nil
}

var ErrRequestTooLarge = errors.New("request too large")

func (m *LlmBatchManager) Submit(ctx context.Context, request LLMRequest) error {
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

	k := bufferKey{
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

func (m *LlmBatchManager) flush(ctx context.Context, k bufferKey, reqs []LLMRequest) error {
	id, err := m.provider.Submit(ctx, reqs)
	if err != nil {
		return err
	}

	b := Batch{
		ProviderId: id,
		Model:      k.Model,
		TenantId:   k.TenantId,
		Entries:    make([]batchKey, len(reqs)),
		CreatedAt:  time.Now(),
	}

	for i, req := range reqs {
		b.Entries[i] = batchKey{callId: req.CallId, sessionId: req.SessionId}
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

func (m *LlmBatchManager) resolveBatch(ctx context.Context, batch *Batch, meta BatchMeta) {
	if meta.Status == Failed {
		failures := make([]Event, len(batch.Entries))
		for i, call := range batch.Entries {
			failures[i] = LlmFailed{SessionId: call.sessionId, CallId: call.callId}
		}
		if err := m.deliver(ctx, failures); err != nil {
			// TODO loggin
			return
		}
		m.mu.Lock()
		delete(m.batches, meta.Id)
		for _, call := range batch.Entries {
			delete(m.calls, call.callId)
		}
		m.mu.Unlock()
	}

	results, err := m.provider.Results(ctx, meta.Id)
	if err != nil {
		// TODO logging
		// just try again later
		return
	}

	var events []Event

	m.deliver(ctx)
}

func (m *LlmBatchManager) pollLoop(ctx context.Context) {
	t := time.NewTicker(30 * time.Second)
	for {
		select {
		case <-t.C:
		case <-ctx.Done():
			return
		}

		m.mu.Lock()

		for id, batch := range m.batches {
			meta, err := m.provider.Status(ctx, id)
			if err != nil {
				// TODO logging
				continue
			}

			if meta.Status == Waiting {
				continue
			}
		}

		m.mu.Unlock()
	}
}
