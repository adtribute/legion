package async

import (
	"context"
	"encoding/json/v2"
	"errors"
	"sync"
	"time"

	"rippit.com/legion/core"
)

type BatchStatus uint64

const (
	Waiting BatchStatus = iota
	Completed
	Failed
)

type Store interface {
	LoadUnhandledBatches(ctx context.Context) ([]*Batch, error)
	InsertBatch(ctx context.Context, b Batch) error
	MarkBatchHandled(ctx context.Context, id string) error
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
	Submit(ctx context.Context, reqs []core.LlmRequest) (string, error)
	Status(ctx context.Context, id string) (BatchMeta, error)
	Results(ctx context.Context, id string) ([]core.LlmResult, error)
	List(ctx context.Context) ([]BatchMeta, error)
}

type bufferKey struct {
	Model    string
	TenantId string
}

type buffer struct {
	requests []core.LlmRequest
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
	buffers map[bufferKey]*buffer
	batches map[string]*Batch
	calls   map[string]struct{}

	provider BatchProvider
	policy   BatchPolicy
	store    Store
	agents   *AgentManager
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
		buffers:  make(map[bufferKey]*buffer),
		batches:  make(map[string]*Batch),
		calls:    make(map[string]struct{}),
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

	go m.flushLoop(ctx)
	go m.pollLoop(ctx)

	return m, nil
}

func (m *LlmBatchManager) SetAgentManager(a *AgentManager) {
	m.mu.Lock()
	m.agents = a
	m.mu.Unlock()
}

var ErrRequestTooLarge = errors.New("request too large")

func (m *LlmBatchManager) Submit(ctx context.Context, request core.LlmRequest) error {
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

	request.Bytes = len(data) + len(request.CallId) + 128
	if request.Bytes > m.policy.MaxBytes {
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
	b.bytes += request.Bytes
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

func (m *LlmBatchManager) flush(ctx context.Context, k bufferKey, reqs []core.LlmRequest) error {
	id, err := m.provider.Submit(ctx, reqs)
	if err != nil {
		return err
	}

	b := &Batch{
		ProviderId: id,
		Model:      k.Model,
		TenantId:   k.TenantId,
		Entries:    make([]batchKey, len(reqs)),
		CreatedAt:  time.Now(),
	}

	for i, req := range reqs {
		b.Entries[i] = batchKey{callId: req.CallId, sessionId: req.SessionId}
	}

	err = m.store.InsertBatch(ctx, *b)
	if err != nil {
		// money spent at this point, might as well try to let it go e2e just in memory
		// but would like this to be more durable, maybe recover from BatchProvider.List

		// TODO logging
	}

	m.mu.Lock()
	m.batches[id] = b
	m.mu.Unlock()

	return nil
}

func (m *LlmBatchManager) flushLoop(ctx context.Context) {
	t := time.NewTicker(time.Second)
	defer t.Stop()

	for {
		select {
		case <-t.C:
		case <-ctx.Done():
			return
		}

		type flushJob struct {
			key  bufferKey
			reqs []core.LlmRequest
		}
		var jobs []flushJob

		m.mu.Lock()
		now := time.Now()

		for k, b := range m.buffers {
			if !m.shouldFlush(b, now) {
				continue
			}

			var n, size int

			for _, r := range b.requests {
				if n >= m.policy.MaxRequests || size+r.Bytes > m.policy.MaxBytes {
					break
				}

				n++
				size += r.Bytes
			}

			reqs := make([]core.LlmRequest, n)
			copy(reqs, b.requests[:n])

			clear(b.requests[:n])
			b.requests = b.requests[n:]
			b.bytes -= size

			if len(b.requests) == 0 {
				delete(m.buffers, k)
			}

			jobs = append(jobs, flushJob{key: k, reqs: reqs})
		}

		m.mu.Unlock()

		for _, j := range jobs {
			if err := m.flush(ctx, j.key, j.reqs); err != nil {
				// TODO logging

				// retry later
				m.mu.Lock()
				b := m.buffers[j.key]
				if b == nil {
					b = &buffer{first: now}
					m.buffers[j.key] = b
				}
				b.requests = append(j.reqs, b.requests...)
				for _, r := range j.reqs {
					b.bytes += r.Bytes
				}
				m.mu.Unlock()
			}
		}
	}
}

func (m *LlmBatchManager) pollLoop(ctx context.Context) {
	t := time.NewTicker(m.policy.PollEvery)
	defer t.Stop()

	for {
		select {
		case <-t.C:
		case <-ctx.Done():
			return
		}

		m.poll(ctx)
	}
}

func (m *LlmBatchManager) poll(ctx context.Context) {
	m.mu.Lock()
	if m.agents == nil {
		m.mu.Unlock()
		return
	}

	pending := make([]*Batch, 0, len(m.batches))
	for _, b := range m.batches {
		if !b.Handled {
			pending = append(pending, b)
		}
	}
	m.mu.Unlock()

	for _, b := range pending {
		meta, err := m.provider.Status(ctx, b.ProviderId)
		if err != nil {
			// TODO logging
			continue
		}
		if meta.Status == Waiting {
			continue
		}

		if meta.Status == Completed {
			m.resolveCompleted(ctx, b)
			continue
		}

		if meta.Status == Failed {
			m.resolveFailed(ctx, b)
			continue
		}
	}
}

func (m *LlmBatchManager) resolveCompleted(ctx context.Context, b *Batch) {
	res, err := m.agents.Reserve(ctx, len(b.Entries))
	if err != nil {
		return
	}

	results, err := m.provider.Results(ctx, b.ProviderId)
	if err != nil {
		// TODO logging
		// just try again later
		res.Release()
		return
	}

	sessByCall := make(map[string]string, len(b.Entries))
	for _, e := range b.Entries {
		sessByCall[e.callId] = e.sessionId
	}

	events := make([]core.DeliverableEvent, len(results))
	for i, r := range results {
		sess := r.SessionId
		if sess == "" {
			sess = sessByCall[r.CallId]
		}
		events[i] = core.LlmCompleted{
			SessionId: sess,
			CallId:    r.CallId,
			Output:    r.RawResponse.Output,
		}
	}

	if err := res.Deliver(ctx, events); err != nil {
		// TODO logging
		return
	}

	if err := m.store.MarkBatchHandled(ctx, b.ProviderId); err != nil {
		// TODO logging
		return
	}

	m.mu.Lock()
	b.Handled = true
	delete(m.batches, b.ProviderId)
	for _, e := range b.Entries {
		delete(m.calls, e.callId)
	}
	m.mu.Unlock()
}

func (m *LlmBatchManager) resolveFailed(ctx context.Context, b *Batch) {
	res, err := m.agents.Reserve(ctx, len(b.Entries))
	if err != nil {
		return
	}

	events := make([]core.DeliverableEvent, len(b.Entries))
	for i, e := range b.Entries {
		events[i] = core.LlmFailed{
			SessionId: e.sessionId,
			CallId:    e.callId,
		}
	}

	if err := res.Deliver(ctx, events); err != nil {
		// TODO logging
		return
	}

	if err := m.store.MarkBatchHandled(ctx, b.ProviderId); err != nil {
		// TODO logging
		return
	}

	m.mu.Lock()
	b.Handled = true
	delete(m.batches, b.ProviderId)
	for _, e := range b.Entries {
		delete(m.calls, e.callId)
	}
	m.mu.Unlock()
}
