package async

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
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
	ProviderId  string // External batch ID
	Model       string
	TenantId    string
	Entries     []batchKey
	CreatedAt   time.Time
	unpersisted bool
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
	times    []time.Time
	bytes    int
	retryAt  time.Time
	failures int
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

var (
	ErrRequestTooLarge = errors.New("request too large")
	ErrMissingResult   = errors.New("missing result from completed batch")
	ErrBatchFailed     = errors.New("batch failed")
)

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

	m.mu.Lock()
	if _, exists := m.calls[request.CallId]; exists {
		m.mu.Unlock()
		return nil
	}

	b := m.buffers[k]
	if b == nil {
		b = &buffer{}
		m.buffers[k] = b
	}

	b.requests = append(b.requests, request)
	b.times = append(b.times, time.Now())
	b.bytes += request.Bytes

	m.calls[request.CallId] = struct{}{}

	m.mu.Unlock()

	return nil
}

func flushBackoff(failures int) time.Duration {
	const (
		base = 2 * time.Second
		max  = time.Minute
	)
	d := base << min(failures-1, 5)
	if d > max {
		return max
	}
	return d
}

func (m *LlmBatchManager) shouldFlush(b *buffer, now time.Time) bool {
	if now.Before(b.retryAt) {
		return false
	}

	n := len(b.requests)
	p := m.policy

	return n > 0 && n >= p.MinRequests && (n >= p.MaxRequests ||
		b.bytes >= p.MaxBytes ||
		now.Sub(b.times[0]) >= p.MaxWait ||
		now.Sub(b.times[n-1]) >= p.Debounce)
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
		b.unpersisted = true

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
			key      bufferKey
			reqs     []core.LlmRequest
			times    []time.Time
			failures int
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

			// cap at n so retry append cannot overwrite b.requests[n:]
			reqs := b.requests[:n:n]
			times := b.times[:n:n]

			b.requests = b.requests[n:]
			b.times = b.times[n:]
			b.bytes -= size

			failures := b.failures
			b.failures = 0
			b.retryAt = time.Time{}

			if len(b.requests) == 0 {
				delete(m.buffers, k)
			}

			jobs = append(jobs, flushJob{
				key:      k,
				reqs:     reqs,
				times:    times,
				failures: failures,
			})
		}

		m.mu.Unlock()

		for _, j := range jobs {
			if err := m.flush(ctx, j.key, j.reqs); err != nil {
				// TODO logging

				// retry later
				failAt := time.Now()
				failures := j.failures + 1

				m.mu.Lock()
				b := m.buffers[j.key]
				if b == nil {
					b = &buffer{
						requests: j.reqs,
						times:    j.times,
					}
					m.buffers[j.key] = b
				} else {
					b.requests = append(j.reqs, b.requests...)
					b.times = append(j.times, b.times...)
				}
				for _, r := range j.reqs {
					b.bytes += r.Bytes
				}
				if failures > b.failures {
					b.failures = failures
				}
				retryAt := failAt.Add(flushBackoff(b.failures))
				if retryAt.After(b.retryAt) {
					b.retryAt = retryAt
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
		pending = append(pending, b)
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

func hasRetryableErr(err error) bool {
	if err == nil {
		return false
	}
	if u, ok := err.(interface{ Unwrap() []error }); ok {
		for _, e := range u.Unwrap() {
			if !errors.Is(e, core.ErrSessionNotFound) {
				return true
			}
		}
		return false
	}
	return !errors.Is(err, core.ErrSessionNotFound)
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

	missing := make(map[string]string, len(b.Entries))
	for _, e := range b.Entries {
		missing[e.callId] = e.sessionId
	}

	events := make([]core.DeliverableEvent, 0, len(b.Entries))
	for _, r := range results {
		if _, ok := missing[r.CallId]; !ok {
			continue
		}
		delete(missing, r.CallId)

		if r.RawResponse.Error.Code != "" || r.RawResponse.Error.Message != "" {
			events = append(events, core.LlmFailed{
				SessionId: r.SessionId,
				CallId:    r.CallId,
				Err:       fmt.Errorf("%s: %s", r.RawResponse.Error.Code, r.RawResponse.Error.Message),
			})
			continue
		}

		events = append(events, core.LlmCompleted{
			SessionId: r.SessionId,
			CallId:    r.CallId,
			Output:    r.RawResponse.Output,
		})
	}

	for callId, sess := range missing {
		events = append(events, core.LlmFailed{
			SessionId: sess,
			CallId:    callId,
			Err:       ErrMissingResult,
		})
	}

	if err := res.Deliver(ctx, events); hasRetryableErr(err) {
		// TODO logging
		return
	}

	if !b.unpersisted {
		if err := m.store.MarkBatchHandled(ctx, b.ProviderId); err != nil {
			// TODO logging
			return
		}
	}

	m.mu.Lock()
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
			Err:       ErrBatchFailed,
		}
	}

	if err := res.Deliver(ctx, events); hasRetryableErr(err) {
		// TODO logging
		return
	}

	if !b.unpersisted {
		if err := m.store.MarkBatchHandled(ctx, b.ProviderId); err != nil {
			// TODO logging
			return
		}
	}

	m.mu.Lock()
	delete(m.batches, b.ProviderId)
	for _, e := range b.Entries {
		delete(m.calls, e.callId)
	}
	m.mu.Unlock()
}
