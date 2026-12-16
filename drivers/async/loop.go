package async

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"time"

	"golang.org/x/sync/semaphore"
	"rippit.com/legion/core"
)

var (
	ErrReleased           = errors.New("can't deliver on closed reservation")
	ErrInvalidReservation = errors.New("invalid reservation size")
	ErrAgentExited        = errors.New("agent exited before handling event")
)

func NewAgentManager(ctx context.Context, llm *LlmBatchManager, store core.Store, maxActive int) (*AgentManager, error) {
	a := &AgentManager{
		ctx:        ctx,
		store:      store,
		agents:     make(map[string]*AgentLoop),
		slots:      semaphore.NewWeighted(int64(maxActive)),
		commits:    make(chan commitRequest),
		delivery:   make(chan delivery),
		sleep:      make(chan sleepRequest),
		exits:      make(chan agentExit),
		llm:        llm,
		commitSize: 500,
		commitWait: 20 * time.Millisecond,
		maxActive:  maxActive,
	}

	if llm != nil {
		llm.SetAgentManager(a)
	}

	go a.run(ctx)
	go a.commitProcess(ctx)

	return a, nil
}

type AgentManager struct {
	ctx   context.Context
	store core.Store

	agents map[string]*AgentLoop
	slots  *semaphore.Weighted

	commits  chan commitRequest
	delivery chan delivery
	sleep    chan sleepRequest
	exits    chan agentExit

	llm *LlmBatchManager

	commitSize int
	commitWait time.Duration
	maxActive  int
}

type commitRequest struct {
	state *core.State
	done  chan error
}

func (m *AgentManager) commitProcess(ctx context.Context) {
	buffer := make([]commitRequest, 0, m.commitSize)

	t := time.NewTimer(time.Hour)
	t.Stop()
	defer t.Stop()

	var timeout <-chan time.Time

	flush := func() {
		if len(buffer) == 0 {
			return
		}

		t.Stop()
		timeout = nil

		states := make([]*core.State, len(buffer))
		for i, commit := range buffer {
			states[i] = commit.state
		}

		c, cancel := context.WithTimeout(ctx, 30*time.Second)
		err := m.store.PersistSessions(c, states)
		cancel()

		for _, w := range buffer {
			w.done <- err
		}

		clear(buffer)
		buffer = buffer[:0]
	}

	for {
		select {
		case commit, ok := <-m.commits:
			if !ok {
				flush()
				return
			}

			if len(buffer) == 0 {
				t.Reset(m.commitWait)
				timeout = t.C
			}

			buffer = append(buffer, commit)

			if len(buffer) >= m.commitSize {
				flush()
			}
		case <-timeout:
			flush()
		}
	}
}

// block agent goroutine until state has been persisted.
func (m *AgentManager) Commit(ctx context.Context, s *core.State) error {
	r := commitRequest{
		state: s,
		done:  make(chan error),
	}

	select {
	case m.commits <- r:
	case <-ctx.Done():
		return ctx.Err()
	}

	return <-r.done
}

type eventEnvelope struct {
	event core.DeliverableEvent
	done  chan error
}

type delivery struct {
	slots  int64
	events []eventEnvelope
}

func (m *AgentManager) run(ctx context.Context) {
	for {
		select {
		case d := <-m.delivery:
			m.route(ctx, d)

		case s := <-m.sleep:
			m.trySleep(s)

		case e := <-m.exits:
			m.handleExit(e)

		case <-ctx.Done():
			return
		}
	}
}

type Reservation struct {
	mgr       *AgentManager
	remaining int64
	open      bool
}

func (m *AgentManager) Reserve(ctx context.Context, n int) (*Reservation, error) {
	if n <= 0 || n > m.maxActive {
		return nil, ErrInvalidReservation
	}

	if err := m.slots.Acquire(ctx, int64(n)); err != nil {
		return nil, err
	}

	return &Reservation{
		mgr:       m,
		remaining: int64(n),
		open:      true,
	}, nil
}

// blocks caller until events are confirmed to be handled and durably persisted
func (r *Reservation) Deliver(ctx context.Context, events []core.DeliverableEvent) error {
	if !r.open {
		return ErrReleased
	}

	acks := make([]chan error, 0, len(events))
	var errs []error

	d := delivery{
		slots:  r.remaining,
		events: make([]eventEnvelope, len(events)),
	}

	for i, e := range events {
		ch := make(chan error, 1)
		d.events[i] = eventEnvelope{
			event: e,
			done:  ch,
		}
		acks = append(acks, ch)
	}

	// AgentManager.run now owns these allocations
	select {
	case r.mgr.delivery <- d:
		r.remaining = 0
		r.open = false

	case <-ctx.Done():
		r.Release()
		return ctx.Err()
	}

	for _, ch := range acks {
		select {
		case err := <-ch:
			if err != nil {
				errs = append(errs, err)
			}
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	return errors.Join(errs...)
}

func (r *Reservation) Release() {
	if r.remaining > 0 {
		r.mgr.slots.Release(r.remaining)
		r.remaining = 0
	}
	r.open = false
}

func (m *AgentManager) ensureAgents(ctx context.Context, d *delivery) error {
	missing := make(map[string]struct{})
	for _, e := range d.events {
		sessId := e.event.EventSessionId()
		if _, ok := m.agents[sessId]; ok {
			continue
		}
		missing[sessId] = struct{}{}
	}

	if len(missing) == 0 {
		return nil
	}

	if int64(len(missing)) > d.slots {
		return ErrInvalidReservation
	}

	ids := slices.Collect(maps.Keys(missing))

	c, cancel := context.WithTimeout(ctx, time.Second*30)
	states, err := m.store.LoadSessions(c, ids)
	cancel()
	if err != nil {
		return err
	}

	for _, state := range states {
		if _, ok := missing[state.SessionId]; !ok {
			continue
		}

		delete(missing, state.SessionId)

		a := &AgentLoop{
			events: make(chan eventEnvelope, 1),
			state:  state,
			mgr:    m,
			// TODO: spec?
		}
		m.agents[state.SessionId] = a
		d.slots--
		go func() {
			err := a.run(ctx)
			m.exits <- agentExit{agent: a, err: err}
		}()
	}

	return nil
}

func (m *AgentManager) route(ctx context.Context, d delivery) {
	defer func() {
		if d.slots > 0 {
			m.slots.Release(d.slots)
		}
	}()

	if err := m.ensureAgents(ctx, &d); err != nil {
		for _, e := range d.events {
			e.done <- err
		}
		return
	}

	for _, e := range d.events {
		a, ok := m.agents[e.event.EventSessionId()]
		if !ok {
			e.done <- core.ErrSessionNotFound
			continue
		}
		a.events <- e
	}
}

type sleepRequest struct {
	agent *AgentLoop
	done  chan bool
}

type agentExit struct {
	agent *AgentLoop
	err   error
}

func (m *AgentManager) trySleep(s sleepRequest) {
	a := s.agent

	if m.agents[a.state.SessionId] != a || len(a.events) > 0 {
		s.done <- false
		return
	}

	m.unregister(a)
	s.done <- true
}

func (m *AgentManager) handleExit(e agentExit) {
	a := e.agent

	if !m.unregister(a) {
		return
	}

	err := e.err
	if err == nil {
		err = ErrAgentExited
	}

	for ev := range a.events {
		ev.done <- err
	}
}

func (m *AgentManager) unregister(a *AgentLoop) bool {
	if m.agents[a.state.SessionId] != a {
		return false
	}

	delete(m.agents, a.state.SessionId)
	close(a.events)
	m.slots.Release(1)

	return true
}

type AgentLoop struct {
	events chan eventEnvelope
	spec   *core.AgentSpec
	state  *core.State
	mgr    *AgentManager
}

func (a *AgentLoop) run(ctx context.Context) error {
	for {
		select {
		case e, ok := <-a.events:
			if !ok {
				return nil
			}

			err := a.handle(ctx, e)

			if err != nil {
				return err
			}

			ok, err = a.sleep(ctx)
			if err != nil || ok {
				return err
			}

		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (a *AgentLoop) handle(ctx context.Context, e eventEnvelope) error {
	err := a.apply(ctx, []core.Event{e.event})
	e.done <- err

	if err != nil {
		return err
	}

	for {
		next, err := a.advance(ctx)
		if err != nil {
			return err
		}

		if next == nil {
			return nil
		}

		if err := a.apply(ctx, next); err != nil {
			return err
		}
	}
}

func (a *AgentLoop) apply(ctx context.Context, ee []core.Event) error {
	for _, e := range ee {
		if err := a.state.Step(e); err != nil {
			return err
		}
	}

	return a.mgr.Commit(ctx, a.state)
}

func (a *AgentLoop) advance(ctx context.Context) ([]core.Event, error) {
	switch a.state.Status {
	case core.Idle, core.Errored:
		return nil, nil

	case core.AwaitingLLM:
		req, err := a.state.LlmCall(a.spec)
		if err != nil {
			return nil, err
		}
		return nil, a.mgr.llm.Submit(ctx, req)

	case core.CallingTools:
		var events []core.Event

		for _, call := range a.state.PendingTools {
			if _, ok := a.state.PromisedTools[call.CallID]; ok {
				continue
			}

			args := core.ParseToolArgs(call)

			if call.Type == "tool_search_call" || call.Name == "ToolSearch" {
				q, _ := args["query"].(string)
				lim := 5
				if l, ok := args["limit"].(float64); ok && l > 0 {
					lim = int(l)
				}
				events = append(events, core.ToolSearchResults{
					CallId:     call.CallID,
					FoundTools: core.ToolSearch(a.spec, q, lim),
				})
				continue
			}

			t := a.spec.FindTool(call.Name)
			if t == nil {
				events = append(events, core.ToolCompleted{
					SessionId: a.state.SessionId,
					CallId:    call.CallID,
					Result:    map[string]any{"error": fmt.Sprintf("tool %s not found", call.Name)},
					IsError:   true,
				})
				continue
			}

			if t.Type == "tool_search" {
				q, _ := args["query"].(string)
				lim := 5
				if l, ok := args["limit"].(float64); ok && l > 0 {
					lim = int(l)
				}
				events = append(events, core.ToolSearchResults{
					CallId:     call.CallID,
					FoundTools: core.ToolSearch(a.spec, q, lim),
				})
				continue
			}

			asyncResp, syncResp, err := t.Call(ctx, args)
			if err != nil {
				if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
					return nil, err
				}
				events = append(events, core.ToolCompleted{
					SessionId:   a.state.SessionId,
					CallId:      call.CallID,
					Result:      map[string]any{"error": err.Error()},
					IsError:     true,
					ShouldRetry: t.Idempotent,
				})
				continue
			}

			if asyncResp != nil {
				events = append(events, core.AsyncToolPromise{
					CallId:  call.CallID,
					Expires: asyncResp.Expires,
				})
				continue
			}

			if syncResp != nil {
				events = append(events, core.ToolCompleted{
					SessionId: a.state.SessionId,
					CallId:    call.CallID,
					Result:    syncResp.Result,
					IsError:   syncResp.IsError,
				})
				continue
			}

			// TODO log this bad state caused by misbehaving tool caller

			events = append(events, core.ToolCompleted{
				SessionId: a.state.SessionId,
				CallId:    call.CallID,
				Result:    nil,
			})
		}

		if len(events) == 0 {
			return nil, nil
		}
		return events, nil

	default:
		return nil, core.ErrInvalidState
	}
}

func (a *AgentLoop) sleep(ctx context.Context) (bool, error) {
	r := sleepRequest{
		agent: a,
		done:  make(chan bool, 1),
	}

	select {
	case a.mgr.sleep <- r:
	case <-ctx.Done():
		return false, ctx.Err()
	}

	return <-r.done, nil
}
