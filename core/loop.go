package core

import (
	"context"
	"errors"
	"time"
)

type AgentManager struct {
	store Store

	agents map[string]*AgentLoop

	commits  chan commitRequest
	delivery chan delivery
	sleep    chan sleepRequest

	commitSize int
	commitWait time.Duration
}

type commitRequest struct {
	state *State
	done  chan error
}

func (m *AgentManager) commitProcess(ctx context.Context) {
	buffer := make([]commitRequest, m.commitSize)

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

		states := make([]*State, len(buffer))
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
func (m *AgentManager) Commit(ctx context.Context, s *State) error {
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
	event Event
	done  chan error
}

type delivery []eventEnvelope

func (m *AgentManager) run(ctx context.Context) {
	for {
		select {
		case d := <-m.delivery:
			m.route(ctx, d)
		case s := <-m.sleep:
			m.trySleep(ctx, s)
		case <-ctx.Done():
			return
		}
	}
}

// blocks caller until events are confirmed to be handled and durably persisted
func (m *AgentManager) Deliver(ctx context.Context, events []Event) error {
	acks := make([]chan error, 0, len(events))
	var errs []error

	d := make(delivery, len(events))

	for i, e := range events {
		ch := make(chan error, 1)
		d[i] = eventEnvelope{
			event: e,
			done:  ch,
		}
		acks = append(acks, ch)
	}

	m.delivery <- d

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

func (m *AgentManager) ensureAgents(ctx context.Context, d delivery) error {
	missing := make([]string, 0, len(d))
	for _, e := range d {
		sessId := e.event.eventSessionId()
		if _, ok := m.agents[sessId]; ok {
			continue
		}
		missing = append(missing, sessId)
	}

	if len(missing) == 0 {
		return nil
	}

	c, cancel := context.WithTimeout(ctx, time.Second*30)
	states, err := m.store.LoadSessions(c, missing)
	cancel()
	if err != nil {
		return err
	}

	for _, state := range states {
		a := &AgentLoop{
			events: make(chan eventEnvelope, 1),
			state:  state,
			mgr:    m,
			// TODO: spec?
		}
		m.agents[state.SessionId] = a
		go a.run()
	}
	return nil
}

func (m *AgentManager) route(ctx context.Context, d delivery) error {
	if err := m.ensureAgents(ctx, d); err != nil {
		return err
	}

	for _, e := range d {
		m.agents[e.event.eventSessionId()].events <- e
	}
	return nil
}

type sleepRequest struct {
	agent *AgentLoop
	done  chan bool
}

func (m *AgentManager) trySleep(ctx context.Context, s sleepRequest) {
	a := s.agent
	if m.agents[a.state.SessionId] != a || len(a.events) > 0 {
		s.done <- false
		return
	}

	delete(m.agents, a.state.SessionId)
	close(a.events)

	s.done <- true
}

type AgentLoop struct {
	events chan eventEnvelope
	spec   *AgentSpec
	state  *State
	mgr    *AgentManager
}

func (a *AgentLoop) run(ctx context.Context) {
	for {
		var timeout <-chan time.Time
		var shutdown chan bool

		select {
		case envelope, ok := <-a.events:
			if !ok {
				return
			}

			if err := a.state.Step(envelope.event); err != nil {
				// TODO error handling
			}

			if err := a.mgr.Commit(ctx, a.state); err != nil {
				// TODO error handling
			}

			switch a.state.Status {
			case Idle:
				shutdown = a.sleep()

			case AwaitingLLM:
				// call a.mgr.llm.Submit()
				shutdown = a.sleep()

				// case CallingTool:
			}
		case <-timeout:
			shutdown = a.sleep()

		case ok := <-shutdown:
			if ok {
				return
			}
		}
	}
}

func (a *AgentLoop) sleep() chan bool {
	done := make(chan bool)
	a.mgr.sleep <- sleepRequest{
		agent: a,
		done:  done,
	}
	return done
}
