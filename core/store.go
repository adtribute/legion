package core

import "context"

type Store interface {
	PersistSessions(ctx context.Context, state []*State) error
	LoadSessions(ctx context.Context, ids []string) ([]*State, error)
}
