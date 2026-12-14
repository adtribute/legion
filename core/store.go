package core

import "context"

type Store interface {
	PersistSessions(ctx context.Context, state []*State) error
	LoadSessions(ctx context.Context, ids []string) ([]*State, error)

	LoadUnhandledBatches(ctx context.Context) ([]*Batch, error)
	InsertBatch(ctx context.Context, b Batch) error
	MarkBatchHandled(ctx context.Context, id string) error
}
