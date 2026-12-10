package llm

import "context"

type Store interface {
	LoadUnhandledBatches(ctx context.Context) ([]Batch, error)
	InsertBatch(ctx context.Context, b Batch) error
	MarkBatchHandled(ctx context.Context, id string) error
}
