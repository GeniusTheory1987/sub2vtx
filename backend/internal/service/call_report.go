package service

import (
	"context"
	"database/sql"
	"log"
	"strings"
	"time"

	_ "github.com/lib/pq"
)

// CallReport is one row of the vendor-facing vertex_reporting.calls table.
// Field values are opaque identifiers except for the model/usage columns.
type CallReport struct {
	ID           string
	StartedAt    int64
	FinishedAt   int64
	KeyID        string
	VersionID    string
	SupplierID   string
	GroupID      string
	Alias        string
	Model        string
	Operation    string
	Status       string
	GenerationID string
	Billing      string
	Cost         int64
	InputTokens  int64
	OutputTokens int64
	MRRequestID  string
	MRSessionID  string
}

var callReportDB *sql.DB

// InitCallReporter opens the reporting database. An empty DSN disables
// call reporting without failing startup.
func InitCallReporter(dsn string) error {
	dsn = strings.TrimSpace(dsn)
	if dsn == "" {
		return nil
	}
	db, err := sql.Open("postgres", dsn)
	if err != nil {
		return err
	}
	db.SetMaxOpenConns(4)
	db.SetMaxIdleConns(2)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return err
	}
	callReportDB = db
	return nil
}

// ReportCall asynchronously inserts a call row. Failures are logged and never
// affect the proxied response.
func ReportCall(r *CallReport) {
	if r == nil || callReportDB == nil {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, err := callReportDB.ExecContext(ctx, `
			INSERT INTO calls (
				id, started_at, finished_at, key_id, version_id, supplier_id,
				group_id, alias, model, operation, status, generation_id,
				billing, cost, input_tokens, output_tokens,
				mr_request_id, mr_session_id
			) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
			ON CONFLICT (id) DO NOTHING`,
			r.ID, r.StartedAt, r.FinishedAt, r.KeyID, r.VersionID, r.SupplierID,
			r.GroupID, r.Alias, r.Model, r.Operation, r.Status, nullable(r.GenerationID),
			r.Billing, r.Cost, r.InputTokens, r.OutputTokens,
			nullable(r.MRRequestID), nullable(r.MRSessionID))
		if err != nil {
			log.Printf("call report insert failed: %v", err)
		}
	}()
}

func nullable(s string) any {
	if s == "" {
		return nil
	}
	return s
}
