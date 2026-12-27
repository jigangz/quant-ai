-- The live track record: one row per model, stock and close (app/db/prediction_log.py).
-- Safe to run multiple times.

CREATE TABLE IF NOT EXISTS prediction_log (
  id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  model_id         TEXT NOT NULL,
  ticker           TEXT NOT NULL,
  label_type       TEXT NOT NULL CHECK (label_type IN ('direction','volatility','meta_label')),

  predicted_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  horizon_days     INTEGER NOT NULL,          -- trading days
  predicted_value  NUMERIC NOT NULL,
  predicted_signal INTEGER,
  predicted_extras JSONB NOT NULL DEFAULT '{}'::jsonb,

  resolve_at       TIMESTAMPTZ NOT NULL,      -- there is no outcome before this
  actual_value     NUMERIC,
  actual_return    NUMERIC,
  is_correct       BOOLEAN,
  realized_r       NUMERIC,
  resolved_at      TIMESTAMPTZ,

  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- The close a forecast was made from (2026-12-27). The first forecast for a close stands.
ALTER TABLE prediction_log ADD COLUMN IF NOT EXISTS as_of DATE NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS prediction_log_once_per_close ON prediction_log(model_id, ticker, as_of);

CREATE INDEX IF NOT EXISTS idx_pred_log_resolve_pending
  ON prediction_log(resolve_at) WHERE resolved_at IS NULL;

-- Only the server's own connection reads and writes it.
ALTER TABLE prediction_log ENABLE ROW LEVEL SECURITY;
