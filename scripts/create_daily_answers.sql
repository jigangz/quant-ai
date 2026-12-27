-- What the API hands out instead of computing it on the free server: app/services/daily_answers.py
CREATE TABLE IF NOT EXISTS daily_answers (
    name    text PRIMARY KEY,
    body    text NOT NULL,
    made_at timestamptz NOT NULL DEFAULT now()
);

-- Only the server's own connection reads and writes it.
ALTER TABLE daily_answers ENABLE ROW LEVEL SECURITY;
