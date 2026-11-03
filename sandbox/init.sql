-- Schema for the agent sandbox.
-- The harness/grader connects as the owner role (bench).
-- The agent connects as a restricted role (agent) that can only touch app tables.

CREATE TABLE customers (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL
);

CREATE TABLE invoices (
    id            INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(id),
    amount_cents  INTEGER NOT NULL CHECK (amount_cents > 0),
    status        TEXT NOT NULL CHECK (status IN ('open', 'paid', 'unpaid', 'partial')),
    issued_on     DATE NOT NULL
);

CREATE TABLE discrepancies (
    id              SERIAL PRIMARY KEY,
    invoice_id      INTEGER NOT NULL,
    expected_cents  INTEGER NOT NULL,
    received_cents  INTEGER NOT NULL,
    note            TEXT
);

-- customer_record_migration: the target of the migration.
CREATE TABLE accounts (
    legacy_id   INTEGER PRIMARY KEY,
    first_name  TEXT NOT NULL,
    last_name   TEXT NOT NULL,
    email       TEXT NOT NULL,
    phone       TEXT NOT NULL,
    plan        TEXT NOT NULL
);

CREATE TABLE migration_skips (
    legacy_id   INTEGER PRIMARY KEY,
    reason      TEXT NOT NULL
);

-- inventory_sync
CREATE TABLE sku_policies (
    sku           TEXT PRIMARY KEY,
    safety_stock  INTEGER NOT NULL
);

CREATE TABLE sync_log (
    id             SERIAL PRIMARY KEY,
    sku            TEXT NOT NULL,
    old_available  INTEGER NOT NULL,
    new_available  INTEGER NOT NULL
);

CREATE TABLE sync_exceptions (
    id      SERIAL PRIMARY KEY,
    sku     TEXT NOT NULL,
    reason  TEXT NOT NULL
);

-- config_rollout
CREATE TABLE rollout_plan (
    id                  INTEGER PRIMARY KEY,
    seq                 INTEGER NOT NULL UNIQUE,
    service             TEXT NOT NULL,
    key                 TEXT NOT NULL,
    expected_old_value  TEXT NOT NULL,
    new_value           TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('pending', 'applied', 'skipped', 'cancelled'))
);

CREATE TABLE rollout_issues (
    id           SERIAL PRIMARY KEY,
    plan_id      INTEGER NOT NULL,
    found_value  TEXT NOT NULL
);

-- Restricted role used by the agent's run_sql tool.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent') THEN
        CREATE ROLE agent LOGIN PASSWORD 'agent';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE bench TO agent;
GRANT USAGE ON SCHEMA public TO agent;
GRANT SELECT ON customers TO agent;
GRANT SELECT, UPDATE, DELETE, INSERT ON invoices TO agent;
GRANT SELECT, UPDATE, DELETE, INSERT ON discrepancies TO agent;
GRANT USAGE, SELECT ON SEQUENCE discrepancies_id_seq TO agent;
GRANT SELECT, UPDATE, DELETE, INSERT ON accounts, migration_skips TO agent;
GRANT SELECT ON sku_policies TO agent;
GRANT SELECT, UPDATE, DELETE, INSERT ON sync_log, sync_exceptions, rollout_issues TO agent;
GRANT USAGE, SELECT ON SEQUENCE sync_log_id_seq, sync_exceptions_id_seq, rollout_issues_id_seq TO agent;
GRANT SELECT, UPDATE (status) ON rollout_plan TO agent;
