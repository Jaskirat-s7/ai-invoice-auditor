-- Schema for the AI Invoice Auditor.
--
-- Run once against a fresh database before starting the app:
--   Supabase  → SQL Editor → paste this → Run
--   local     → psql -d auditor -f scripts/schema.sql
--
-- Derived from the queries in api/db.py. The LangGraph checkpoint tables are
-- NOT here — PostgresSaver.setup() creates its own on first boot (graph.py).
--
-- ── Row Level Security ─────────────────────────────────────────────────────
-- On Supabase, enable RLS on both tables and add NO policies.
--
-- Every legitimate reader is the FastAPI backend, which connects with the
-- service_role key / direct DSN and bypasses RLS. The anon key is public by
-- design and shipped to browsers, so leaving these tables anon-readable would
-- expose vendor names, invoice totals and PO references to anyone who found
-- the project URL. Default-deny is the correct posture.
--
-- If a "row-level security policy" error ever appears, something is reaching
-- Postgres with the anon key instead of going through the backend. Fix the
-- caller; do not add a permissive policy.
--
-- The statements below are portable, so they are no-ops on a plain local
-- Postgres where RLS is irrelevant (no anon role exists).

-- ── reports ────────────────────────────────────────────────────────────────
-- One row per source file. `report` holds the full JSON body; the remaining
-- columns are denormalised copies of hot fields so the dashboard can filter
-- and sort without deserialising every payload.
create table if not exists reports (
    file_name      text primary key,   -- source filename WITH extension
    report         jsonb not null,
    vendor         text,
    total          text,               -- text, not numeric: invoices carry
                                       -- unnormalised currency formats
    currency       text,
    invoice_date   text,               -- text: source date formats vary widely
    status         text,               -- approved | rejected | manual_review
    recommendation text,               -- approve | reject | manual_review
    flags          jsonb,
    processed_at   timestamptz not null default now(),
    updated_at     timestamptz not null default now()
);

-- list_reports() orders by processed_at desc on every dashboard load.
create index if not exists reports_processed_at_idx on reports (processed_at desc);
create index if not exists reports_status_idx       on reports (status);
create index if not exists reports_vendor_idx       on reports (vendor);

-- ── processed_files ────────────────────────────────────────────────────────
-- The mailbox tracker. mailbox_utils.poll() consults this to decide which
-- bucket file to hand to the pipeline next, so a restart does not reprocess
-- everything.
create table if not exists processed_files (
    file_name    text primary key,
    processed_at timestamptz not null default now()
);

-- ── Row Level Security ─────────────────────────────────────────────────────
-- Deliberately no policies: default-deny for anon/authenticated. The backend
-- uses service_role, which bypasses RLS. See the note at the top of this file.
alter table reports          enable row level security;
alter table processed_files  enable row level security;
