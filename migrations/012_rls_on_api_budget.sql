-- Stage 44 — RLS for the one table an EARLIER migration created without it.
--
-- `api_budget` is created by 002_concurrency_safety.sql, which has no ENABLE
-- ROW LEVEL SECURITY. In production it already has RLS on: the read-only live
-- check of 2026-12-03 (scripts/rls_check.py) found it among the seven older
-- tables with RLS enabled, set outside this repository. So applying this file
-- there changes nothing. It was NOT run against production by this stage.
--
-- It exists so that a database built from migrations/ alone has the same RLS
-- state as production. tests/test_rls_on_every_table.py requires every CREATE
-- TABLE in migrations/ to be followed, in the same or a later file, by ENABLE
-- ROW LEVEL SECURITY for that table.
--
-- IDEMPOTENT: enabling RLS where it is already on is a no-op.

ALTER TABLE IF EXISTS public.api_budget ENABLE ROW LEVEL SECURITY;
