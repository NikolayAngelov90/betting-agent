-- Stage 44 — RLS on every public table; nothing granted to the API roles.
--
-- APPLIED TO PRODUCTION ON 2026-12-03 BY THE OPERATOR, through the Supabase
-- migration "lock_public_schema_rls_and_revoke_anon". This file records it in
-- the repository; it was NOT run from here. Verified afterwards: RLS on for all
-- 16 public tables, anon/authenticated hold no table privileges, postgres keeps
-- full access, and the advisor's critical finding is gone. The only remaining
-- advisor note is the intended INFO "RLS enabled, no policy".
--
-- WHY. Supabase's security advisor flagged `rls_disabled_in_public`
-- (critical). Nine public tables, all created in recent stages, had RLS
-- disabled while `anon` and `authenticated` held full table privileges. That
-- meant the data API could read and write them with the public anon key. The
-- seven older tables already had RLS on. Edge logs for the previous 24 hours
-- showed no /rest/v1 data access; older logs are not retained on this plan.
-- The pipeline connects as `postgres` (table owner, RLS not forced), so it is
-- unaffected.
--
-- IDEMPOTENT. ENABLE ROW LEVEL SECURITY on a table that already has it, and
-- REVOKE of a privilege that is not held, are both no-ops. `IF EXISTS` lets
-- this run on a database that lacks one of the nine. The roles `anon` and
-- `authenticated` exist on Supabase; elsewhere the REVOKE statements fail, and
-- this file is Supabase-specific.

ALTER TABLE IF EXISTS public.pick_runs           ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.shadow_picks        ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.pick_observations   ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.odds_snapshots      ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.oddspapi_probe      ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.oddspapi_probe_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.match_score_reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.team_former_names   ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS public.injury_observations ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM anon, authenticated;
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA public FROM anon, authenticated;

ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
    REVOKE ALL ON TABLES FROM anon, authenticated;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
    REVOKE ALL ON SEQUENCES FROM anon, authenticated;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public
    REVOKE EXECUTE ON FUNCTIONS FROM anon, authenticated;
