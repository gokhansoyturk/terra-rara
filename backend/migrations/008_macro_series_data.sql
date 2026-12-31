-- Migration 008: Create durable macro_series_data table for FRED & OECD SDMX series.
--
-- Mirrors `lme_warehouse_data` persistence so GitHub Actions audits and worker
-- runs never silently lose macro series when FRED CSV endpoints throttle/timeout.
-- Follows Migration 006 Supabase security hardening (RLS enabled, PostgREST
-- `anon` / `authenticated` roles revoked).

CREATE TABLE IF NOT EXISTS public.macro_series_data (
    id BIGSERIAL PRIMARY KEY,
    series_id VARCHAR(40) NOT NULL,
    date TIMESTAMPTZ NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    source VARCHAR(32) NOT NULL DEFAULT 'fred',
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_macro_series_date UNIQUE (series_id, date)
);

CREATE INDEX IF NOT EXISTS ix_macro_series_date
    ON public.macro_series_data (series_id, date);

CREATE INDEX IF NOT EXISTS ix_macro_series_data_series_id
    ON public.macro_series_data (series_id);

CREATE INDEX IF NOT EXISTS ix_macro_series_data_date
    ON public.macro_series_data (date);

ALTER TABLE public.macro_series_data ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON TABLE public.macro_series_data FROM anon;
        REVOKE ALL ON SEQUENCE public.macro_series_data_id_seq FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON TABLE public.macro_series_data FROM authenticated;
        REVOKE ALL ON SEQUENCE public.macro_series_data_id_seq FROM authenticated;
    END IF;
END $$;
