-- Migration 009: Create cuprum_date_notes table for on-demand historical session notes.
--
-- Mirrors `app.models.CuprumDateNote` and follows Migration 006/008 Supabase
-- security hardening (RLS enabled, PostgREST `anon` / `authenticated` revoked).

CREATE TABLE IF NOT EXISTS public.cuprum_date_notes (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL DEFAULT 'HG=F',
    target_date VARCHAR(10) NOT NULL,
    locale VARCHAR(8) NOT NULL DEFAULT 'en',
    note TEXT NOT NULL,
    price_return_1d_pct DOUBLE PRECISION,
    price_return_5d_pct DOUBLE PRECISION,
    headline_count INTEGER DEFAULT 0,
    source_mode VARCHAR(32) NOT NULL DEFAULT 'llm',
    model_name VARCHAR(100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_cuprum_date_notes_sym_date_loc UNIQUE (symbol, target_date, locale)
);

CREATE INDEX IF NOT EXISTS ix_cuprum_date_notes_symbol
    ON public.cuprum_date_notes (symbol);

CREATE INDEX IF NOT EXISTS ix_cuprum_date_notes_target_date
    ON public.cuprum_date_notes (target_date);

CREATE INDEX IF NOT EXISTS ix_cuprum_date_notes_created_at
    ON public.cuprum_date_notes (created_at);

CREATE INDEX IF NOT EXISTS ix_cuprum_date_notes_lookup
    ON public.cuprum_date_notes (symbol, target_date, locale);

ALTER TABLE public.cuprum_date_notes ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON TABLE public.cuprum_date_notes FROM anon;
        REVOKE ALL ON SEQUENCE public.cuprum_date_notes_id_seq FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON TABLE public.cuprum_date_notes FROM authenticated;
        REVOKE ALL ON SEQUENCE public.cuprum_date_notes_id_seq FROM authenticated;
    END IF;
END $$;
