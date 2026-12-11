-- 002_genstudio.sql  (apply AFTER 001_init.sql, in the Supabase SQL Editor; idempotent)
-- GenStudio adds a diffusion model (DDPM), FID/IS evaluations, and signed provenance
-- manifests for every served sample.
--
-- DATA POLICY (enforced by the schema, not just the docs):
--   * samples store a SHA-256 of the pixels + a 14x14 thumbnail (~200 B). There is NO
--     column that can hold a full-resolution image.
--   * provenance_manifests store the signed claim (JSON). Public by design: auditing
--     requires that anyone can fetch it.

-- runs: seed + DDPM config/convergence + the headline evaluation numbers -------------
alter table runs add column if not exists seed            integer;
alter table runs add column if not exists ddpm_epochs     integer;
alter table runs add column if not exists ddpm_timesteps  integer;
alter table runs add column if not exists ddpm_loss       double precision;  -- held-out eps-MSE
alter table runs add column if not exists fid_vae         double precision;
alter table runs add column if not exists fid_ddpm        double precision;
alter table runs add column if not exists is_vae          double precision;
alter table runs add column if not exists is_ddpm         double precision;

-- run_artifacts: one row per (run, model kind) ---------------------------------------
alter table run_artifacts add column if not exists kind text not null default 'vae';
alter table run_artifacts drop constraint if exists run_artifacts_pkey;
alter table run_artifacts add primary key (run_id, kind);

-- evaluations: full FID / IS detail with bootstrap intervals --------------------------
create table if not exists evaluations (
    id             bigint generated always as identity primary key,
    run_id         bigint not null references runs (id) on delete cascade,
    model_kind     text   not null check (model_kind in ('vae', 'ddpm')),
    n_samples      integer not null,
    n_bootstrap    integer not null,
    eval_seed      integer not null,
    backend        text   not null default 'torch-fidelity/inception-v3-compat',
    fid            double precision not null,
    fid_ci_low     double precision,
    fid_ci_high    double precision,
    is_mean        double precision not null,
    is_ci_low      double precision,
    is_ci_high     double precision,
    real_vs_real_fid double precision,
    created_at     timestamptz not null default now()
);

-- samples: hash + tiny thumbnail ONLY ------------------------------------------------
create table if not exists samples (
    sample_id      text primary key,            -- stable: sha256(watermark_id | image_sha256)[:16]
    run_id         bigint not null references runs (id) on delete cascade,
    model_kind     text   not null check (model_kind in ('vae', 'ddpm')),
    params         jsonb  not null,             -- seed / z / timesteps: what reproduces it
    image_sha256   text   not null,
    watermark_id   text   not null,
    thumb_png_b64  text   not null check (length(thumb_png_b64) < 2000),
    created_at     timestamptz not null default now()
);

create table if not exists provenance_manifests (
    sample_id  text primary key references samples (sample_id) on delete cascade,
    manifest   jsonb not null,                  -- {claim, signature, alg, key_id, public_key}
    signature  text  not null,
    key_id     text  not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_samples_run_id       on samples (run_id);
create index if not exists idx_samples_watermark_id on samples (watermark_id);
create index if not exists idx_samples_sha256       on samples (image_sha256);
create index if not exists idx_evaluations_run_id   on evaluations (run_id);

-- RLS: the Streamlit app reads these with the ANON key; all writes are service-role.
alter table evaluations          enable row level security;
alter table samples              enable row level security;
alter table provenance_manifests enable row level security;

drop policy if exists "anon can read evaluations" on evaluations;
create policy "anon can read evaluations" on evaluations for select to anon using (true);
drop policy if exists "anon can read samples" on samples;
create policy "anon can read samples" on samples for select to anon using (true);
drop policy if exists "anon can read manifests" on provenance_manifests;
create policy "anon can read manifests" on provenance_manifests for select to anon using (true);
