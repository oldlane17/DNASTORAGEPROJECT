CREATE TABLE IF NOT EXISTS job_types (
  job_type TEXT PRIMARY KEY,
  quorum INTEGER NOT NULL,
  claim_ttl_seconds INTEGER NOT NULL,
  min_seconds INTEGER NOT NULL,
  config_json TEXT NOT NULL          -- full job.json (schema, invariants, tolerance)
);

CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY,
  job_type TEXT NOT NULL REFERENCES job_types(job_type),
  params_json TEXT NOT NULL,
  code_ref TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'open', -- open | done | disputed | accepted_uncommitted
  final_json TEXT,                     -- only while accepted_uncommitted
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, priority DESC, job_id);

CREATE TABLE IF NOT EXISTS claims (
  claim_token TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES jobs(job_id),
  volunteer_id TEXT NOT NULL,
  name TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  claimed_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  submitted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_claims_job ON claims(job_id);
CREATE INDEX IF NOT EXISTS idx_claims_ip ON claims(ip_hash, claimed_at);
CREATE INDEX IF NOT EXISTS idx_claims_vol ON claims(volunteer_id);

CREATE TABLE IF NOT EXISTS submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL REFERENCES jobs(job_id),
  claim_token TEXT NOT NULL,
  volunteer_id TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  name TEXT NOT NULL,
  result_json TEXT NOT NULL,
  valid INTEGER NOT NULL,              -- 1 passed gate 2, 0 rejected
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sub_job ON submissions(job_id);
CREATE INDEX IF NOT EXISTS idx_sub_vol ON submissions(volunteer_id);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  fetched_at INTEGER NOT NULL
);
