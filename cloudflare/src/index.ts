export interface Env {
  DB: D1Database;
  GITHUB_OWNER: string;
  CODE_REPO: string;
  RESULTS_REPO: string;
  BRANCH: string;
  SCRIPT_PATH: string;
  GITHUB_TOKEN: string;
  IP_SALT: string;
  // Optional overrides for local testing (unset in production)
  GITHUB_API_BASE?: string;
  RAW_GITHUB_BASE?: string;
}

// Rate limits (D1-based)
const MAX_CLAIMS_PER_IP_PER_HOUR = 90;
const MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_LOW = 360;   // >= 1 quorum-validated job, 0 rejections
const MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_MID = 900;   // >= 10 quorum-validated jobs, 0 rejections
const MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_HIGH = 1800; // >= 50 quorum-validated jobs, 0 rejections
const MAX_ACTIVE_CLAIMS_PER_VOLUNTEER = 3;
const MAX_DISTINCT_VOLUNTEERS_PER_IP_PER_DAY = 10;
const RATE_LIMIT_RETRY_AFTER_SECONDS = 300;

function effectiveMaxClaimsPerIpPerHour(validatedCnt: number, rejectedCnt: number): number {
  if (rejectedCnt > 0 || validatedCnt <= 0) {
    return MAX_CLAIMS_PER_IP_PER_HOUR;
  }
  if (validatedCnt >= 50) return MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_HIGH;
  if (validatedCnt >= 10) return MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_MID;
  return MAX_CLAIMS_PER_IP_PER_HOUR_TRUSTED_LOW;
}

// Validation & payload limits
const SCRIPT_HASH_TTL_SECONDS = 600; // 10 minutes
const MAX_SUBMIT_BODY_BYTES = 256 * 1024; // 256 KB
const GITHUB_RETRY_DELAYS_MS = [300, 900, 2000];
const MAX_UNCOMMITTED_RETRIES_PER_SUBMIT = 2;

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const HEX64_RE = /^[0-9a-f]{64}$/i;

interface SchemaFieldRule {
  type: "number" | "integer" | "boolean" | "string" | "array";
  min?: number;
  max?: number;
  items?: "number" | "integer" | "boolean" | "string";
  max_length?: number;
}

interface InvariantRule {
  kind: "sum_equals" | "length_equals_param" | "monotonic_non_decreasing";
  fields?: string[];
  value?: number;
  tolerance?: number;
  field?: string;
  param?: string;
}

interface JobConfig {
  job_type: string;
  quorum: 1 | 2;
  claim_ttl_seconds: number;
  min_seconds: number;
  compare_fields?: string[];
  tolerance?: number;
  output_schema?: Record<string, SchemaFieldRule>;
  invariants?: InvariantRule[];
  max_result_bytes?: number;
}

interface SubmissionRow {
  id: number;
  volunteer_id: string;
  ip_hash: string;
  name: string;
  result_json: string;
}

function jsonResponse(body: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...extraHeaders,
  };
  return new Response(JSON.stringify(body), { status, headers });
}

function nowSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

async function sha256Hex(input: string | ArrayBuffer): Promise<string> {
  const data = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function randomHex32(): string {
  const bytes = new Uint8Array(32);
  crypto.getRandomValues(bytes);
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function utf8ToBase64(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function getClientIp(request: Request): string {
  return (
    request.headers.get("CF-Connecting-IP") ||
    request.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ||
    "127.0.0.1"
  );
}

async function getIpHash(request: Request, env: Env): Promise<string> {
  const ip = getClientIp(request);
  return sha256Hex(ip + (env.IP_SALT ?? ""));
}

function sanitizeName(raw: unknown): string {
  if (typeof raw !== "string") return "anonymous";
  const lower = raw.toLowerCase();
  if (lower.includes("http") || lower.includes("www") || raw.includes("@")) {
    return "anonymous";
  }
  const cleaned = raw
    .replace(/[^\p{L}0-9 ._-]/gu, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 30)
    .trim();
  if (!cleaned) return "anonymous";
  const cleanedLower = cleaned.toLowerCase();
  if (cleanedLower.includes("http") || cleanedLower.includes("www")) {
    return "anonymous";
  }
  return cleaned;
}

// This is a version check, not security: an attacker can fake the hash.
// Real protection is 6.2 (per-submission checks) and 6.3 (quorum).
async function getExpectedScriptHash(env: Env, now: number): Promise<string> {
  const cached = await env.DB.prepare("SELECT value, fetched_at FROM meta WHERE key = 'script_hash'").first<{
    value: string;
    fetched_at: number;
  }>();

  if (cached && now - cached.fetched_at <= SCRIPT_HASH_TTL_SECONDS && HEX64_RE.test(cached.value)) {
    return cached.value.toLowerCase();
  }

  const rawBase = (env.RAW_GITHUB_BASE || "https://raw.githubusercontent.com").replace(/\/+$/, "");
  const scriptUrl = `${rawBase}/${env.GITHUB_OWNER}/${env.CODE_REPO}/${env.BRANCH}/${env.SCRIPT_PATH}`;
  const resp = await fetch(scriptUrl);
  if (!resp.ok) {
    if (cached && HEX64_RE.test(cached.value)) {
      return cached.value.toLowerCase();
    }
    throw new Error(`Failed to fetch script for hash check: HTTP ${resp.status}`);
  }

  const bytes = await resp.arrayBuffer();
  const hash = await sha256Hex(bytes);

  await env.DB.prepare(
    "INSERT INTO meta (key, value, fetched_at) VALUES ('script_hash', ?, ?) " +
      "ON CONFLICT(key) DO UPDATE SET value = excluded.value, fetched_at = excluded.fetched_at",
  )
    .bind(hash, now)
    .run();

  return hash;
}

function checkNoNanInf(val: unknown): boolean {
  if (typeof val === "number") {
    return Number.isFinite(val);
  }
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i++) {
      if (!checkNoNanInf(val[i])) return false;
    }
    return true;
  }
  if (isPlainObject(val)) {
    for (const v of Object.values(val)) {
      if (!checkNoNanInf(v)) return false;
    }
    return true;
  }
  return true;
}

function checkScalar(
  val: unknown,
  type: string,
  min?: number,
  max?: number,
): boolean {
  if (type === "number") {
    if (typeof val !== "number" || !Number.isFinite(val)) return false;
  } else if (type === "integer") {
    if (typeof val !== "number" || !Number.isInteger(val)) return false;
  } else if (type === "boolean") {
    if (typeof val !== "boolean") return false;
  } else if (type === "string") {
    if (typeof val !== "string") return false;
  } else {
    return false;
  }

  if ((type === "number" || type === "integer") && typeof val === "number") {
    if (min !== undefined && val < min) return false;
    if (max !== undefined && val > max) return false;
  }
  return true;
}

function validateResultAgainstConfig(
  result: Record<string, unknown>,
  params: Record<string, unknown>,
  config: JobConfig,
): string | null {
  if (!checkNoNanInf(result)) {
    return "nan_or_inf";
  }

  const serializedBytes = new TextEncoder().encode(JSON.stringify(result)).length;
  const maxBytes = config.max_result_bytes ?? MAX_SUBMIT_BODY_BYTES;
  if (serializedBytes > maxBytes) {
    return "result_too_large";
  }

  const schema = config.output_schema ?? {};
  for (const [field, rule] of Object.entries(schema)) {
    if (!(field in result)) {
      return `missing_field:${field}`;
    }
    const val = result[field];
    if (rule.type === "array") {
      if (!Array.isArray(val)) {
        return `invalid_type:${field}`;
      }
      if (rule.max_length !== undefined && val.length > rule.max_length) {
        return `array_too_long:${field}`;
      }
      const itemType = rule.items ?? "number";
      for (let i = 0; i < val.length; i++) {
        if (!checkScalar(val[i], itemType, rule.min, rule.max)) {
          return `invalid_item:${field}`;
        }
      }
    } else {
      if (!checkScalar(val, rule.type, rule.min, rule.max)) {
        return `invalid_field:${field}`;
      }
    }
  }

  const defaultTol = config.tolerance ?? 1e-6;
  for (const inv of config.invariants ?? []) {
    if (inv.kind === "sum_equals") {
      if (!inv.fields || inv.value === undefined) return "invalid_invariant_config";
      const tol = inv.tolerance ?? defaultTol;
      let sum = 0;
      for (const f of inv.fields) {
        const v = result[f];
        if (typeof v !== "number" || !Number.isFinite(v)) {
          return `invariant_sum_equals:${f}`;
        }
        sum += v;
      }
      if (Math.abs(sum - inv.value) > tol) {
        return "invariant_sum_equals";
      }
    } else if (inv.kind === "length_equals_param") {
      if (!inv.field || !inv.param) return "invalid_invariant_config";
      const arr = result[inv.field];
      const expected = Number(params[inv.param]);
      if (!Array.isArray(arr) || !Number.isInteger(expected) || arr.length !== expected) {
        return `invariant_length_equals_param:${inv.field}`;
      }
    } else if (inv.kind === "monotonic_non_decreasing") {
      if (!inv.field) return "invalid_invariant_config";
      const arr = result[inv.field];
      if (!Array.isArray(arr)) {
        return `invariant_monotonic:${inv.field}`;
      }
      for (let i = 0; i < arr.length; i++) {
        if (typeof arr[i] !== "number" || !Number.isFinite(arr[i])) {
          return `invariant_monotonic:${inv.field}`;
        }
        if (i > 0 && (arr[i] as number) < (arr[i - 1] as number)) {
          return `invariant_monotonic:${inv.field}`;
        }
      }
    } else {
      return "unsupported_invariant";
    }
  }

  return null;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!deepEqual(a[i], b[i])) return false;
    }
    return true;
  }
  if (isPlainObject(a) && isPlainObject(b)) {
    const keysA = Object.keys(a);
    const keysB = Object.keys(b);
    if (keysA.length !== keysB.length) return false;
    for (const k of keysA) {
      if (!Object.prototype.hasOwnProperty.call(b, k) || !deepEqual(a[k], b[k])) {
        return false;
      }
    }
    return true;
  }
  return false;
}

function resultsAgree(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
  compareFields: string[],
  tolerance: number,
): boolean {
  const fields = compareFields.length > 0 ? compareFields : Array.from(new Set([...Object.keys(a), ...Object.keys(b)]));
  for (const f of fields) {
    const va = a[f];
    const vb = b[f];
    if (typeof va === "number" && typeof vb === "number") {
      if (Math.abs(va - vb) > tolerance) return false;
    } else if (!deepEqual(va, vb)) {
      return false;
    }
  }
  return true;
}

async function commitResultToGitHub(
  env: Env,
  jobType: string,
  jobId: string,
  finalJson: string,
): Promise<{ ok: boolean; status: number }> {
  const apiBase = (env.GITHUB_API_BASE || "https://api.github.com").replace(/\/+$/, "");
  const url = `${apiBase}/repos/${env.GITHUB_OWNER}/${env.RESULTS_REPO}/contents/results/${jobType}/${jobId}.json`;
  const headers = {
    Authorization: `Bearer ${env.GITHUB_TOKEN}`,
    Accept: "application/vnd.github+json",
    "Content-Type": "application/json",
    "User-Agent": "volunteer-compute-worker",
    "X-GitHub-Api-Version": "2022-11-28",
  };
  let existingSha: string | undefined;
  let lastStatus = 0;

  for (let attempt = 0; attempt <= GITHUB_RETRY_DELAYS_MS.length; attempt++) {
    try {
      const bodyObj: Record<string, string> = {
        message: `Accept result for ${jobId}`,
        content: utf8ToBase64(finalJson),
      };
      if (existingSha) {
        bodyObj.sha = existingSha;
      }
      const resp = await fetch(url, {
        method: "PUT",
        headers,
        body: JSON.stringify(bodyObj),
      });
      lastStatus = resp.status;

      if (resp.ok) {
        return { ok: true, status: resp.status };
      }

      // If the file already exists on GitHub (e.g. after a D1 re-seed), fetch its SHA and retry
      if (resp.status === 422 && !existingSha) {
        const getResp = await fetch(url, { method: "GET", headers });
        if (getResp.ok) {
          const meta = (await getResp.json()) as { sha?: string };
          if (typeof meta.sha === "string" && meta.sha) {
            existingSha = meta.sha;
            continue;
          }
        }
      }

      const retryable = resp.status === 409 || resp.status >= 500;
      if (!retryable || attempt === GITHUB_RETRY_DELAYS_MS.length) {
        return { ok: false, status: resp.status };
      }
    } catch {
      if (attempt === GITHUB_RETRY_DELAYS_MS.length) {
        return { ok: false, status: lastStatus };
      }
    }
    await sleep(GITHUB_RETRY_DELAYS_MS[attempt]);
  }
  return { ok: false, status: lastStatus };
}

async function flushUncommittedJobs(
  env: Env,
  limit = 15,
): Promise<{ committed: number; remaining: number; last_error_status?: number }> {
  const rows = await env.DB.prepare(
    "SELECT job_id, job_type, final_json FROM jobs WHERE status = 'accepted_uncommitted' AND final_json IS NOT NULL LIMIT ?",
  )
    .bind(limit)
    .all<{ job_id: string; job_type: string; final_json: string }>();

  let committed = 0;
  let lastErr: number | undefined;
  for (const row of rows.results ?? []) {
    const res = await commitResultToGitHub(env, row.job_type, row.job_id, row.final_json);
    if (res.ok) {
      await env.DB.prepare("UPDATE jobs SET status = 'done', final_json = NULL WHERE job_id = ?")
        .bind(row.job_id)
        .run();
      committed += 1;
    } else {
      lastErr = res.status;
    }
  }
  const remRow = await env.DB.prepare(
    "SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'accepted_uncommitted'",
  ).first<{ cnt: number }>();
  return lastErr !== undefined
    ? { committed, remaining: remRow?.cnt ?? 0, last_error_status: lastErr }
    : { committed, remaining: remRow?.cnt ?? 0 };
}

async function retryUncommittedJobs(env: Env): Promise<void> {
  await flushUncommittedJobs(env, MAX_UNCOMMITTED_RETRIES_PER_SUBMIT);
}

async function readStats(env: Env) {
  const now = nowSeconds();
  const [totalRow, doneRow, openRow, uncommittedRow, computeRow, activeComputeRow] = await Promise.all([
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs").first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'done'").first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'open'").first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'accepted_uncommitted'").first<{
      cnt: number;
    }>(),
    env.DB.prepare("SELECT value FROM meta WHERE key = 'total_compute_seconds'").first<{ value: string }>(),
    env.DB.prepare(
      "SELECT COALESCE(SUM(MAX(0, ? - claimed_at)), 0) AS active_sec FROM claims WHERE submitted = 0 AND expires_at > ?",
    )
      .bind(now, now)
      .first<{ active_sec: number }>(),
  ]);

  const submittedComputeSeconds = Math.max(0, Number.parseInt(computeRow?.value ?? "0", 10) || 0);
  const activeComputeSeconds = Math.max(0, Number(activeComputeRow?.active_sec ?? 0) || 0);
  const totalComputeSeconds = submittedComputeSeconds + activeComputeSeconds;
  return {
    jobs_total: totalRow?.cnt ?? 0,
    jobs_done: doneRow?.cnt ?? 0,
    jobs_open: openRow?.cnt ?? 0,
    jobs_uncommitted: uncommittedRow?.cnt ?? 0,
    submitted_compute_seconds: submittedComputeSeconds,
    active_compute_seconds: activeComputeSeconds,
    total_compute_seconds: totalComputeSeconds,
    total_compute_hours: Math.round((totalComputeSeconds / 3600) * 100) / 100,
  };
}

interface JobTypeSummary {
  job_type: string;
  description: string;
  quorum: number;
  jobs_total: number;
  jobs_done: number;
  jobs_open: number;
  jobs_disputed: number;
}

async function readJobTypesSummary(env: Env): Promise<JobTypeSummary[]> {
  const res = await env.DB.prepare(
    `SELECT
       jt.job_type,
       jt.quorum,
       jt.config_json,
       COUNT(j.job_id) AS jobs_total,
       COALESCE(SUM(CASE WHEN j.status = 'done' THEN 1 ELSE 0 END), 0) AS jobs_done,
       COALESCE(SUM(CASE WHEN j.status IN ('open', 'accepted_uncommitted') THEN 1 ELSE 0 END), 0) AS jobs_open,
       COALESCE(SUM(CASE WHEN j.status = 'disputed' THEN 1 ELSE 0 END), 0) AS jobs_disputed,
       COALESCE(MAX(j.priority), 0) AS max_priority
     FROM job_types jt
     LEFT JOIN jobs j ON j.job_type = jt.job_type
     GROUP BY jt.job_type
     ORDER BY max_priority DESC, jt.job_type ASC`,
  ).all<{
    job_type: string;
    quorum: number;
    config_json: string;
    jobs_total: number;
    jobs_done: number;
    jobs_open: number;
    jobs_disputed: number;
  }>();

  return (res.results ?? []).map((row) => {
    let description = "";
    try {
      const cfg = JSON.parse(row.config_json) as { description?: unknown };
      if (typeof cfg.description === "string") {
        description = cfg.description;
      }
    } catch {
      // Ignore malformed config_json in summary view
    }
    return {
      job_type: row.job_type,
      description,
      quorum: Number(row.quorum) || 1,
      jobs_total: Number(row.jobs_total) || 0,
      jobs_done: Number(row.jobs_done) || 0,
      jobs_open: Number(row.jobs_open) || 0,
      jobs_disputed: Number(row.jobs_disputed) || 0,
    };
  });
}

async function handleStats(env: Env): Promise<Response> {
  const [stats, jobTypes] = await Promise.all([readStats(env), readJobTypesSummary(env)]);
  return jsonResponse(
    {
      ...stats,
      job_types: jobTypes,
    },
    200,
    { "Cache-Control": "public, max-age=60" },
  );
}

async function handleJobs(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  const jobTypeFilter = url.searchParams.get("job_type")?.trim() || null;
  const statusFilter = url.searchParams.get("status")?.trim() || null;
  const rawLimit = Number.parseInt(url.searchParams.get("limit") ?? "100", 10);
  const limit = Number.isFinite(rawLimit) ? Math.min(500, Math.max(1, rawLimit)) : 100;

  const conditions: string[] = [];
  const binds: Array<string | number> = [];
  if (jobTypeFilter) {
    conditions.push("job_type = ?");
    binds.push(jobTypeFilter);
  }
  if (statusFilter) {
    conditions.push("status = ?");
    binds.push(statusFilter);
  }
  const whereClause = conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";

  const [jobTypes, countRow, jobsRes] = await Promise.all([
    readJobTypesSummary(env),
    env.DB.prepare(`SELECT COUNT(*) AS cnt FROM jobs ${whereClause}`)
      .bind(...binds)
      .first<{ cnt: number }>(),
    env.DB.prepare(
      `SELECT job_id, job_type, status, priority, created_at
       FROM jobs ${whereClause}
       ORDER BY priority DESC, job_id ASC
       LIMIT ?`,
    )
      .bind(...binds, limit)
      .all<{
        job_id: string;
        job_type: string;
        status: string;
        priority: number;
        created_at: number;
      }>(),
  ]);

  return jsonResponse(
    {
      total_matching: Number(countRow?.cnt ?? 0),
      limit,
      job_types: jobTypes,
      jobs: jobsRes.results ?? [],
    },
    200,
    { "Cache-Control": "public, max-age=60" },
  );
}

async function handleStatsBadge(env: Env): Promise<Response> {
  const stats = await readStats(env);
  const hours = (stats.total_compute_seconds / 3600).toFixed(2);
  return jsonResponse(
    {
      schemaVersion: 1,
      label: "compute run",
      message: `${hours} hrs (${stats.jobs_done}/${stats.jobs_total} jobs)`,
      color: "blue",
    },
    200,
    { "Cache-Control": "public, max-age=60" },
  );
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const DNA_FAVICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#02133e"/>
  <g fill="none" stroke-linecap="round">
    <!-- Base-pair rungs -->
    <line x1="22" y1="14" x2="42" y2="14" stroke="#a0a0ff" stroke-width="2.5" opacity="0.75"/>
    <line x1="23" y1="28" x2="41" y2="28" stroke="#a0a0ff" stroke-width="2.5" opacity="0.75"/>
    <line x1="23" y1="36" x2="41" y2="36" stroke="#a0a0ff" stroke-width="2.5" opacity="0.75"/>
    <line x1="22" y1="50" x2="42" y2="50" stroke="#a0a0ff" stroke-width="2.5" opacity="0.75"/>
    <!-- Back strands (top-left to bottom-right) -->
    <path d="M20 10 C20 21, 44 21, 44 32" stroke="#a0a0ff" stroke-width="4"/>
    <path d="M20 32 C20 43, 44 43, 44 54" stroke="#d8d8ff" stroke-width="4"/>
    <!-- Front strands (top-right to bottom-left, right-handed helix) with underpass gap -->
    <path d="M44 10 C44 21, 20 21, 20 32" stroke="#02133e" stroke-width="7.5"/>
    <path d="M44 10 C44 21, 20 21, 20 32" stroke="#d8d8ff" stroke-width="4"/>
    <path d="M44 32 C44 43, 20 43, 20 54" stroke="#02133e" stroke-width="7.5"/>
    <path d="M44 32 C44 43, 20 43, 20 54" stroke="#a0a0ff" stroke-width="4"/>
  </g>
</svg>`;

function handleFavicon(): Response {
  return new Response(DNA_FAVICON_SVG, {
    status: 200,
    headers: {
      "Content-Type": "image/svg+xml; charset=utf-8",
      "Cache-Control": "public, max-age=86400",
    },
  });
}

function getRepoUrls(env: Env) {
  const owner = escapeHtml(env.GITHUB_OWNER);
  const codeRepo = escapeHtml(env.CODE_REPO);
  const resultsRepo = escapeHtml(env.RESULTS_REPO);
  const branch = escapeHtml(env.BRANCH || "main");
  return {
    owner,
    codeRepo,
    resultsRepo,
    branch,
    repoUrl: `https://github.com/${owner}/${codeRepo}`,
    resultsUrl: `https://github.com/${owner}/${resultsRepo}`,
    colabUrl: `https://colab.research.google.com/github/${owner}/${codeRepo}/blob/${branch}/colab_runner.ipynb`,
  };
}

function renderPageShell(
  env: Env,
  activePath: "/" | "/about",
  pageTitle: string,
  contentHtml: string,
): Response {
  const { codeRepo, repoUrl, resultsUrl, colabUrl } = getRepoUrls(env);
  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${escapeHtml(pageTitle)} — ${codeRepo}</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg">
  <style>
    :root {
      --navy: #02133e;
      --navy-mid: #0a225c;
      --accent: #a0a0ff;
      --accent-soft: #eef0ff;
      --bg: #f5f7fb;
      --surface: #ffffff;
      --border: #dce2ee;
      --text: #0f172a;
      --muted: #475569;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    header {
      background: var(--navy);
      color: #fff;
      border-bottom: 3px solid var(--accent);
    }
    .nav-wrap {
      max-width: 960px;
      margin: 0 auto;
      padding: 0.9rem 1.25rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      color: #fff;
      text-decoration: none;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .brand img { width: 30px; height: 30px; border-radius: 7px; }
    nav { display: flex; align-items: center; gap: 1.15rem; flex-wrap: wrap; font-size: 0.94rem; }
    nav a {
      color: #cbd5e1;
      text-decoration: none;
      font-weight: 500;
      padding-bottom: 2px;
      border-bottom: 2px solid transparent;
    }
    nav a:hover, nav a.active { color: #fff; border-bottom-color: var(--accent); }
    main { max-width: 960px; margin: 2rem auto 3.5rem; padding: 0 1.25rem; }
    .hero {
      background: linear-gradient(135deg, var(--navy) 0%, var(--navy-mid) 100%);
      color: #fff;
      border-radius: 12px;
      padding: 2rem 2rem 1.85rem;
      margin-bottom: 1.5rem;
      border: 1px solid rgba(160, 160, 255, 0.25);
    }
    .hero h1 { margin: 0 0 0.45rem; font-size: 1.75rem; line-height: 1.25; }
    .hero p { margin: 0 0 1.3rem; color: #dbe4ff; max-width: 680px; }
    .actions { display: flex; flex-wrap: wrap; gap: 0.7rem; }
    .btn {
      display: inline-block;
      padding: 0.6rem 1.05rem;
      border-radius: 6px;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.92rem;
    }
    .btn-accent { background: var(--accent); color: var(--navy); }
    .btn-light { background: rgba(255,255,255,0.12); color: #fff; border: 1px solid rgba(160,160,255,0.45); }
    .btn-dark { background: var(--navy); color: #fff; }
    .btn-outline { background: #fff; color: var(--navy); border: 1px solid var(--border); }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
    }
    .panel h2 { margin: 0 0 1rem; font-size: 1.18rem; color: var(--navy); }
    .infographic {
      display: grid;
      grid-template-columns: 180px 1fr;
      gap: 1.75rem;
      align-items: center;
    }
    @media (max-width: 640px) { .infographic { grid-template-columns: 1fr; text-align: center; } }
    .donut-wrap { display: flex; justify-content: center; }
    .bar-track {
      width: 100%;
      height: 14px;
      background: var(--accent-soft);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
      margin-bottom: 1rem;
    }
    .bar-fill { height: 100%; background: var(--navy); }
    .legend {
      display: flex;
      gap: 1.25rem;
      flex-wrap: wrap;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 1.1rem;
    }
    .dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 0.4rem;
      vertical-align: middle;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 0.75rem;
    }
    .metric {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.8rem 0.95rem;
      background: #fafbfe;
    }
    .metric .val {
      font-size: 1.45rem;
      font-weight: 700;
      color: var(--navy);
      font-variant-numeric: tabular-nums;
    }
    .metric .lbl { font-size: 0.82rem; color: var(--muted); }
    .table-wrap { overflow-x: auto; }
    table.jobs-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }
    table.jobs-table th, table.jobs-table td {
      text-align: left;
      padding: 0.7rem 0.65rem;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }
    table.jobs-table th {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      background: #fafbfe;
    }
    table.jobs-table tr:last-child td { border-bottom: none; }
    .job-desc { display: block; font-size: 0.82rem; color: var(--muted); margin-top: 0.15rem; }
    .mini-track {
      width: 110px;
      height: 8px;
      background: var(--accent-soft);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
      display: inline-block;
      vertical-align: middle;
      margin-right: 0.45rem;
    }
    .mini-fill { height: 100%; background: var(--navy); }
    .badge-pill {
      display: inline-block;
      font-size: 0.76rem;
      font-weight: 600;
      padding: 0.12rem 0.48rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--navy);
    }
    .empty-state {
      margin: 0;
      padding: 1rem 1.1rem;
      border: 1px dashed var(--border);
      border-radius: 8px;
      background: #fafbfe;
      color: var(--muted);
      font-size: 0.92rem;
    }
    .steps {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
    }
    .step {
      border: 1px solid var(--border);
      border-left: 4px solid var(--navy);
      padding: 1rem 1.1rem;
      background: #fafbfe;
    }
    .step .num {
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      color: var(--navy);
      background: var(--accent-soft);
      display: inline-block;
      padding: 0.15rem 0.45rem;
      border-radius: 4px;
      margin-bottom: 0.45rem;
    }
    .step h3 { margin: 0 0 0.35rem; font-size: 1rem; color: var(--navy); }
    .step p { margin: 0; font-size: 0.9rem; color: var(--muted); }
    code {
      background: var(--accent-soft);
      color: var(--navy);
      padding: 0.15rem 0.35rem;
      border-radius: 4px;
      font-size: 0.9em;
    }
    pre {
      background: var(--navy);
      color: #e2e8f0;
      padding: 0.95rem 1.1rem;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.88rem;
    }
    footer {
      max-width: 960px;
      margin: 0 auto 2.5rem;
      padding: 0 1.25rem;
      font-size: 0.85rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.75rem;
    }
    footer a { color: var(--navy); }
  </style>
</head>
<body>
  <header>
    <div class="nav-wrap">
      <a class="brand" href="/">
        <img src="/favicon.svg" alt="DNA double helix icon">
        <span>DNA Storage Compute</span>
      </a>
      <nav>
        <a href="/" class="${activePath === "/" ? "active" : ""}">Overview</a>
        <a href="/about" class="${activePath === "/about" ? "active" : ""}">Methodology</a>
        <a href="${colabUrl}" target="_blank" rel="noopener">Colab Runner</a>
        <a href="${repoUrl}" target="_blank" rel="noopener">GitHub</a>
        <a href="${resultsUrl}" target="_blank" rel="noopener">Results</a>
      </nav>
    </div>
  </header>
  <main>
    ${contentHtml}
  </main>
  <footer>
    <span>Coordinator: <strong>${codeRepo}</strong></span>
    <span>Endpoints: <a href="/stats">/stats (JSON)</a> · <a href="/jobs">/jobs (JSON)</a> · <a href="/badge.json">/badge.json</a></span>
  </footer>
</body>
</html>`;

  return new Response(html, {
    status: 200,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "public, max-age=60",
    },
  });
}

async function handleHomePage(env: Env): Promise<Response> {
  const [stats, jobTypes] = await Promise.all([readStats(env), readJobTypesSummary(env)]);
  const hours = (stats.total_compute_seconds / 3600).toFixed(2);
  const { repoUrl, resultsUrl, colabUrl } = getRepoUrls(env);

  const total = stats.jobs_total;
  const done = stats.jobs_done;
  const remaining = stats.jobs_open;
  const pct = total > 0 ? Math.min(100, Math.max(0, (done / total) * 100)) : 0;
  const pctLabel = pct.toFixed(1);
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - pct / 100);

  const jobsListHtml =
    jobTypes.length === 0
      ? `<p class="empty-state">No job batches have been seeded into D1 yet. Add job folders under <code>jobs/&lt;job_type&gt;/</code> and run <code>python tools/seed_jobs.py &lt;job_type&gt;</code>.</p>`
      : `<div class="table-wrap">
          <table class="jobs-table">
            <thead>
              <tr>
                <th>Job Type</th>
                <th>Quorum</th>
                <th>Progress</th>
                <th>Done / Total</th>
                <th>Open</th>
              </tr>
            </thead>
            <tbody>
              ${jobTypes
                .map((jt) => {
                  const jtPct = jt.jobs_total > 0 ? Math.min(100, Math.max(0, (jt.jobs_done / jt.jobs_total) * 100)) : 0;
                  const descHtml = jt.description ? `<span class="job-desc">${escapeHtml(jt.description)}</span>` : "";
                  const disputedHtml = jt.jobs_disputed > 0 ? ` <span class="badge-pill">${jt.jobs_disputed} disputed</span>` : "";
                  return `<tr>
                    <td><code>${escapeHtml(jt.job_type)}</code>${descHtml}</td>
                    <td><span class="badge-pill">quorum ${jt.quorum}</span></td>
                    <td>
                      <span class="mini-track" aria-hidden="true"><span class="mini-fill" style="display:block;width:${jtPct.toFixed(1)}%"></span></span>
                      <span>${jtPct.toFixed(1)}%</span>
                    </td>
                    <td>${jt.jobs_done} / ${jt.jobs_total}${disputedHtml}</td>
                    <td>${jt.jobs_open}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>`;

  const content = `
    <section class="hero">
      <h1>DNA Storage Volunteer Compute</h1>
      <p>
        Distributed research compute for deterministic DNA data storage simulations and parameter sweeps,
        developed for a lecture project. Spare CPU cycles or Google Colab runtime can be contributed,
        and each completed task is independently verified and archived openly.
      </p>
      <div class="actions">
        <a class="btn btn-accent" href="${colabUrl}" target="_blank" rel="noopener">Run in Google Colab</a>
        <a class="btn btn-light" href="/about">Methodology</a>
        <a class="btn btn-light" href="${repoUrl}" target="_blank" rel="noopener">GitHub Repository</a>
      </div>
    </section>

    <section class="panel">
      <h2>Sweep Progress &amp; Compute Infographic</h2>
      <div class="infographic">
        <div class="donut-wrap">
          <svg width="152" height="152" viewBox="0 0 152 152" role="img" aria-label="${pctLabel}% of jobs completed">
            <circle cx="76" cy="76" r="${radius}" fill="none" stroke="#a0a0ff" stroke-opacity="0.35" stroke-width="16"/>
            <circle cx="76" cy="76" r="${radius}" fill="none" stroke="#02133e" stroke-width="16"
              stroke-linecap="round"
              stroke-dasharray="${circumference.toFixed(2)}"
              stroke-dashoffset="${dashOffset.toFixed(2)}"
              transform="rotate(-90 76 76)"/>
            <text x="76" y="72" text-anchor="middle" font-size="24" font-weight="700" fill="#02133e">${pctLabel}%</text>
            <text x="76" y="93" text-anchor="middle" font-size="12" fill="#475569">${done} / ${total} jobs</text>
          </svg>
        </div>
        <div>
          <div class="bar-track" aria-hidden="true">
            <div class="bar-fill" style="width: ${pct.toFixed(2)}%"></div>
          </div>
          <div class="legend">
            <span><span class="dot" style="background:#02133e"></span>Done (${done})</span>
            <span><span class="dot" style="background:#a0a0ff"></span>Still to do (${remaining})</span>
          </div>
          <div class="metrics">
            <div class="metric">
              <div class="val">${done}</div>
              <div class="lbl">Jobs completed</div>
            </div>
            <div class="metric">
              <div class="val">${remaining}</div>
              <div class="lbl">Jobs still to do</div>
            </div>
            <div class="metric">
              <div class="val">${hours} hrs</div>
              <div class="lbl">Total compute run</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section class="panel">
      <h2>Jobs So Far (${jobTypes.length})</h2>
      ${jobsListHtml}
    </section>

    <section class="panel">
      <h2>How Contributions Work</h2>
      <div class="steps">
        <div class="step">
          <div class="num">STEP 01</div>
          <h3>Claim a Parameter Set</h3>
          <p><code>worker.py</code> requests one open job and receives a pinned Git commit reference (<code>code_ref</code>) and short-lived token.</p>
        </div>
        <div class="step">
          <div class="num">STEP 02</div>
          <h3>Compute Deterministically</h3>
          <p>The worker runs only the pinned <code>compute.py</code> for that job locally or in Colab, with zero arbitrary server eval.</p>
        </div>
        <div class="step">
          <div class="num">STEP 03</div>
          <h3>Verify &amp; Archive</h3>
          <p>Submissions pass runtime, schema, and invariant checks. Quorum-2 consensus commits verified JSON to <a href="${resultsUrl}" target="_blank" rel="noopener">GitHub</a>.</p>
        </div>
      </div>
    </section>
  `;

  return renderPageShell(env, "/", "Overview", content);
}

async function handleAboutPage(env: Env): Promise<Response> {
  const { repoUrl, resultsUrl, colabUrl } = getRepoUrls(env);
  const content = `
    <section class="hero">
      <h1>Methodology &amp; Scope</h1>
      <p>
        How large DNA storage simulation sweeps are partitioned into small, verifiable tasks for distributed execution in this lecture project.
      </p>
      <div class="actions">
        <a class="btn btn-accent" href="${colabUrl}" target="_blank" rel="noopener">Run in Google Colab</a>
        <a class="btn btn-light" href="/">← Back to Live Progress</a>
      </div>
    </section>

    <section class="panel">
      <h2>Research Purpose &amp; Architecture</h2>
      <p>
        Evaluating encoding schemes, error profiles, and parameter sweeps for DNA data storage requires thousands of
        independent simulation runs, exceeding what a single workstation can complete within a short timeframe. Grounded in the
        mathematical framework of <em>Coding Theory Meets Molecular Biology</em> (synchronization channels, sequence
        reconstruction, and the coded coupon collector / file-retrieval hyperbolic bound), this coordinator partitions
        each sweep into small, self-contained jobs, prioritizing individual vs. mutual vs. hybrid encoding comparisons first.
      </p>
      <div class="steps">
        <div class="step">
          <div class="num">REPRODUCIBILITY</div>
          <h3>Commit-Pinned Code</h3>
          <p>Every job records the exact Git commit SHA (<code>code_ref</code>) it was seeded with, so all volunteers run identical code.</p>
        </div>
        <div class="step">
          <div class="num">INTEGRITY</div>
          <h3>Validation &amp; Quorum</h3>
          <p>Results must clear minimum runtime, JSON schema bounds, <code>no_nan_inf</code>, invariants, and 2-of-3 volunteer consensus.</p>
        </div>
        <div class="step">
          <div class="num">PRIVACY</div>
          <h3>Minimal Data Collection</h3>
          <p>Client IPs are never stored in plain text or published; only salted SHA-256 hashes are kept in D1 for rate limiting.</p>
        </div>
      </div>
    </section>

    <section class="panel">
      <h2>Local Execution in 3 Commands</h2>
      <p>For local execution instead of Google Colab, Python 3.9+ and <code>requests</code> are sufficient:</p>
      <pre>git clone ${repoUrl}.git
cd ${escapeHtml(env.CODE_REPO)}
pip install requests &amp;&amp; python worker.py --name "YourName"</pre>
      <p>
        Display names are completely optional (default: <code>anonymous</code>). Press <code>Ctrl+C</code> anytime to stop;
        unfinished claims expire automatically so another volunteer can pick them up.
      </p>
      <div class="actions">
        <a class="btn btn-dark" href="${repoUrl}" target="_blank" rel="noopener">Explore Code on GitHub</a>
        <a class="btn btn-outline" href="${resultsUrl}" target="_blank" rel="noopener">Browse Accepted Results</a>
      </div>
    </section>
  `;

  return renderPageShell(env, "/about", "What We Do", content);
}

async function handleClaimJob(request: Request, env: Env): Promise<Response> {
  let body: Record<string, unknown>;
  try {
    const parsed = await request.json();
    if (!isPlainObject(parsed)) {
      return jsonResponse({ error: "invalid_json" }, 400);
    }
    body = parsed;
  } catch {
    return jsonResponse({ error: "invalid_json" }, 400);
  }

  // 1. Validate field formats
  const rawVolunteerId = body.volunteer_id;
  const rawScriptHash = body.script_hash;
  const rawName = body.name;

  if (typeof rawVolunteerId !== "string" || !UUID_RE.test(rawVolunteerId)) {
    return jsonResponse({ error: "invalid_volunteer_id" }, 400);
  }
  if (typeof rawScriptHash !== "string" || !HEX64_RE.test(rawScriptHash)) {
    return jsonResponse({ error: "invalid_script_hash" }, 400);
  }
  if (rawName !== undefined && rawName !== null && typeof rawName !== "string") {
    return jsonResponse({ error: "invalid_name" }, 400);
  }

  const volunteerId = rawVolunteerId.toLowerCase();
  const scriptHash = rawScriptHash.toLowerCase();
  const name = sanitizeName(rawName);
  const now = nowSeconds();
  const ipHash = await getIpHash(request, env);

  // 2. Rate limit (with trust-based IP quota scaling for volunteers with quorum-validated work)
  const [ipClaimsRow, activeVolClaimsRow, distinctVolRow, trustRow] = await Promise.all([
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM claims WHERE ip_hash = ? AND claimed_at > ?")
      .bind(ipHash, now - 3600)
      .first<{ cnt: number }>(),
    env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM claims WHERE volunteer_id = ? AND submitted = 0 AND expires_at > ?",
    )
      .bind(volunteerId, now)
      .first<{ cnt: number }>(),
    env.DB.prepare(
      "SELECT COUNT(DISTINCT volunteer_id) AS cnt FROM claims WHERE ip_hash = ? AND claimed_at > ? AND volunteer_id != ?",
    )
      .bind(ipHash, now - 86400, volunteerId)
      .first<{ cnt: number }>(),
    env.DB.prepare(
      `SELECT
         SUM(CASE WHEN s.valid = 1 AND j.status = 'done' THEN 1 ELSE 0 END) AS validated_cnt,
         SUM(CASE WHEN s.valid = 0 THEN 1 ELSE 0 END) AS rejected_cnt
       FROM submissions s
       JOIN jobs j ON j.job_id = s.job_id
       WHERE s.volunteer_id = ?`,
    )
      .bind(volunteerId)
      .first<{ validated_cnt: number | null; rejected_cnt: number | null }>(),
  ]);

  const maxClaimsPerIp = effectiveMaxClaimsPerIpPerHour(
    trustRow?.validated_cnt ?? 0,
    trustRow?.rejected_cnt ?? 0,
  );

  if (
    (ipClaimsRow?.cnt ?? 0) >= maxClaimsPerIp ||
    (activeVolClaimsRow?.cnt ?? 0) >= MAX_ACTIVE_CLAIMS_PER_VOLUNTEER ||
    (distinctVolRow?.cnt ?? 0) >= MAX_DISTINCT_VOLUNTEERS_PER_IP_PER_DAY
  ) {
    return jsonResponse(
      { error: "rate_limited" },
      429,
      { "Retry-After": String(RATE_LIMIT_RETRY_AFTER_SECONDS) },
    );
  }

  // 3. Gate 1 - version check
  let expectedHash: string;
  try {
    expectedHash = await getExpectedScriptHash(env, now);
  } catch {
    return jsonResponse({ error: "script_hash_unavailable" }, 502);
  }

  if (scriptHash !== expectedHash) {
    return jsonResponse({ error: "outdated" }, 426);
  }

  // 4. Pick one claimable job (lazy expiry via expires_at > now)
  const job = await env.DB.prepare(
    `SELECT
       j.job_id,
       j.job_type,
       j.params_json,
       j.code_ref,
       jt.claim_ttl_seconds
     FROM jobs j
     JOIN job_types jt ON jt.job_type = j.job_type
     WHERE j.status = 'open'
       AND (
         (SELECT COUNT(*) FROM submissions s WHERE s.job_id = j.job_id AND s.valid = 1)
         + (SELECT COUNT(*) FROM claims c WHERE c.job_id = j.job_id AND c.submitted = 0 AND c.expires_at > ?)
       ) < (
         CASE
           WHEN jt.quorum = 2
             AND (SELECT COUNT(*) FROM submissions s WHERE s.job_id = j.job_id AND s.valid = 1) >= 2
           THEN 3
           ELSE jt.quorum
         END
       )
       AND NOT EXISTS (
         SELECT 1 FROM claims c2
         WHERE c2.job_id = j.job_id
           AND (c2.volunteer_id = ? OR (c2.ip_hash = ? AND (c2.submitted = 1 OR c2.expires_at > ?)))
       )
       AND NOT EXISTS (
         SELECT 1 FROM submissions s2
         WHERE s2.job_id = j.job_id
           AND (s2.volunteer_id = ? OR s2.ip_hash = ?)
       )
     ORDER BY j.priority DESC, j.job_id ASC
     LIMIT 1`,
  )
    .bind(now, volunteerId, ipHash, now, volunteerId, ipHash)
    .first<{
      job_id: string;
      job_type: string;
      params_json: string;
      code_ref: string;
      claim_ttl_seconds: number;
    }>();

  if (!job) {
    return new Response(null, { status: 204 });
  }

  // 5. Insert claim
  const claimToken = randomHex32();
  const expiresAt = now + job.claim_ttl_seconds;

  await env.DB.prepare(
    "INSERT INTO claims (claim_token, job_id, volunteer_id, name, ip_hash, claimed_at, expires_at, submitted) " +
      "VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
  )
    .bind(claimToken, job.job_id, volunteerId, name, ipHash, now, expiresAt)
    .run();

  // 6. Return 200
  return jsonResponse({
    job_id: job.job_id,
    job_type: job.job_type,
    params: JSON.parse(job.params_json),
    claim_token: claimToken,
    expires_at: expiresAt,
    code_ref: job.code_ref,
  });
}

async function handleSubmitResult(request: Request, env: Env): Promise<Response> {
  // 1. Body <= 256 KB, field formats valid
  const contentLength = Number(request.headers.get("Content-Length") || "0");
  if (contentLength > MAX_SUBMIT_BODY_BYTES) {
    return jsonResponse({ error: "payload_too_large" }, 413);
  }

  const rawBytes = await request.arrayBuffer();
  if (rawBytes.byteLength > MAX_SUBMIT_BODY_BYTES) {
    return jsonResponse({ error: "payload_too_large" }, 413);
  }

  let body: Record<string, unknown>;
  try {
    const parsed = JSON.parse(new TextDecoder().decode(rawBytes));
    if (!isPlainObject(parsed)) {
      return jsonResponse({ error: "invalid_json" }, 400);
    }
    body = parsed;
  } catch {
    return jsonResponse({ error: "invalid_json" }, 400);
  }

  const rawVolunteerId = body.volunteer_id;
  const rawJobId = body.job_id;
  const rawClaimToken = body.claim_token;
  const rawScriptHash = body.script_hash;
  const rawResult = body.result;

  if (typeof rawVolunteerId !== "string" || !UUID_RE.test(rawVolunteerId)) {
    return jsonResponse({ error: "invalid_volunteer_id" }, 400);
  }
  if (typeof rawJobId !== "string" || rawJobId.length === 0 || rawJobId.length > 128) {
    return jsonResponse({ error: "invalid_job_id" }, 400);
  }
  if (typeof rawClaimToken !== "string" || !HEX64_RE.test(rawClaimToken)) {
    return jsonResponse({ error: "invalid_claim_token" }, 400);
  }
  if (typeof rawScriptHash !== "string" || !HEX64_RE.test(rawScriptHash)) {
    return jsonResponse({ error: "invalid_script_hash" }, 400);
  }
  if (!isPlainObject(rawResult)) {
    return jsonResponse({ error: "invalid_result" }, 400);
  }

  const volunteerId = rawVolunteerId.toLowerCase();
  const jobId = rawJobId;
  const claimToken = rawClaimToken.toLowerCase();
  const scriptHash = rawScriptHash.toLowerCase();
  const now = nowSeconds();
  const ipHash = await getIpHash(request, env);

  // 2. Look up claim by (job_id, volunteer_id, claim_token)
  const claim = await env.DB.prepare(
    `SELECT
       c.claim_token,
       c.name,
       c.ip_hash AS claim_ip_hash,
       c.claimed_at,
       c.expires_at,
       c.submitted,
       j.job_type,
       j.params_json,
       j.status AS job_status,
       jt.quorum,
       jt.min_seconds,
       jt.config_json
     FROM claims c
     JOIN jobs j ON j.job_id = c.job_id
     JOIN job_types jt ON jt.job_type = j.job_type
     WHERE c.claim_token = ? AND c.job_id = ? AND c.volunteer_id = ?`,
  )
    .bind(claimToken, jobId, volunteerId)
    .first<{
      claim_token: string;
      name: string;
      claim_ip_hash: string;
      claimed_at: number;
      expires_at: number;
      submitted: number;
      job_type: string;
      params_json: string;
      job_status: string;
      quorum: number;
      min_seconds: number;
      config_json: string;
    }>();

  if (!claim || claim.submitted !== 0 || claim.expires_at <= now || claim.job_status !== "open") {
    return jsonResponse({ error: "invalid_or_expired_claim" }, 403);
  }

  // 3. Gate 1 again
  let expectedHash: string;
  try {
    expectedHash = await getExpectedScriptHash(env, now);
  } catch {
    return jsonResponse({ error: "script_hash_unavailable" }, 502);
  }

  if (scriptHash !== expectedHash) {
    return jsonResponse({ error: "outdated" }, 426);
  }

  // Atomically mark claim submitted to prevent double-submit races on the same claim_token
  const markRes = await env.DB.prepare(
    "UPDATE claims SET submitted = 1 WHERE claim_token = ? AND submitted = 0",
  )
    .bind(claimToken)
    .run();
  if ((markRes.meta?.changes ?? 0) !== 1) {
    return jsonResponse({ error: "invalid_or_expired_claim" }, 403);
  }

  const recordRejected = async (reason: string): Promise<Response> => {
    await env.DB.prepare(
      "INSERT INTO submissions (job_id, claim_token, volunteer_id, ip_hash, name, result_json, valid, created_at) " +
        "VALUES (?, ?, ?, ?, ?, '{}', 0, ?)",
    )
      .bind(jobId, claimToken, volunteerId, ipHash, claim.name, now)
      .run();
    return jsonResponse({ status: "rejected", reason });
  };

  // 4. Gate 2 - validation: min_seconds, schema, invariants
  if (now - claim.claimed_at < claim.min_seconds) {
    return recordRejected("too_fast");
  }

  const config = JSON.parse(claim.config_json) as JobConfig;
  const params = JSON.parse(claim.params_json) as Record<string, unknown>;
  const validationErr = validateResultAgainstConfig(rawResult, params, config);
  if (validationErr !== null) {
    return recordRejected(validationErr);
  }

  // Ensure same volunteer_id or ip_hash never fills two quorum slots for one job
  const priorSubsRes = await env.DB.prepare(
    "SELECT id, volunteer_id, ip_hash, name, result_json FROM submissions WHERE job_id = ? AND valid = 1 ORDER BY id ASC",
  )
    .bind(jobId)
    .all<SubmissionRow>();
  const priorSubs = priorSubsRes.results ?? [];

  for (const prev of priorSubs) {
    if (
      prev.volunteer_id === volunteerId ||
      prev.ip_hash === ipHash ||
      prev.ip_hash === claim.claim_ip_hash
    ) {
      return recordRejected("duplicate_volunteer_or_ip");
    }
  }

  // 5. Store valid submission and add its elapsed run time to total_compute_seconds
  const resultJson = JSON.stringify(rawResult);
  const elapsedSeconds = Math.max(0, now - claim.claimed_at);
  await Promise.all([
    env.DB.prepare(
      "INSERT INTO submissions (job_id, claim_token, volunteer_id, ip_hash, name, result_json, valid, created_at) " +
        "VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
    )
      .bind(jobId, claimToken, volunteerId, ipHash, claim.name, resultJson, now)
      .run(),
    env.DB.prepare(
      "INSERT INTO meta (key, value, fetched_at) VALUES ('total_compute_seconds', ?, ?) " +
        "ON CONFLICT(key) DO UPDATE SET " +
        "value = CAST(CAST(meta.value AS INTEGER) + CAST(excluded.value AS INTEGER) AS TEXT), " +
        "fetched_at = excluded.fetched_at",
    )
      .bind(String(elapsedSeconds), now)
      .run(),
  ]);

  // First retry up to 2 uncommitted jobs before committing this one
  await retryUncommittedJobs(env);

  // 6. Quorum check
  const allSubs: Array<{ name: string; result: Record<string, unknown> }> = [
    ...priorSubs.map((s) => ({
      name: s.name,
      result: JSON.parse(s.result_json) as Record<string, unknown>,
    })),
    { name: claim.name, result: rawResult },
  ];

  const quorum = claim.quorum;
  const compareFields = config.compare_fields ?? [];
  const tolerance = config.tolerance ?? 1e-6;

  let consensusResult: Record<string, unknown> | null = null;
  let contributors: string[] = [];

  if (quorum === 1) {
    consensusResult = allSubs[0].result;
    contributors = [allSubs[0].name];
  } else {
    if (allSubs.length < 2) {
      return jsonResponse({ status: "pending_quorum" });
    }
    if (allSubs.length === 2) {
      if (resultsAgree(allSubs[0].result, allSubs[1].result, compareFields, tolerance)) {
        consensusResult = allSubs[0].result;
        contributors = [allSubs[0].name, allSubs[1].name];
      } else {
        // Mismatch: allow 1 extra replica (a third volunteer)
        return jsonResponse({ status: "pending_quorum" });
      }
    } else {
      // 3 submissions: 2-of-3 majority wins
      const pairs: Array<[number, number]> = [
        [0, 1],
        [0, 2],
        [1, 2],
      ];
      for (const [i, j] of pairs) {
        if (resultsAgree(allSubs[i].result, allSubs[j].result, compareFields, tolerance)) {
          consensusResult = allSubs[j].result;
          contributors = [allSubs[i].name, allSubs[j].name];
          break;
        }
      }
      if (!consensusResult) {
        await env.DB.prepare("UPDATE jobs SET status = 'disputed' WHERE job_id = ?").bind(jobId).run();
        return jsonResponse({ status: "rejected", reason: "disputed" });
      }
    }
  }

  // Consensus reached -> commit result to GitHub
  const finalPayload = {
    job_id: jobId,
    job_type: claim.job_type,
    params,
    result: consensusResult,
    contributors,
    script_hash: scriptHash,
    validated_at: new Date(now * 1000).toISOString().replace(/\.\d{3}Z$/, "Z"),
    quorum,
  };
  const finalJson = JSON.stringify(finalPayload, null, 2) + "\n";

  const committed = await commitResultToGitHub(env, claim.job_type, jobId, finalJson);
  if (committed.ok) {
    await env.DB.prepare("UPDATE jobs SET status = 'done', final_json = NULL WHERE job_id = ?")
      .bind(jobId)
      .run();
  } else {
    await env.DB.prepare(
      "UPDATE jobs SET status = 'accepted_uncommitted', final_json = ? WHERE job_id = ?",
    )
      .bind(finalJson, jobId)
      .run();
  }

  return jsonResponse({ status: "accepted" });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/") {
      return handleHomePage(env);
    }

    if (request.method === "GET" && url.pathname === "/about") {
      return handleAboutPage(env);
    }

    if (request.method === "GET" && url.pathname === "/favicon.svg") {
      return handleFavicon();
    }

    if (request.method === "GET" && url.pathname === "/stats") {
      return handleStats(env);
    }

    if (request.method === "GET" && url.pathname === "/jobs") {
      return handleJobs(request, env);
    }

    if (request.method === "GET" && url.pathname === "/badge.json") {
      return handleStatsBadge(env);
    }

    if (request.method === "POST" && url.pathname === "/claim-job") {
      return handleClaimJob(request, env);
    }

    if (request.method === "POST" && url.pathname === "/submit-result") {
      return handleSubmitResult(request, env);
    }

    if (request.method === "POST" && url.pathname === "/flush-uncommitted") {
      const res = await flushUncommittedJobs(env, 15);
      return jsonResponse(res, 200);
    }

    return jsonResponse({ error: "not_found" }, 404);
  },
};
