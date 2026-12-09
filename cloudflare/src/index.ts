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
const MAX_CLAIMS_PER_IP_PER_HOUR = 30;
const MAX_ACTIVE_CLAIMS_PER_VOLUNTEER = 3;
const MAX_DISTINCT_VOLUNTEERS_PER_IP_PER_DAY = 10;
const RATE_LIMIT_RETRY_AFTER_SECONDS = 300;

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
): Promise<boolean> {
  const apiBase = (env.GITHUB_API_BASE || "https://api.github.com").replace(/\/+$/, "");
  const url = `${apiBase}/repos/${env.GITHUB_OWNER}/${env.RESULTS_REPO}/contents/results/${jobType}/${jobId}.json`;
  const payload = JSON.stringify({
    message: `Accept result for ${jobId}`,
    content: utf8ToBase64(finalJson),
  });

  for (let attempt = 0; attempt <= GITHUB_RETRY_DELAYS_MS.length; attempt++) {
    try {
      const resp = await fetch(url, {
        method: "PUT",
        headers: {
          Authorization: `Bearer ${env.GITHUB_TOKEN}`,
          Accept: "application/vnd.github+json",
          "Content-Type": "application/json",
          "User-Agent": "volunteer-compute-worker",
          "X-GitHub-Api-Version": "2022-11-28",
        },
        body: payload,
      });

      if (resp.ok) {
        return true;
      }

      const retryable = resp.status === 409 || resp.status >= 500;
      if (!retryable || attempt === GITHUB_RETRY_DELAYS_MS.length) {
        return false;
      }
    } catch {
      if (attempt === GITHUB_RETRY_DELAYS_MS.length) {
        return false;
      }
    }
    await sleep(GITHUB_RETRY_DELAYS_MS[attempt]);
  }
  return false;
}

async function retryUncommittedJobs(env: Env): Promise<void> {
  const rows = await env.DB.prepare(
    "SELECT job_id, job_type, final_json FROM jobs WHERE status = 'accepted_uncommitted' AND final_json IS NOT NULL LIMIT ?",
  )
    .bind(MAX_UNCOMMITTED_RETRIES_PER_SUBMIT)
    .all<{ job_id: string; job_type: string; final_json: string }>();

  for (const row of rows.results ?? []) {
    const ok = await commitResultToGitHub(env, row.job_type, row.job_id, row.final_json);
    if (ok) {
      await env.DB.prepare("UPDATE jobs SET status = 'done', final_json = NULL WHERE job_id = ?")
        .bind(row.job_id)
        .run();
    }
  }
}

async function readStats(env: Env) {
  const [totalRow, doneRow, openRow, computeRow] = await Promise.all([
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs").first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'done'").first<{ cnt: number }>(),
    env.DB.prepare("SELECT COUNT(*) AS cnt FROM jobs WHERE status IN ('open', 'accepted_uncommitted')").first<{
      cnt: number;
    }>(),
    env.DB.prepare("SELECT value FROM meta WHERE key = 'total_compute_seconds'").first<{ value: string }>(),
  ]);

  const totalComputeSeconds = Math.max(0, Number.parseInt(computeRow?.value ?? "0", 10) || 0);
  return {
    jobs_total: totalRow?.cnt ?? 0,
    jobs_done: doneRow?.cnt ?? 0,
    jobs_open: openRow?.cnt ?? 0,
    total_compute_seconds: totalComputeSeconds,
    total_compute_hours: Math.round((totalComputeSeconds / 3600) * 100) / 100,
  };
}

async function handleStats(env: Env): Promise<Response> {
  const stats = await readStats(env);
  return jsonResponse(stats, 200, { "Cache-Control": "public, max-age=60" });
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

async function handleHomePage(env: Env): Promise<Response> {
  const stats = await readStats(env);
  const hours = (stats.total_compute_seconds / 3600).toFixed(2);
  const owner = escapeHtml(env.GITHUB_OWNER);
  const codeRepo = escapeHtml(env.CODE_REPO);
  const resultsRepo = escapeHtml(env.RESULTS_REPO);
  const branch = escapeHtml(env.BRANCH || "main");

  const repoUrl = `https://github.com/${owner}/${codeRepo}`;
  const resultsUrl = `https://github.com/${owner}/${resultsRepo}`;
  const colabUrl = `https://colab.research.google.com/github/${owner}/${codeRepo}/blob/${branch}/colab_runner.ipynb`;

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Distributed Volunteer Compute — ${codeRepo}</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 720px; margin: 3rem auto; padding: 0 1.25rem; line-height: 1.6; color: #1f2937; }
    h1 { margin-bottom: 0.25rem; }
    .subtitle { color: #4b5563; margin-top: 0; }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 1.5rem 0; }
    .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.9rem 1rem; background: #f9fafb; }
    .card .val { font-size: 1.4rem; font-weight: 700; }
    .card .lbl { font-size: 0.85rem; color: #6b7280; }
    .actions { display: flex; flex-wrap: wrap; gap: 0.75rem; margin: 1.5rem 0; }
    .btn { display: inline-block; padding: 0.65rem 1.1rem; border-radius: 6px; text-decoration: none; font-weight: 600; }
    .btn-primary { background: #2563eb; color: #fff; }
    .btn-secondary { background: #111827; color: #fff; }
    .btn-outline { border: 1px solid #d1d5db; color: #111827; background: #fff; }
    code { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>Distributed Volunteer Compute</h1>
  <p class="subtitle">Open volunteer-computing coordinator for deterministic simulation &amp; parameter-sweep jobs.</p>

  <div class="stats">
    <div class="card"><div class="val">${hours} hrs</div><div class="lbl">Total compute run</div></div>
    <div class="card"><div class="val">${stats.jobs_done} / ${stats.jobs_total}</div><div class="lbl">Jobs completed</div></div>
    <div class="card"><div class="val">${stats.jobs_open}</div><div class="lbl">Jobs open</div></div>
  </div>

  <div class="actions">
    <a class="btn btn-primary" href="${colabUrl}" target="_blank" rel="noopener">Run in Google Colab (1-Click)</a>
    <a class="btn btn-secondary" href="${repoUrl}" target="_blank" rel="noopener">GitHub Repository</a>
    <a class="btn btn-outline" href="${resultsUrl}" target="_blank" rel="noopener">Results Repository</a>
  </div>

  <h2>What We Do</h2>
  <p>
    Large parameter sweeps and simulation experiments often require more compute hours than a single machine has.
    Volunteers run a single lightweight Python script (<code>worker.py</code>) locally or in Google Colab to claim
    small, self-contained parameter sets, compute results locally from pinned Git commits, and submit them back.
  </p>
  <p>
    Every submission is checked for minimum runtime, schema bounds, <code>no_nan_inf</code>, and mathematical
    invariants. For quorum-2 jobs, two independent volunteers must agree before the result is published as JSON
    to GitHub. Volunteer IP addresses are never stored in plain text (only salted SHA-256 hashes in D1), and
    display names are optional.
  </p>
  <p><a href="/stats">View raw JSON stats</a></p>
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

  // 2. Rate limit
  const [ipClaimsRow, activeVolClaimsRow, distinctVolRow] = await Promise.all([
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
  ]);

  if (
    (ipClaimsRow?.cnt ?? 0) >= MAX_CLAIMS_PER_IP_PER_HOUR ||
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
  if (committed) {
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

    if (request.method === "GET" && url.pathname === "/stats") {
      return handleStats(env);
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

    return jsonResponse({ error: "not_found" }, 404);
  },
};
