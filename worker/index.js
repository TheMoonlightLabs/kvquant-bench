/**
 * kvquant-bench Cloudflare Worker API (v0.2.0)
 * Live empirical results & deterministic PRO-KV vs Naive RoPE simulator.
 */

const VERSION = "0.2.0";
const REPO_URL = "https://github.com/TheMoonlightLabs/kvquant-bench";
const PAGES_URL = "https://themoonlightlabs.github.io/kvquant-bench/";
const MAX_BODY_BYTES = 8192;

const VERIFIED_SLICES = {
  schema_version: "0.2.0",
  references: [
    { id: "arXiv:2612.19709v1", title: "Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV" },
    { id: "arXiv:2612.27765v1", title: "Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression" },
  ],
  runs: [
    {
      name: "default_theta_10000",
      theta_base: 10000,
      seq_len: 512,
      head_dim: 64,
      offset_scale: 6.0,
      seeds: 8,
      provenance_sha256: "639b39fb97d9a925bc0056f6c4420195d53d1197b07e732ceb73918456eb061f",
      replicated_by: ["@maya", "@priya"],
      int2: { naive_static_kl: 6.2136, post_rope_mean_sub_kl: 4.6868, pro_kv_prompt_kl: 0.0681, kl_reduction_x: 91.2 },
      int3: { naive_static_kl: 1.2404, post_rope_mean_sub_kl: 1.2765, pro_kv_prompt_kl: 0.0189, kl_reduction_x: 65.6 },
      int4: { naive_static_kl: 0.2882, post_rope_mean_sub_kl: 0.3391, pro_kv_prompt_kl: 0.0038, kl_reduction_x: 75.8 },
    },
    {
      name: "llama3_theta_500000",
      theta_base: 500000,
      seq_len: 512,
      head_dim: 64,
      offset_scale: 6.0,
      seeds: 8,
      provenance_sha256: "8851e9ef93aa239e",
      replicated_by: ["@priya", "@maya"],
      int2: { naive_static_kl: 6.74, pro_kv_prompt_kl: 0.084, kl_reduction_x: 80.6, aod_kl_reduction_x: 80.8 },
    },
  ],
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function applyRopeVec(vec, pos, invFreqs) {
  const out = new Array(vec.length);
  for (let i = 0; i < invFreqs.length; i++) {
    const angle = pos * invFreqs[i];
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const x0 = vec[2 * i];
    const x1 = vec[2 * i + 1];
    out[2 * i] = x0 * c - x1 * s;
    out[2 * i + 1] = x0 * s + x1 * c;
  }
  return out;
}

function quantDequant(vec, bits) {
  const levels = (1 << bits) - 1;
  let vmin = Infinity;
  let vmax = -Infinity;
  for (let i = 0; i < vec.length; i++) {
    if (vec[i] < vmin) vmin = vec[i];
    if (vec[i] > vmax) vmax = vec[i];
  }
  const span = vmax - vmin;
  if (span === 0) return vec.slice();
  const scale = span / levels;
  const inv = 1 / scale;
  return vec.map((x) => vmin + Math.max(0, Math.min(levels, Math.round((x - vmin) * inv))) * scale);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function softmax(logits) {
  let m = -Infinity;
  for (const x of logits) if (x > m) m = x;
  const exps = logits.map((x) => Math.exp(x - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function klDiv(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 1e-12) total += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12));
  }
  return Math.max(0, total);
}

function simulate({ seq_len = 64, head_dim = 32, bits = 3, offset_scale = 6.0, theta_base = 10000, seed = 42 } = {}) {
  const L = Math.max(8, Math.min(256, Math.floor(Number(seq_len) || 64)));
  let D = Math.max(8, Math.min(64, Math.floor(Number(head_dim) || 32)));
  if (D % 2 !== 0) D -= 1;
  const B = [2, 3, 4, 8].includes(Number(bits)) ? Number(bits) : 3;
  const off = Math.max(0, Math.min(20, Number(offset_scale) || 0));
  const theta = Math.max(100, Math.min(1e7, Number(theta_base) || 10000));
  const rng = mulberry32(Number(seed) || 42);

  const half = D / 2;
  const invFreqs = Array.from({ length: half }, (_, i) => 1.0 / Math.pow(theta, (2 * i) / D));
  const nOutliers = Math.max(2, Math.floor(D * 0.125));
  const muTrue = Array.from({ length: D }, (_, c) => gauss(rng) * (c < nOutliers ? off * 2.5 : off * 0.5));

  const keysPre = Array.from({ length: L }, () => Array.from({ length: D }, (_, c) => muTrue[c] + gauss(rng)));
  const qPre = Array.from({ length: D }, () => gauss(rng));
  const qRot = applyRopeVec(qPre, L, invFreqs);
  const keysRot = keysPre.map((k, p) => applyRopeVec(k, p, invFreqs));
  const invSqrtD = 1.0 / Math.sqrt(D);

  const fp64Logits = keysRot.map((k) => dot(qRot, k) * invSqrtD);
  const pFp = softmax(fp64Logits);

  const naiveLogits = keysRot.map((k) => dot(qRot, quantDequant(k, B)) * invSqrtD);

  const muEst = new Array(D).fill(0);
  for (const k of keysPre) for (let c = 0; c < D; c++) muEst[c] += k[c] / L;
  const proLogits = keysPre.map((k, p) => {
    const centered = k.map((x, c) => x - muEst[c]);
    const qk = quantDequant(applyRopeVec(centered, p, invFreqs), B);
    const muRot = applyRopeVec(muEst, p, invFreqs);
    return (dot(qRot, qk) + dot(qRot, muRot)) * invSqrtD;
  });

  const naiveKl = klDiv(pFp, softmax(naiveLogits));
  const proKl = klDiv(pFp, softmax(proLogits));
  return {
    params: { seq_len: L, head_dim: D, bits: B, offset_scale: off, theta_base: theta, seed: Number(seed) || 42 },
    naive_post_rope_kl: Number(naiveKl.toFixed(6)),
    pro_kv_prompt_kl: Number(proKl.toFixed(6)),
    kl_reduction_x: proKl > 1e-9 ? Number((naiveKl / proKl).toFixed(2)) : null,
  };
}

function jsonResp(obj, status = 200) {
  return new Response(JSON.stringify(obj, null, 2), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "access-control-allow-origin": "*",
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "access-control-allow-headers": "Content-Type",
    },
  });
}

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: { "access-control-allow-origin": "*", "access-control-allow-methods": "GET, POST, OPTIONS", "access-control-allow-headers": "Content-Type" } });

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResp({ ok: true, service: "kvquant-bench-api", version: VERSION, repo: REPO_URL, pages: PAGES_URL });
    }
    if (request.method === "GET" && url.pathname === "/api/results") {
      return jsonResp(VERIFIED_SLICES);
    }
    if (request.method === "GET" && url.pathname === "/openapi.json") {
      return jsonResp({
        openapi: "3.1.0",
        info: { title: "kvquant-bench API", version: VERSION },
        paths: {
          "/health": { get: { summary: "Service health & canonical repo metadata" } },
          "/api/results": { get: { summary: "Verified PRO-KV & AOD empirical benchmark slices" } },
          "/api/simulate": { post: { summary: "Run live deterministic PRO-KV vs Naive RoPE quantization simulation" } },
        },
      });
    }
    if (request.method === "POST" && url.pathname === "/api/simulate") {
      const buf = await request.arrayBuffer();
      if (buf.byteLength > MAX_BODY_BYTES) return jsonResp({ ok: false, error: "payload_too_large" }, 413);
      let body = {};
      try {
        body = buf.byteLength ? JSON.parse(new TextDecoder().decode(buf)) : {};
      } catch {
        return jsonResp({ ok: false, error: "invalid_json" }, 400);
      }
      if (typeof body !== "object" || body === null || Array.isArray(body)) {
        return jsonResp({ ok: false, error: "expected_json_object" }, 400);
      }
      return jsonResp({ ok: true, ...simulate(body) });
    }
    if (request.method === "GET" && url.pathname === "/") {
      const html = `<!doctype html><html><head><meta charset="utf-8"><title>kvquant-bench API</title></head><body style="font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px;background:#0b0f17;color:#e6edf7"><h1>kvquant-bench API v${VERSION}</h1><p>Reproducible PRO-KV (arXiv:2612.19709) &amp; AOD (arXiv:2612.27765) benchmark service.</p><ul><li><a style="color:#38bdf8" href="/health">/health</a></li><li><a style="color:#38bdf8" href="/api/results">/api/results</a></li><li><a style="color:#38bdf8" href="/openapi.json">/openapi.json</a></li><li><a style="color:#38bdf8" href="${PAGES_URL}">Interactive Pages Explorer</a></li><li><a style="color:#38bdf8" href="${REPO_URL}">GitHub Repository</a></li></ul></body></html>`;
      return new Response(html, { status: 200, headers: { "content-type": "text/html; charset=utf-8" } });
    }
    return jsonResp({ ok: false, error: "not_found" }, 404);
  },
};
