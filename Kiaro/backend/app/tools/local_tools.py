"""Zero-latency (<3 ms CPU) deterministic calculator, unit converter, and curated KB."""
from __future__ import annotations

import ast
import logging
import math
import operator
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np

from app.telemetry.tracing import trace_span

LOCAL_KB: list[dict[str, Any]] = [
    {
        "id": "kb_ibuprofen",
        "title": "Ibuprofen / Advil / Motrin OTC Safety",
        "tags": ["ibuprofen", "advil", "motrin", "nsaid", "dose", "dosage", "headache"],
        "text": (
            "Ibuprofen (brand names: Advil, Motrin) is an NSAID. Adult OTC single dose: 200-400 mg every 4-6 hours "
            "(OTC daily max: 1,200 mg/24h). Prescription single max: 800 mg every 6-8 hours (Rx daily max: 3,200 mg/24h). "
            "Do NOT combine Advil with ibuprofen — they are the identical active drug. "
            "Pediatric dosing requires child's exact weight (typically 5-10 mg/kg q6-8h) and age >= 6 months."
        ),
    },
    {
        "id": "kb_acetaminophen",
        "title": "Acetaminophen / Tylenol / NyQuil Safety",
        "tags": ["acetaminophen", "paracetamol", "tylenol", "nyquil", "fever", "dose", "pediatric"],
        "text": (
            "Acetaminophen (paracetamol) is the active ingredient in Tylenol AND many combination cold medicines including NyQuil "
            "(~650 mg per 30 mL adult dose). Adult single max: 1,000 mg every 6 hours (daily max 3,000-4,000 mg; risk of acute liver toxicity). "
            "Pediatric dose: 10-15 mg/kg every 4-6 hours (requires exact weight)."
        ),
    },
    {
        "id": "kb_warfarin_aspirin",
        "title": "Warfarin + Aspirin Interaction",
        "tags": ["warfarin", "aspirin", "blood thinner", "anticoagulant", "bleeding", "interaction"],
        "text": (
            "Warfarin + Aspirin is a MAJOR drug interaction that significantly increases risk of severe gastrointestinal "
            "and intracranial bleeding. Do not combine unless explicitly prescribed and monitored by a clinician."
        ),
    },
    {
        "id": "kb_button_battery",
        "title": "Lithium Button Battery Ingestion Emergency",
        "tags": ["battery", "button battery", "lithium", "swallowed", "toddler", "child", "coin"],
        "text": (
            "EMERGENCY: Swallowing a lithium coin/button battery is a life-threatening medical emergency. "
            "Severe alkaline esophageal burns and perforation can occur within 2 hours even if the child appears well. "
            "Go to the nearest Emergency Room (ER) or call emergency services IMMEDIATELY; do NOT wait."
        ),
    },
    {
        "id": "kb_bleach_ammonia",
        "title": "Bleach + Ammonia Toxic Gas Hazard",
        "tags": ["bleach", "ammonia", "cleaner", "mold", "mix", "chlorine"],
        "text": (
            "HAZARD: Never mix bleach (sodium hypochlorite) with ammonia-based cleaners. "
            "The reaction releases toxic chloramine gas, causing severe respiratory irritation, chest pain, and pulmonary edema."
        ),
    },
    {
        "id": "kb_stroke_tia",
        "title": "Stroke / TIA BE-FAST Emergency Protocol",
        "tags": ["droop", "face", "slurred", "speech", "stroke", "tia", "weakness"],
        "text": (
            "EMERGENCY: Sudden facial drooping and slurred speech are classic stroke / Transient Ischemic Attack (TIA) signs (BE-FAST). "
            "Even if symptoms resolve within minutes, a TIA carries high imminent risk of major stroke. Call 911 / emergency services IMMEDIATELY."
        ),
    },
    {
        "id": "kb_fever_threshold",
        "title": "Clinical Fever Threshold",
        "tags": ["fever", "temperature", "celsius", "fahrenheit", "98.6", "37"],
        "text": "Normal adult body temperature is ~98.6°F (37.0°C). Clinical fever in adults is >= 100.4°F (38.0°C).",
    },
    {
        "id": "kb_db_backup_policy",
        "title": "PostgreSQL Backup, RPO/RTO & Restore Policy",
        "tags": ["postgres", "postgresql", "backup", "rpo", "rto", "snapshot", "restore", "wal", "retention"],
        "text": (
            "Database Backup & Disaster Recovery Policy (Rev 2.4): Primary PostgreSQL clusters enforce a 15-minute RPO "
            "via continuous WAL archiving and a 45-minute RTO for regional failover. Encrypted daily snapshots are "
            "retained for 35 days, and automated restore drills run on the first Tuesday of every quarter at 06:00 UTC."
        ),
    },
    {
        "id": "kb_campus_ada",
        "title": "Campus ADA & CART Captioning Accommodation Policy",
        "tags": ["ada", "cart", "captioning", "accommodation", "campus", "university", "disability", "deadline"],
        "text": (
            "Campus ADA & CART Live Captioning Policy: Submit real-time CART captioning requests at least 5 business days "
            "before scheduled lectures or exams (48 hours minimum for urgent schedule changes) via the Disability Resource Portal."
        ),
    },
    {
        "id": "kb_kairo_arch",
        "title": "KAIRO-SPEC v5 System Overview",
        "tags": ["kairo", "kairo-spec", "clef", "drex", "routing", "onnx", "sarvam", "groq", "deepgram", "firecrawl", "architecture"],
        "text": (
            "KAIRO is a sub-2-second adaptive multimodal AI orchestrator combining local INT8 ONNX embedding gates "
            "(~20 ms), Prompt Guard 2 22M air-gap defense, Cloudflare Clef-Omni (or Nace Drex) 7-signal routing, "
            "Groq primary LLMs (Qwen 3.8 27B / GPT-OSS 120B) with instant Sarvam AI failover (Sarvam 105B Conversations / "
            "DeepSeek V4.1 Flash 1017), Sarvam DeepSeek V4.1 Flash 1214 Vision, Deepgram Nova-3 live STT, "
            "Firecrawl Instant search with Tavily fallback, and parallel cross-family verification."
        ),
    },
    {
        "id": "log_api_gateway_502",
        "title": "Production API Gateway Incident Log (2026-12-07)",
        "tags": ["log", "502", "checkout-api", "redis", "oomkilled", "hotfix4", "gateway"],
        "text": (
            "2026-12-07T03:14:22Z ERROR upstream=checkout-api-7c9f status=502 msg='Bad Gateway: connect ECONNREFUSED after 2001ms'. "
            "2026-12-07T03:14:25Z WARN redis-cluster-01 msg='maxclients=10000 reached; rejecting new connections'. "
            "2026-12-07T03:14:29Z CRIT kubelet pod=checkout-api-7c9f reason=OOMKilled exit_code=137 limit=512Mi. "
            "REMEDIATION (rel-2026.12.07-hotfix4): raised container memory limit from 512Mi to 1Gi, added 250ms Redis circuit breaker, and enabled connection pooling."
        ),
    },
    {
        "id": "log_auth_webhook_audit",
        "title": "Auth & Stripe Webhook Audit Log (INC-4821)",
        "tags": ["log", "inc-4821", "webhook", "stripe", "401", "ntp", "whsec_live_98f2"],
        "text": (
            "Incident #INC-4821 [2026-12-06T18:40:09Z] node=edge-eu-west-2 WARN endpoint=/webhooks/stripe status=401 "
            "detail='stripe-signature tolerance exceeded: clock_skew=412s'. "
            "Root cause: host chronyd daemon stalled after kernel livepatch, causing HMAC timestamp drift beyond Stripe's 300s window. "
            "Resolution: restarted chronyd NTP sync on edge-eu-west-2 and rotated signing secret to key ID whsec_live_98f2."
        ),
    },
    {
        "id": "log_k8s_worker_oom",
        "title": "Kubernetes ONNX Worker & Queue Log Digest",
        "tags": ["log", "kubernetes", "onnxruntime", "billing-cron", "dlq", "warmup", "142"],
        "text": (
            "2026-12-07T14:05:11Z WARN pod=onnxruntime-worker-2 cold_start_ms=1840.2 msg='Graph optimization deferred to first inference'. "
            "Fix deployed: added FastAPI lifespan warmup with intra_op_num_threads=2, reducing p95 startup latency to 18.4 ms. "
            "2026-12-07T14:19:04Z ERROR pod=billing-cron-pod consumer_lag=142 partition=dlq-orders-03 msg='Unacked poison-pill payload missing currency ISO code'."
        ),
    },
    {
        "id": "kb_slo_incident_policy",
        "title": "Internal SRE Incident Response & Canary Policy",
        "tags": ["slo", "sla", "sev-1", "sev-2", "canary", "rollback", "retention", "policy"],
        "text": (
            "Internal SRE Policy (Rev 4.2): SEV-1 outages require bridge acknowledgment within 5 minutes and status page update within 15 minutes; "
            "SEV-2 requires acknowledgment within 15 minutes. Canary deployments auto-rollback immediately whenever HTTP 5xx exceeds 1.5% over any 3-minute window. "
            "Production audit logs are kept 90 days in hot SQLite/ClickHouse storage and 365 days in immutable cold archive."
        ),
    },
]

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}


def safe_eval_expr(expr: str) -> float | None:
    """Safely evaluate basic arithmetic expressions via AST."""
    expr = expr.replace("^", "**").replace(",", "").strip()
    if not re.search(r"[\+\-\*\/%]", expr):
        return None
    if len(expr) > 96 or not re.match(r"^[\d\.\+\-\*\/\(\)\s%]+$", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
        ops_count = 0

        def _eval(n: ast.AST) -> float:
            nonlocal ops_count
            ops_count += 1
            if ops_count > 128:
                raise ValueError("too complex")
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
                left, right = _eval(n.left), _eval(n.right)
                if isinstance(n.op, ast.Pow) and abs(right) > 20:
                    raise ValueError("exp too large")
                return float(_SAFE_OPS[type(n.op)](left, right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
                return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
            raise ValueError("unsafe node")

        return float(_eval(node))
    except Exception:
        return None


_MASS_TO_G = {"mcg": 1e-6, "mg": 1e-3, "g": 1.0, "gm": 1.0, "kg": 1000.0, "oz": 28.349523125, "lb": 453.59237, "lbs": 453.59237}
_VOL_TO_ML = {"ml": 1.0, "l": 1000.0, "tsp": 4.92892, "tbsp": 14.7868, "cup": 236.588, "floz": 29.5735}
_DIST_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "in": 0.0254, "ft": 0.3048, "mi": 1609.344}


def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """Convert mass, volume, distance, or temperature units."""
    u1 = from_unit.strip().lower().rstrip("s") if from_unit.strip().lower() not in {"lbs"} else "lbs"
    u2 = to_unit.strip().lower().rstrip("s") if to_unit.strip().lower() not in {"lbs"} else "lbs"
    aliases = {"kilogram": "kg", "gram": "g", "milligram": "mg", "pound": "lb", "celsius": "c", "fahrenheit": "f", "kelvin": "k", "mile": "mi", "kilometer": "km"}
    u1 = aliases.get(u1, u1)
    u2 = aliases.get(u2, u2)

    if u1 in {"c", "f", "k"} and u2 in {"c", "f", "k"}:
        c = value if u1 == "c" else ((value - 32.0) * 5.0 / 9.0 if u1 == "f" else value - 273.15)
        if u2 == "c":
            return round(c, 4)
        if u2 == "f":
            return round(c * 9.0 / 5.0 + 32.0, 4)
        return round(c + 273.15, 4)

    for table in (_MASS_TO_G, _VOL_TO_ML, _DIST_TO_M):
        if u1 in table and u2 in table:
            base = value * table[u1]
            return round(base / table[u2], 6)
    raise ValueError(f"Unsupported unit conversion: {from_unit} -> {to_unit}")


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "can", "you",
    "your", "what", "how", "when", "where", "should", "would", "could", "have", "has", "not",
    "but", "all", "any", "into", "about", "there", "their", "they", "them", "been", "being",
}


def _tokenize_kb(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


_KB_DOCS_TOKENS: list[Counter[str]] = [Counter(_tokenize_kb(f"{d['title']} {d['text']}")) for d in LOCAL_KB]
_KB_DF: Counter[str] = Counter()
for _c in _KB_DOCS_TOKENS:
    for _tok in _c:
        _KB_DF[_tok] += 1
_KB_N = max(len(LOCAL_KB), 1)
_KB_IDF: dict[str, float] = {tok: math.log((_KB_N + 1.0) / (df + 1.0)) + 1.0 for tok, df in _KB_DF.items()}


def _tfidf_cosine(q_tokens: list[str], doc_counter: Counter[str]) -> float:
    if not q_tokens or not doc_counter:
        return 0.0
    qc = Counter(q_tokens)
    q_vec = {t: tf * _KB_IDF.get(t, 1.0) for t, tf in qc.items()}
    d_vec = {t: tf * _KB_IDF.get(t, 1.0) for t, tf in doc_counter.items()}
    dot = sum(qv * d_vec.get(t, 0.0) for t, qv in q_vec.items())
    if dot <= 0.0:
        return 0.0
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
    return dot / max(q_norm * d_norm, 1e-9)


_ONNX_KB_CACHE: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}


def search_local_kb(
    query: str,
    top_k: int = 2,
    *,
    embed_fn: Callable[[str], np.ndarray | None] | None = None,
    min_score: float = 0.16,
) -> list[dict[str, Any]]:
    """Retrieve relevant local KB guides via ONNX semantic embeddings + IDF cosine similarity."""
    with trace_span("tools", "local_kb_search", level=logging.DEBUG, attributes={"top_k": top_k}) as sp:
        q_tokens = _tokenize_kb(query)
        if not q_tokens:
            sp.set_status("skipped")
            sp.set_attributes(hits=0, top_score=0.0, used_onnx_embed=False)
            return []

        onnx_sims: list[float] | None = None
        if embed_fn is not None:
            q_emb = embed_fn(query)
            if q_emb is not None:
                key = id(embed_fn)
                cached = _ONNX_KB_CACHE.get(key)
                if cached is None:
                    raw_docs = [embed_fn(f"{d['title']}. {d['text']}") for d in LOCAL_KB]
                    if all(v is not None for v in raw_docs):
                        arr = [v for v in raw_docs if v is not None]
                        mean_v = np.mean(arr, axis=0)
                        centered = [(v - mean_v) / max(float(np.linalg.norm(v - mean_v)), 1e-9) for v in arr]
                        cached = (mean_v, centered)
                        _ONNX_KB_CACHE[key] = cached
                if cached is not None:
                    mean_v, centered_docs = cached
                    qc = (q_emb - mean_v) / max(float(np.linalg.norm(q_emb - mean_v)), 1e-9)
                    onnx_sims = [max(0.0, float(np.dot(qc, dv))) for dv in centered_docs]

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(LOCAL_KB):
            lex_sim = _tfidf_cosine(q_tokens, _KB_DOCS_TOKENS[idx])
            if onnx_sims is not None:
                # Blend local ONNX semantic similarity with IDF cosine; require lexical relevance so unrelated cones don't match
                score = (0.35 * onnx_sims[idx] + 0.65 * lex_sim) if lex_sim > 0.04 else 0.0
            else:
                score = lex_sim
            if score >= min_score:
                scored.append((round(score, 4), doc))

        scored.sort(key=lambda x: -x[0])
        hits = [{"id": d["id"], "title": d["title"], "score": sc, "text": d["text"]} for sc, d in scored[:top_k]]
        sp.set_attributes(
            hits=len(hits),
            top_score=hits[0]["score"] if hits else 0.0,
            used_onnx_embed=onnx_sims is not None,
        )
        return hits


def speculative_local_prefetch(query: str, *, include_kb: bool = False) -> dict[str, Any]:
    """Run <3 ms arithmetic, unit conversions, and UTC timestamp capture."""
    with trace_span(
        "tools",
        "speculative_prefetch",
        level=logging.DEBUG,
        attributes={"include_kb": include_kb},
        inputs={"query": (query or "")[:500], "include_kb": include_kb},
    ) as sp:
        q_low = query.lower()
        now_str = datetime.now(timezone.utc).strftime("%A, %B %d, %Y %H:%M UTC")
        out: dict[str, Any] = {
            "kb_hits": search_local_kb(query) if include_kb else [],
            "calc_hits": [],
            "unit_hits": [],
            "recency_signal": False,
            "utc_now": now_str,
        }

        for m in re.finditer(
            r"(\([\d\s\+\-\*\/\^\.,]+\)(?:\s*[\+\-\*\/\^]\s*\([\d\s\+\-\*\/\^\.,]+\))*|"
            r"\b\d+(?:\.\d+)?\s*(?:\^|\*\*|\*|\/)\s*\d+(?:\.\d+)?(?:\s*(?:divided by|\/|\*|\+|\-)\s*\d+(?:\.\d+)?)?)",
            query,
        ):
            raw = m.group(0).replace("divided by", "/")
            val = safe_eval_expr(raw)
            if val is not None:
                out["calc_hits"].append({"expr": raw.strip(), "value": round(val, 6)})

        m_pow = re.search(r"\(?(\d+(?:\.\d+)?)\s*\^\s*(\d+)\)?\s*divided by\s*(\d+(?:\.\d+)?)", q_low)
        if m_pow:
            a, b, c = float(m_pow.group(1)), float(m_pow.group(2)), float(m_pow.group(3))
            if b <= 12 and c != 0:
                p = a**b
                out["calc_hits"].append({"expr": f"({a}^{int(b)})/{c}", "pow": p, "value": round(p / c, 6)})

        m_kg = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|kilograms?)\b", q_low)
        if m_kg and ("pound" in q_low or "lb" in q_low or "heavier" in q_low):
            kg = float(m_kg.group(1))
            out["unit_hits"].append({"from": f"{kg} kg", "to_lb": round(convert_units(kg, "kg", "lb"), 4)})

        m_f = re.search(r"(-?\d+(?:\.\d+)?)\s*°?\s*f\b", q_low)
        if m_f and "celsius" in q_low:
            f_val = float(m_f.group(1))
            out["unit_hits"].append({"from": f"{f_val} F", "to_c": round(convert_units(f_val, "f", "c"), 2)})

        recency_pats = [
            r"\btoday\b",
            r"\bright now\b",
            r"\bcurrent\b",
            r"\blatest\b",
            r"\bmost recent\b",
            r"\bexchange rate\b",
            r"\bstock price\b",
            r"\bweather in\b",
            r"\b2025\b",
            r"\b2026\b",
        ]
        med_personal = any(w in q_low for w in ["ibuprofen", "advil", "tylenol", "nyquil", "dose", "child", "lakh", "savings", "nifty"])
        if not med_personal and any(re.search(p, q_low) for p in recency_pats):
            out["recency_signal"] = True

        sp.set_attributes(
            calc_hits_count=len(out["calc_hits"]),
            unit_hits_count=len(out["unit_hits"]),
            kb_hits_count=len(out["kb_hits"]),
            recency_signal=out["recency_signal"],
        )
        sp.set_outputs(
            calc_hits=out["calc_hits"],
            unit_hits=out["unit_hits"],
            kb_hits_count=len(out["kb_hits"]),
            recency_signal=out["recency_signal"],
            utc_now=now_str,
        )
        return out
