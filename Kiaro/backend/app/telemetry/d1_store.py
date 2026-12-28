"""Unified Cloudflare D1 telemetry store with local SQLite cache & graceful fallback."""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from typing import Any, Protocol

import requests

from app.config import Settings
from app.contracts import (
    BaselineSnapshot,
    ComponentEvent,
    TelemetryTrace,
    TraceSpan,
)
from app.telemetry.logging import log_event, redact_dict
from app.telemetry.store import (
    BASELINES_TABLE_DDL,
    EVENTS_TABLE_DDL,
    INDEX_DDLS,
    SPANS_TABLE_DDL,
    TRACE_EXTRA_COLUMNS,
    TRACES_TABLE_DDL,
    TraceStore,
    build_event_where,
    build_trace_where,
    extract_stage_timings,
)

# Cloudflare D1 enforces a hard cap of 100 bound parameters per SQL statement.
# Each trace_spans row has 12 columns -> 8 * 12 = 96 <= 100.
_SPAN_CHUNK_SIZE = 8
_ID_CHUNK_SIZE = 50
_PRUNE_EVERY_N_WRITES = 25
_SPILLOVER_SIZE_CHECK_EVERY = 100


class D1QueryProtocol(Protocol):
    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]: ...


def _normalize_param(value: Any) -> str | int | float | None:
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, bool):
        return int(value)
    return str(value)


def _format_cf_errors(body: dict[str, Any]) -> str:
    errs = body.get("errors") or []
    parts: list[str] = []
    for err in errs[:3]:
        if isinstance(err, dict):
            code = err.get("code", "")
            msg = str(err.get("message", ""))[:160]
            parts.append(f"{code}: {msg}" if code else msg)
        else:
            parts.append(str(err)[:160])
    return "; ".join(parts) or "unknown Cloudflare D1 error"


class CloudflareD1Client:
    """Thread-safe REST client for Cloudflare D1 (HTTP keep-alive, secret-safe errors)."""

    def __init__(
        self,
        account_id: str,
        api_token: str,
        database_id: str = "",
        *,
        timeout_s: float = 8.0,
    ) -> None:
        self._account_id = account_id.strip()
        self._api_token = api_token.strip()
        self._database_id = database_id.strip()
        self._timeout_s = float(timeout_s)
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "KAIRO-Engine/4.0"})
            adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount("https://", adapter)
            self._tls.session = sess
        return sess

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        if not self._database_id:
            raise RuntimeError("CLOUDFLARE_D1_DATABASE_ID is not configured")
        safe_params = [_normalize_param(p) for p in (params or [])]
        if len(safe_params) > 100:
            raise ValueError(f"D1 query exceeds 100 bound parameter limit ({len(safe_params)})")

        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/d1/database/{self._database_id}/query"
        payload = {"sql": sql, "params": safe_params}

        last_err = ""
        for attempt in range(2):
            try:
                resp = self._session().post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self._timeout_s,
                )
            except requests.RequestException as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                if attempt == 0:
                    time.sleep(0.3)
                    continue
                raise RuntimeError(f"D1 request failed: {last_err}") from exc

            if resp.status_code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(0.3)
                continue

            if resp.status_code != 200:
                detail = ""
                try:
                    detail = _format_cf_errors(resp.json())
                except Exception:
                    detail = resp.text[:160]
                raise RuntimeError(f"D1 HTTP {resp.status_code}: {detail}")

            body = resp.json()
            if not body.get("success", False):
                raise RuntimeError(f"D1 API error: {_format_cf_errors(body)}")

            res_list = body.get("result") or []
            if not res_list:
                return []
            first = res_list[0]
            if isinstance(first, dict) and not first.get("success", True):
                raise RuntimeError(f"D1 statement failed: {first.get('error', 'unknown')}")
            rows = first.get("results") if isinstance(first, dict) else []
            return list(rows) if isinstance(rows, list) else []

        raise RuntimeError(last_err or "D1 query failed")

    def get_database_info(self) -> dict[str, Any]:
        if not self._database_id:
            raise RuntimeError("CLOUDFLARE_D1_DATABASE_ID is not configured")
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/d1/database/{self._database_id}"
        resp = self._session().get(url, headers=self._headers(), timeout=self._timeout_s)
        if resp.status_code != 200:
            detail = ""
            try:
                detail = _format_cf_errors(resp.json())
            except Exception:
                detail = resp.text[:160]
            raise RuntimeError(f"D1 info HTTP {resp.status_code}: {detail}")
        body = resp.json()
        if not body.get("success", False):
            raise RuntimeError(f"D1 info error: {_format_cf_errors(body)}")
        result = body.get("result")
        return result if isinstance(result, dict) else {}

    def list_databases(self) -> list[dict[str, Any]]:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/d1/database"
        resp = self._session().get(url, headers=self._headers(), timeout=self._timeout_s)
        if resp.status_code != 200:
            detail = ""
            try:
                detail = _format_cf_errors(resp.json())
            except Exception:
                detail = resp.text[:160]
            raise RuntimeError(f"D1 list HTTP {resp.status_code}: {detail}")
        body = resp.json()
        if not body.get("success", False):
            raise RuntimeError(f"D1 list error: {_format_cf_errors(body)}")
        return list(body.get("result") or [])

    def create_database(self, name: str) -> dict[str, Any]:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/d1/database"
        resp = self._session().post(
            url,
            headers=self._headers(),
            json={"name": name},
            timeout=self._timeout_s,
        )
        if resp.status_code not in (200, 201):
            detail = ""
            try:
                detail = _format_cf_errors(resp.json())
            except Exception:
                detail = resp.text[:160]
            raise RuntimeError(f"D1 create HTTP {resp.status_code}: {detail}")
        body = resp.json()
        if not body.get("success", False):
            raise RuntimeError(f"D1 create error: {_format_cf_errors(body)}")
        result = body.get("result")
        return result if isinstance(result, dict) else {}


class CloudflareD1TraceStore:
    """Remote Cloudflare D1 implementation matching TraceStore's exact public interface."""

    def __init__(
        self,
        client: D1QueryProtocol,
        *,
        max_rows: int = 10000,
        spillover_client: Any = None,
        spillover_prefix: str = "archives/d1_spillover",
        spillover_threshold_mb: float = 400.0,
    ) -> None:
        self._client = client
        self._max_rows = max(0, int(max_rows))
        self._spillover_client = spillover_client
        self._spillover_prefix = spillover_prefix.strip("/") or "archives/d1_spillover"
        self._spillover_threshold_bytes = max(0, int(float(spillover_threshold_mb) * 1024 * 1024))
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._write_count = 0
        self._spillover_lock = threading.Lock()

    def _check_spillover_needed(self) -> bool:
        if self._spillover_client is None:
            return False
        if self._spillover_threshold_bytes > 0 and self._write_count % _SPILLOVER_SIZE_CHECK_EVERY == 0:
            if hasattr(self._client, "get_database_info"):
                try:
                    info = self._client.get_database_info()
                    file_size = int(info.get("file_size") or 0)
                    if file_size >= self._spillover_threshold_bytes:
                        return True
                except Exception as exc:
                    log_event("telemetry", "d1_size_check_failed", level=logging.WARNING, error=str(exc)[:140])
        if self._max_rows > 0:
            rows = self._client.query("SELECT COUNT(*) AS cnt FROM traces")
            if rows and int(rows[0]["cnt"]) > self._max_rows:
                return True
        return False

    def spillover_oldest_to_r2(self, *, trace_batch: int = 50, event_batch: int = 100) -> dict[str, Any]:
        """Safely archive oldest D1 rows into R2 NDJSON before deleting them from D1."""
        if self._spillover_client is None:
            return {"spilled": False, "reason": "no_spillover_client"}
        with self._spillover_lock:
            self._ensure_schema()
            old_traces = self._client.query(
                "SELECT * FROM traces ORDER BY created_at ASC, trace_id ASC LIMIT ?",
                [max(1, int(trace_batch))],
            )
            trace_ids = [str(r["trace_id"]) for r in old_traces if r.get("trace_id")]
            old_spans: list[dict[str, Any]] = []
            for start in range(0, len(trace_ids), _ID_CHUNK_SIZE):
                chunk = trace_ids[start : start + _ID_CHUNK_SIZE]
                ph = ",".join("?" for _ in chunk)
                old_spans.extend(
                    self._client.query(
                        f"SELECT * FROM trace_spans WHERE trace_id IN ({ph}) ORDER BY trace_id ASC, start_offset_ms ASC",
                        chunk,
                    )
                )
            old_events = self._client.query(
                "SELECT * FROM component_events ORDER BY created_at ASC, event_id ASC LIMIT ?",
                [max(1, int(event_batch))],
            )
            event_ids = [str(r["event_id"]) for r in old_events if r.get("event_id")]
            if not trace_ids and not event_ids:
                return {"spilled": False, "reason": "empty"}

            lines: list[str] = []
            for row in old_traces:
                lines.append(json.dumps({"kind": "trace", "row": row}, ensure_ascii=False, default=str))
            for row in old_spans:
                lines.append(json.dumps({"kind": "span", "row": row}, ensure_ascii=False, default=str))
            for row in old_events:
                lines.append(json.dumps({"kind": "event", "row": row}, ensure_ascii=False, default=str))
            payload = ("\n".join(lines) + "\n").encode("utf-8")

            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            key = f"{self._spillover_prefix}/{stamp}_{uuid.uuid4().hex[:8]}.jsonl"
            res = self._spillover_client.put_object(
                key,
                payload,
                content_type="application/x-ndjson",
                cache_control="private, no-store",
                metadata={
                    "traces": str(len(trace_ids)),
                    "spans": str(len(old_spans)),
                    "events": str(len(event_ids)),
                },
                if_none_match="*",
            )
            if not res.get("stored"):
                raise RuntimeError(f"R2 spillover upload failed for {key}")

            deleted = self.delete_exported_rows(trace_ids=trace_ids, event_ids=event_ids)
            log_event(
                "telemetry",
                "d1_emergency_spillover",
                level=logging.WARNING,
                r2_key=key,
                traces=len(trace_ids),
                spans=len(old_spans),
                events=len(event_ids),
                size_bytes=len(payload),
            )
            return {
                "spilled": True,
                "r2_key": key,
                "traces": len(trace_ids),
                "spans": len(old_spans),
                "events": len(event_ids),
                "deleted": deleted,
            }

    def export_rows_up_to(self, cutoff_iso: str, *, page_size: int = 200) -> dict[str, list[dict[str, Any]]]:
        """Export all traces, spans, and events with created_at <= cutoff_iso plus all baselines."""
        self._ensure_schema()
        limit = max(1, min(int(page_size), 500))

        traces: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self._client.query(
                "SELECT * FROM traces WHERE created_at <= ? ORDER BY created_at ASC, trace_id ASC LIMIT ? OFFSET ?",
                [cutoff_iso, limit, offset],
            )
            if not page:
                break
            traces.extend(page)
            if len(page) < limit:
                break
            offset += len(page)

        trace_ids = [str(r["trace_id"]) for r in traces if r.get("trace_id")]
        spans: list[dict[str, Any]] = []
        for start in range(0, len(trace_ids), _ID_CHUNK_SIZE):
            chunk = trace_ids[start : start + _ID_CHUNK_SIZE]
            ph = ",".join("?" for _ in chunk)
            spans.extend(
                self._client.query(
                    f"SELECT * FROM trace_spans WHERE trace_id IN ({ph}) ORDER BY trace_id ASC, start_offset_ms ASC, span_id ASC",
                    chunk,
                )
            )

        events: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self._client.query(
                "SELECT * FROM component_events WHERE created_at <= ? ORDER BY created_at ASC, event_id ASC LIMIT ? OFFSET ?",
                [cutoff_iso, limit, offset],
            )
            if not page:
                break
            events.extend(page)
            if len(page) < limit:
                break
            offset += len(page)

        baselines = self._client.query("SELECT * FROM baseline_snapshots ORDER BY created_at ASC, baseline_id ASC")
        return {"traces": traces, "spans": spans, "events": events, "baselines": baselines}

    def delete_exported_rows(
        self,
        *,
        trace_ids: list[str],
        event_ids: list[str],
        baseline_ids: list[str] | None = None,
    ) -> dict[str, int]:
        """Surgically delete only exact verified IDs from D1 in <= 50-ID chunks."""
        self._ensure_schema()
        for start in range(0, len(trace_ids), _ID_CHUNK_SIZE):
            chunk = trace_ids[start : start + _ID_CHUNK_SIZE]
            ph = ",".join("?" for _ in chunk)
            self._client.query(f"DELETE FROM trace_spans WHERE trace_id IN ({ph})", chunk)
            self._client.query(f"DELETE FROM traces WHERE trace_id IN ({ph})", chunk)
        for start in range(0, len(event_ids), _ID_CHUNK_SIZE):
            chunk = event_ids[start : start + _ID_CHUNK_SIZE]
            ph = ",".join("?" for _ in chunk)
            self._client.query(f"DELETE FROM component_events WHERE event_id IN ({ph})", chunk)
        deleted_baselines = 0
        if baseline_ids:
            for start in range(0, len(baseline_ids), _ID_CHUNK_SIZE):
                chunk = baseline_ids[start : start + _ID_CHUNK_SIZE]
                ph = ",".join("?" for _ in chunk)
                self._client.query(f"DELETE FROM baseline_snapshots WHERE baseline_id IN ({ph})", chunk)
                deleted_baselines += len(chunk)
        try:
            self._client.query("PRAGMA optimize")
        except Exception:
            pass
        return {
            "traces": len(trace_ids),
            "events": len(event_ids),
            "baselines": deleted_baselines,
        }

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            self._client.query(TRACES_TABLE_DDL)
            cols = self._client.query("PRAGMA table_info(traces)")
            existing = {str(r.get("name")) for r in cols}
            for col_name, col_def in TRACE_EXTRA_COLUMNS:
                if col_name not in existing:
                    self._client.query(f"ALTER TABLE traces ADD COLUMN {col_name} {col_def}")
            self._client.query(SPANS_TABLE_DDL)
            self._client.query(EVENTS_TABLE_DDL)
            self._client.query(BASELINES_TABLE_DDL)
            for ddl in INDEX_DDLS:
                self._client.query(ddl)
            self._schema_ready = True

    def _maybe_prune_traces(self) -> None:
        if self._max_rows <= 0 and self._spillover_client is None:
            return
        self._write_count += 1
        if self._write_count % _PRUNE_EVERY_N_WRITES != 0:
            return
        if self._spillover_client is not None:
            if self._check_spillover_needed():
                try:
                    self.spillover_oldest_to_r2()
                except Exception as exc:
                    # NEVER silently drop data if R2 spillover fails.
                    log_event("telemetry", "d1_spillover_failed_preserving_rows", level=logging.ERROR, error=str(exc)[:160])
            return
        rows = self._client.query("SELECT COUNT(*) AS cnt FROM traces")
        total = int(rows[0]["cnt"]) if rows else 0
        if total <= self._max_rows:
            return
        excess = min(total - self._max_rows, 50)
        old_rows = self._client.query(
            "SELECT trace_id FROM traces ORDER BY created_at ASC LIMIT ?",
            [excess],
        )
        old_ids = [str(r["trace_id"]) for r in old_rows if r.get("trace_id")]
        if old_ids:
            placeholders = ",".join("?" for _ in old_ids)
            self._client.query(f"DELETE FROM trace_spans WHERE trace_id IN ({placeholders})", old_ids)
            self._client.query(f"DELETE FROM traces WHERE trace_id IN ({placeholders})", old_ids)

    def _maybe_prune_events(self) -> None:
        if self._max_rows <= 0 and self._spillover_client is None:
            return
        self._write_count += 1
        if self._write_count % _PRUNE_EVERY_N_WRITES != 0:
            return
        if self._spillover_client is not None:
            if self._check_spillover_needed():
                try:
                    self.spillover_oldest_to_r2()
                except Exception as exc:
                    log_event("telemetry", "d1_spillover_failed_preserving_rows", level=logging.ERROR, error=str(exc)[:160])
            return
        cap = self._max_rows * 2
        rows = self._client.query("SELECT COUNT(*) AS cnt FROM component_events")
        total = int(rows[0]["cnt"]) if rows else 0
        if total <= cap:
            return
        excess = min(total - cap, 100)
        self._client.query(
            """
            DELETE FROM component_events WHERE event_id IN (
                SELECT event_id FROM component_events ORDER BY created_at ASC LIMIT ?
            )
            """,
            [excess],
        )

    def save(self, trace: TelemetryTrace) -> None:
        self._ensure_schema()
        router_ms, gate_ms, guard_ms, rag_ms, exec_ms = extract_stage_timings(trace)
        self._client.query(
            """
            INSERT OR REPLACE INTO traces (
                trace_id, created_at, query, plan, stop_reason,
                wall_ms, under_sla, blocked, calibrated_conf, total_equiv_usd, payload_json,
                request_id, session_id, environment, run_tag, router_model,
                input_mode, policy_mode, llm_calls, total_tokens,
                verified, escalated, hedged, skipped_clef,
                router_wall_ms, gate_wall_ms, guard_wall_ms, rag_wall_ms, exec_wall_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                trace.trace_id,
                trace.created_at,
                trace.query,
                trace.plan.value,
                trace.stop_reason,
                trace.wall_ms,
                int(trace.under_sla),
                int(trace.blocked),
                trace.confidence.calibrated,
                trace.cost.total_equiv_usd,
                trace.model_dump_json(),
                trace.request_id,
                trace.session_id,
                trace.environment,
                trace.run_tag,
                trace.router_model,
                trace.input_mode.value,
                trace.policy_mode.value,
                trace.llm_calls,
                trace.total_tokens,
                int(trace.verified),
                int(trace.escalated),
                int(trace.hedged),
                int(trace.signals.skipped_clef),
                router_ms,
                gate_ms,
                guard_ms,
                rag_ms,
                exec_ms,
            ],
        )
        self._client.query("DELETE FROM trace_spans WHERE trace_id = ?", [trace.trace_id])
        spans = trace.spans
        for start in range(0, len(spans), _SPAN_CHUNK_SIZE):
            chunk = spans[start : start + _SPAN_CHUNK_SIZE]
            placeholders = ", ".join("(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)" for _ in chunk)
            params: list[Any] = []
            for sp in chunk:
                params.extend(
                    [
                        sp.span_id,
                        trace.trace_id,
                        sp.request_id or trace.request_id,
                        sp.parent_span_id,
                        sp.component,
                        sp.operation,
                        sp.started_at,
                        sp.start_offset_ms,
                        sp.duration_ms,
                        sp.status,
                        json.dumps(redact_dict(sp.attributes), ensure_ascii=False, default=str),
                        sp.error,
                    ]
                )
            self._client.query(
                f"""
                INSERT OR REPLACE INTO trace_spans (
                    span_id, trace_id, request_id, parent_span_id, component, operation,
                    started_at, start_offset_ms, duration_ms, status, attributes_json, error
                ) VALUES {placeholders}
                """,
                params,
            )
        self._maybe_prune_traces()

    def save_event(self, event: ComponentEvent) -> None:
        self._ensure_schema()
        safe_attrs = redact_dict(event.attributes)
        self._client.query(
            """
            INSERT OR REPLACE INTO component_events (
                event_id, created_at, request_id, trace_id, session_id,
                environment, run_tag, component, operation, status, duration_ms,
                attributes_json, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                event.event_id,
                event.created_at,
                event.request_id,
                event.trace_id,
                event.session_id,
                event.environment,
                event.run_tag,
                event.component,
                event.operation,
                event.status,
                round(float(event.duration_ms), 2),
                json.dumps(safe_attrs, ensure_ascii=False, default=str),
                event.error,
            ],
        )
        self._maybe_prune_events()

    def list_recent(
        self,
        limit: int = 30,
        *,
        environment: str | None = None,
        run_tag: str | None = None,
        plan: str | None = None,
        router_model: str | None = None,
        request_id: str | None = None,
        blocked: bool | None = None,
        under_sla: bool | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_schema()
        where, params = build_trace_where(
            environment=environment,
            run_tag=run_tag,
            plan=plan,
            router_model=router_model,
            request_id=request_id,
            blocked=blocked,
            under_sla=under_sla,
            since=since,
            until=until,
        )
        params.append(limit)
        return self._client.query(
            f"""
            SELECT trace_id, created_at, query, plan, stop_reason, wall_ms, under_sla, blocked,
                   calibrated_conf, total_equiv_usd, request_id, environment, run_tag,
                   router_model, input_mode, verified, escalated, hedged, skipped_clef,
                   total_tokens, router_wall_ms
            FROM traces
            {where}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            params,
        )

    def get(self, trace_id: str) -> TelemetryTrace | None:
        self._ensure_schema()
        rows = self._client.query("SELECT payload_json FROM traces WHERE trace_id = ?", [trace_id])
        if not rows:
            return None
        return TelemetryTrace.model_validate(json.loads(rows[0]["payload_json"]))

    def get_spans(self, trace_id: str) -> list[TraceSpan]:
        self._ensure_schema()
        rows = self._client.query(
            """
            SELECT span_id, parent_span_id, trace_id, request_id, component, operation,
                   started_at, start_offset_ms, duration_ms, status, attributes_json, error
            FROM trace_spans
            WHERE trace_id = ?
            ORDER BY start_offset_ms ASC, span_id ASC
            """,
            [trace_id],
        )
        return [
            TraceSpan(
                span_id=str(r["span_id"]),
                parent_span_id=r.get("parent_span_id"),
                trace_id=str(r["trace_id"]),
                request_id=str(r.get("request_id") or ""),
                component=str(r["component"]),
                operation=str(r["operation"]),
                started_at=str(r["started_at"]),
                start_offset_ms=float(r["start_offset_ms"]),
                duration_ms=float(r["duration_ms"]),
                status=r["status"],
                attributes=json.loads(r.get("attributes_json") or "{}"),
                error=r.get("error"),
            )
            for r in rows
        ]

    def list_traces_full(
        self,
        *,
        limit: int = 5000,
        environment: str | None = None,
        run_tag: str | None = None,
        router_model: str | None = None,
        input_mode: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[TelemetryTrace]:
        self._ensure_schema()
        where, params = build_trace_where(
            environment=environment,
            run_tag=run_tag,
            router_model=router_model,
            input_mode=input_mode,
            since=since,
            until=until,
        )
        params.append(limit)
        rows = self._client.query(
            f"SELECT payload_json FROM traces {where} ORDER BY created_at DESC LIMIT ?",
            params,
        )
        return [TelemetryTrace.model_validate(json.loads(r["payload_json"])) for r in rows]

    def list_events(
        self,
        *,
        limit: int = 100,
        component: str | None = None,
        operation: str | None = None,
        request_id: str | None = None,
        environment: str | None = None,
        run_tag: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[ComponentEvent]:
        self._ensure_schema()
        where, params = build_event_where(
            component=component,
            operation=operation,
            request_id=request_id,
            environment=environment,
            run_tag=run_tag,
            since=since,
            until=until,
        )
        params.append(limit)
        rows = self._client.query(
            f"""
            SELECT event_id, created_at, request_id, trace_id, session_id,
                   environment, run_tag, component, operation, status, duration_ms,
                   attributes_json, error
            FROM component_events
            {where}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            params,
        )
        return [
            ComponentEvent(
                event_id=str(r["event_id"]),
                created_at=str(r["created_at"]),
                request_id=str(r.get("request_id") or ""),
                trace_id=str(r.get("trace_id") or ""),
                session_id=str(r.get("session_id") or ""),
                environment=str(r.get("environment") or "local"),
                run_tag=str(r.get("run_tag") or ""),
                component=str(r["component"]),
                operation=str(r["operation"]),
                status=r["status"],
                duration_ms=float(r["duration_ms"]),
                attributes=json.loads(r.get("attributes_json") or "{}"),
                error=r.get("error"),
            )
            for r in rows
        ]

    def save_baseline(self, snapshot: BaselineSnapshot) -> None:
        self._ensure_schema()
        self._client.query(
            """
            INSERT OR REPLACE INTO baseline_snapshots (
                baseline_id, name, created_at, environment, run_tag, router_model, n_traces, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                snapshot.baseline_id,
                snapshot.name,
                snapshot.created_at,
                snapshot.environment,
                snapshot.run_tag,
                snapshot.router_model,
                snapshot.n_traces,
                snapshot.model_dump_json(),
            ],
        )

    def list_baselines(self, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_schema()
        return self._client.query(
            """
            SELECT baseline_id, name, created_at, environment, run_tag, router_model, n_traces
            FROM baseline_snapshots
            ORDER BY created_at DESC
            LIMIT ?
            """,
            [limit],
        )

    def get_baseline(self, baseline_id: str) -> BaselineSnapshot | None:
        self._ensure_schema()
        rows = self._client.query(
            "SELECT payload_json FROM baseline_snapshots WHERE baseline_id = ?",
            [baseline_id],
        )
        if not rows:
            return None
        return BaselineSnapshot.model_validate(json.loads(rows[0]["payload_json"]))

    def counts(self) -> dict[str, int]:
        self._ensure_schema()
        return {
            "traces": int((self._client.query("SELECT COUNT(*) AS cnt FROM traces") or [{"cnt": 0}])[0]["cnt"]),
            "spans": int((self._client.query("SELECT COUNT(*) AS cnt FROM trace_spans") or [{"cnt": 0}])[0]["cnt"]),
            "events": int((self._client.query("SELECT COUNT(*) AS cnt FROM component_events") or [{"cnt": 0}])[0]["cnt"]),
            "baselines": int((self._client.query("SELECT COUNT(*) AS cnt FROM baseline_snapshots") or [{"cnt": 0}])[0]["cnt"]),
        }


class HybridTraceStore:
    """Writes locally for 0ms overhead, replicates to Cloudflare D1, and reads unified D1 first."""

    def __init__(
        self,
        local: TraceStore,
        remote: CloudflareD1TraceStore,
        *,
        database_id: str = "",
        sync_write: bool = False,
        max_queue: int = 2000,
    ) -> None:
        self._local = local
        self._remote = remote
        self._database_id = database_id
        self._sync_write = bool(sync_write)
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._stats_lock = threading.Lock()
        self._healthy = True
        self._write_errors = 0
        self._read_fallbacks = 0
        self._last_error = ""
        self._worker: threading.Thread | None = None
        if not self._sync_write:
            self._worker = threading.Thread(target=self._run_writer, name="kairo-d1-writer", daemon=True)
            self._worker.start()

    def _record_ok(self) -> None:
        with self._stats_lock:
            self._healthy = True

    def _record_write_error(self, err: str) -> None:
        with self._stats_lock:
            self._healthy = False
            self._write_errors += 1
            self._last_error = err[:180]

    def _record_read_fallback(self, op: str, err: str) -> None:
        with self._stats_lock:
            self._healthy = False
            self._read_fallbacks += 1
            self._last_error = err[:180]
        log_event("telemetry", "d1_read_fallback", level=logging.WARNING, operation=op, error=err[:160])

    def _write_remote_with_retry(self, kind: str, obj: Any) -> bool:
        for attempt in range(2):
            try:
                if kind == "trace":
                    self._remote.save(obj)
                elif kind == "event":
                    self._remote.save_event(obj)
                elif kind == "baseline":
                    self._remote.save_baseline(obj)
                self._record_ok()
                return True
            except Exception as exc:
                if attempt == 0:
                    time.sleep(0.25)
                    continue
                err = f"{type(exc).__name__}: {exc}"
                self._record_write_error(err)
                log_event("telemetry", "d1_write_failed", level=logging.WARNING, kind=kind, error=err[:160])
                return False
        return False

    def _run_writer(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, obj = item
                self._write_remote_with_retry(kind, obj)
            finally:
                self._queue.task_done()

    def _enqueue(self, kind: str, obj: Any) -> None:
        if self._sync_write:
            self._write_remote_with_retry(kind, obj)
            return
        try:
            self._queue.put_nowait((kind, obj))
        except queue.Full:
            self._record_write_error("d1_write_queue_full")
            log_event("telemetry", "d1_write_queue_full", level=logging.WARNING, kind=kind)

    def save(self, trace: TelemetryTrace) -> None:
        self._local.save(trace)
        self._enqueue("trace", trace)

    def save_event(self, event: ComponentEvent) -> None:
        self._local.save_event(event)
        self._enqueue("event", event)

    def save_baseline(self, snapshot: BaselineSnapshot) -> None:
        self._local.save_baseline(snapshot)
        # Baselines are low-volume and important: always replicate synchronously with graceful fallback.
        self._write_remote_with_retry("baseline", snapshot)

    def flush(self, timeout_s: float = 10.0) -> bool:
        if self._sync_write or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(timeout=remaining)
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        self.flush(timeout_s=timeout_s)
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=max(0.5, timeout_s))

    def list_recent(self, limit: int = 30, **kwargs: Any) -> list[dict[str, Any]]:
        try:
            rows = self._remote.list_recent(limit=limit, **kwargs)
            self._record_ok()
            return rows
        except Exception as exc:
            self._record_read_fallback("list_recent", f"{type(exc).__name__}: {exc}")
            return self._local.list_recent(limit=limit, **kwargs)

    def get(self, trace_id: str) -> TelemetryTrace | None:
        try:
            tr = self._remote.get(trace_id)
            self._record_ok()
            if tr is not None:
                return tr
            return self._local.get(trace_id)
        except Exception as exc:
            self._record_read_fallback("get", f"{type(exc).__name__}: {exc}")
            return self._local.get(trace_id)

    def get_spans(self, trace_id: str) -> list[TraceSpan]:
        try:
            spans = self._remote.get_spans(trace_id)
            self._record_ok()
            if spans:
                return spans
            return self._local.get_spans(trace_id)
        except Exception as exc:
            self._record_read_fallback("get_spans", f"{type(exc).__name__}: {exc}")
            return self._local.get_spans(trace_id)

    def list_traces_full(self, **kwargs: Any) -> list[TelemetryTrace]:
        try:
            rows = self._remote.list_traces_full(**kwargs)
            self._record_ok()
            return rows
        except Exception as exc:
            self._record_read_fallback("list_traces_full", f"{type(exc).__name__}: {exc}")
            return self._local.list_traces_full(**kwargs)

    def list_events(self, **kwargs: Any) -> list[ComponentEvent]:
        try:
            rows = self._remote.list_events(**kwargs)
            self._record_ok()
            return rows
        except Exception as exc:
            self._record_read_fallback("list_events", f"{type(exc).__name__}: {exc}")
            return self._local.list_events(**kwargs)

    def list_baselines(self, limit: int = 50) -> list[dict[str, Any]]:
        try:
            rows = self._remote.list_baselines(limit=limit)
            self._record_ok()
            return rows
        except Exception as exc:
            self._record_read_fallback("list_baselines", f"{type(exc).__name__}: {exc}")
            return self._local.list_baselines(limit=limit)

    def get_baseline(self, baseline_id: str) -> BaselineSnapshot | None:
        try:
            snap = self._remote.get_baseline(baseline_id)
            self._record_ok()
            if snap is not None:
                return snap
            return self._local.get_baseline(baseline_id)
        except Exception as exc:
            self._record_read_fallback("get_baseline", f"{type(exc).__name__}: {exc}")
            return self._local.get_baseline(baseline_id)

    def counts(self) -> dict[str, int]:
        try:
            c = self._remote.counts()
            self._record_ok()
            return c
        except Exception as exc:
            self._record_read_fallback("counts", f"{type(exc).__name__}: {exc}")
            return self._local.counts()

    def sync_local_to_remote(self, *, limit: int = 10000) -> dict[str, Any]:
        traces = self._local.list_traces_full(limit=limit)
        events = self._local.list_events(limit=max(limit * 2, 1000))
        baseline_meta = self._local.list_baselines(limit=500)

        synced_traces = 0
        synced_spans = 0
        synced_events = 0
        synced_baselines = 0
        errors = 0

        for tr in traces:
            if not tr.spans:
                tr.spans = self._local.get_spans(tr.trace_id)
            if self._write_remote_with_retry("trace", tr):
                synced_traces += 1
                synced_spans += len(tr.spans)
            else:
                errors += 1

        for ev in events:
            if self._write_remote_with_retry("event", ev):
                synced_events += 1
            else:
                errors += 1

        for meta in baseline_meta:
            snap = self._local.get_baseline(str(meta["baseline_id"]))
            if snap is None:
                continue
            if self._write_remote_with_retry("baseline", snap):
                synced_baselines += 1
            else:
                errors += 1

        return {
            "synced": True,
            "traces": synced_traces,
            "spans": synced_spans,
            "events": synced_events,
            "baselines": synced_baselines,
            "errors": errors,
        }

    def backend_info(self) -> dict[str, Any]:
        with self._stats_lock:
            healthy = self._healthy
            write_errors = self._write_errors
            read_fallbacks = self._read_fallbacks
            last_error = self._last_error
        masked_db = self._database_id[:8] + "..." if len(self._database_id) > 12 else self._database_id
        return {
            "mode": "d1_hybrid",
            "d1_configured": True,
            "d1_healthy": healthy,
            "database_id": masked_db,
            "sync_write": self._sync_write,
            "pending_writes": self._queue.qsize(),
            "write_errors": write_errors,
            "read_fallbacks": read_fallbacks,
            "last_error": last_error,
        }


def create_trace_store(
    settings: Settings,
    *,
    sync_write: bool | None = None,
    langsmith_bridge: Any = None,
) -> Any:
    """Create the configured telemetry store: Hybrid D1+SQLite when configured, else local SQLite."""
    from app.telemetry.langsmith import LangSmithMirrorStore

    local = TraceStore(settings.trace_db_path, max_rows=settings.kairo_trace_max_rows)
    requested = settings.kairo_telemetry_backend.strip().lower()
    if settings.resolved_telemetry_backend == "d1" and settings.d1_configured:
        client = CloudflareD1Client(
            account_id=settings.cloudflare_account_id,
            api_token=settings.resolved_d1_api_token,
            database_id=settings.cloudflare_d1_database_id,
            timeout_s=settings.kairo_d1_timeout_s,
        )
        spillover_client: Any = None
        if settings.r2_configured:
            from app.media.r2_store import CloudflareR2Client

            spillover_client = CloudflareR2Client(
                endpoint_url=settings.resolved_r2_endpoint,
                bucket=settings.cloudflare_r2_bucket,
                access_key_id=settings.cloudflare_r2_access_key_id,
                secret_access_key=settings.cloudflare_r2_secret_access_key,
                region=settings.cloudflare_r2_region,
                timeout_s=settings.kairo_r2_timeout_s,
            )
        remote = CloudflareD1TraceStore(
            client,
            max_rows=settings.kairo_trace_max_rows,
            spillover_client=spillover_client,
            spillover_threshold_mb=settings.kairo_d1_spillover_mb,
        )
        use_sync = settings.kairo_d1_sync_write if sync_write is None else bool(sync_write)
        store: Any = HybridTraceStore(
            local=local,
            remote=remote,
            database_id=settings.cloudflare_d1_database_id,
            sync_write=use_sync,
        )
        log_event(
            "telemetry",
            "store_initialized",
            mode="d1_hybrid",
            sync_write=use_sync,
            database_id=store.backend_info()["database_id"],
        )
        if langsmith_bridge is not None and langsmith_bridge.enabled:
            return LangSmithMirrorStore(store, langsmith_bridge)
        return store

    if requested == "d1" and not settings.d1_configured:
        log_event(
            "telemetry",
            "d1_not_configured_fallback_sqlite",
            level=logging.WARNING,
            reason="Missing CLOUDFLARE_D1_DATABASE_ID or Cloudflare D1 API token",
        )
    else:
        log_event("telemetry", "store_initialized", mode="sqlite", db_path=str(settings.trace_db_path))
    if langsmith_bridge is not None and langsmith_bridge.enabled:
        return LangSmithMirrorStore(local, langsmith_bridge)
    return local
