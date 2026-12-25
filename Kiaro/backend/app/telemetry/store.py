"""Thread-safe SQLite store for KAIRO traces, hierarchical spans, component events, and baselines."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

from app.contracts import (
    BaselineSnapshot,
    ComponentEvent,
    TelemetryTrace,
    TraceSpan,
)
from app.telemetry.logging import redact_dict

TRACE_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("request_id", "TEXT NOT NULL DEFAULT ''"),
    ("session_id", "TEXT NOT NULL DEFAULT ''"),
    ("environment", "TEXT NOT NULL DEFAULT 'local'"),
    ("run_tag", "TEXT NOT NULL DEFAULT ''"),
    ("router_model", "TEXT NOT NULL DEFAULT ''"),
    ("input_mode", "TEXT NOT NULL DEFAULT 'text'"),
    ("policy_mode", "TEXT NOT NULL DEFAULT 'auto'"),
    ("llm_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("total_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("verified", "INTEGER NOT NULL DEFAULT 0"),
    ("escalated", "INTEGER NOT NULL DEFAULT 0"),
    ("hedged", "INTEGER NOT NULL DEFAULT 0"),
    ("skipped_clef", "INTEGER NOT NULL DEFAULT 0"),
    ("router_wall_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("gate_wall_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("guard_wall_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("rag_wall_ms", "REAL NOT NULL DEFAULT 0.0"),
    ("exec_wall_ms", "REAL NOT NULL DEFAULT 0.0"),
)
_TRACE_EXTRA_COLUMNS = TRACE_EXTRA_COLUMNS

TRACES_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    query TEXT NOT NULL,
    plan TEXT NOT NULL,
    stop_reason TEXT NOT NULL,
    wall_ms REAL NOT NULL,
    under_sla INTEGER NOT NULL,
    blocked INTEGER NOT NULL,
    calibrated_conf REAL NOT NULL,
    total_equiv_usd REAL NOT NULL,
    payload_json TEXT NOT NULL
)
""".strip()

SPANS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS trace_spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    request_id TEXT NOT NULL DEFAULT '',
    parent_span_id TEXT,
    component TEXT NOT NULL,
    operation TEXT NOT NULL,
    started_at TEXT NOT NULL,
    start_offset_ms REAL NOT NULL,
    duration_ms REAL NOT NULL,
    status TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    error TEXT
)
""".strip()

EVENTS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS component_events (
    event_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    request_id TEXT NOT NULL DEFAULT '',
    trace_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    environment TEXT NOT NULL DEFAULT 'local',
    run_tag TEXT NOT NULL DEFAULT '',
    component TEXT NOT NULL,
    operation TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    attributes_json TEXT NOT NULL,
    error TEXT
)
""".strip()

BASELINES_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS baseline_snapshots (
    baseline_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    environment TEXT NOT NULL,
    run_tag TEXT NOT NULL DEFAULT '',
    router_model TEXT NOT NULL DEFAULT '',
    n_traces INTEGER NOT NULL,
    payload_json TEXT NOT NULL
)
""".strip()

INDEX_DDLS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_traces_env_tag ON traces(environment, run_tag, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_traces_router ON traces(router_model)",
    "CREATE INDEX IF NOT EXISTS idx_traces_request ON traces(request_id)",
    "CREATE INDEX IF NOT EXISTS idx_spans_trace ON trace_spans(trace_id)",
    "CREATE INDEX IF NOT EXISTS idx_spans_comp_op ON trace_spans(component, operation)",
    "CREATE INDEX IF NOT EXISTS idx_events_created ON component_events(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_events_comp_op ON component_events(component, operation)",
    "CREATE INDEX IF NOT EXISTS idx_events_request ON component_events(request_id)",
)


def extract_stage_timings(trace: TelemetryTrace) -> tuple[float, float, float, float, float]:
    """Derive router, gate, guard, rag, and exec wall times from spans with fallback to legacy fields."""
    router_ms = 0.0
    gate_ms = max(trace.gates.simple_latency_ms, trace.gates.web_latency_ms)
    guard_ms = float(trace.security.latency_ms or 0.0)
    rag_ms = 0.0
    exec_ms = 0.0

    for sp in trace.spans:
        key = f"{sp.component}.{sp.operation}"
        if key == "provider.clef.decision_route":
            router_ms = max(router_ms, sp.duration_ms)
        elif key == "routing.gates.evaluate":
            gate_ms = max(gate_ms, sp.duration_ms)
        elif key == "security.inspect_input":
            guard_ms = max(guard_ms, sp.duration_ms)
        elif key == "rag.retrieve":
            rag_ms = max(rag_ms, sp.duration_ms)
        elif key == "orchestrator.stage3_execute_plan":
            exec_ms = max(exec_ms, sp.duration_ms)

    if router_ms == 0.0:
        r_call = next((c for c in trace.calls if c.role == "router"), None)
        if r_call is not None:
            router_ms = float(r_call.wall_ms)
    if exec_ms == 0.0:
        exec_ms = float(
            sum(c.wall_ms for c in trace.calls if c.provider in ("groq", "openrouter") and c.role != "security_guard")
        )
    return (
        round(router_ms, 2),
        round(gate_ms, 2),
        round(guard_ms, 2),
        round(rag_ms, 2),
        round(exec_ms, 2),
    )


_extract_stage_timings = extract_stage_timings


def build_trace_where(
    *,
    environment: str | None = None,
    run_tag: str | None = None,
    plan: str | None = None,
    router_model: str | None = None,
    input_mode: str | None = None,
    request_id: str | None = None,
    blocked: bool | None = None,
    under_sla: bool | None = None,
    since: str | None = None,
    until: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if environment:
        clauses.append("environment = ?")
        params.append(environment)
    if run_tag:
        clauses.append("run_tag = ?")
        params.append(run_tag)
    if plan:
        clauses.append("plan = ?")
        params.append(plan)
    if router_model:
        clauses.append("router_model = ?")
        params.append(router_model)
    if input_mode:
        clauses.append("input_mode = ?")
        params.append(input_mode)
    if request_id:
        clauses.append("request_id = ?")
        params.append(request_id)
    if blocked is not None:
        clauses.append("blocked = ?")
        params.append(int(blocked))
    if under_sla is not None:
        clauses.append("under_sla = ?")
        params.append(int(under_sla))
    if since:
        clauses.append("created_at >= ?")
        params.append(since)
    if until:
        clauses.append("created_at <= ?")
        params.append(until)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def build_event_where(
    *,
    component: str | None = None,
    operation: str | None = None,
    request_id: str | None = None,
    environment: str | None = None,
    run_tag: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if component:
        clauses.append("component = ?")
        params.append(component)
    if operation:
        clauses.append("operation = ?")
        params.append(operation)
    if request_id:
        clauses.append("request_id = ?")
        params.append(request_id)
    if environment:
        clauses.append("environment = ?")
        params.append(environment)
    if run_tag:
        clauses.append("run_tag = ?")
        params.append(run_tag)
    if since:
        clauses.append("created_at >= ?")
        params.append(since)
    if until:
        clauses.append("created_at <= ?")
        params.append(until)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


class TraceStore:
    def __init__(self, db_path: Path, *, max_rows: int = 10000) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_rows = max(0, int(max_rows))
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> closing[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return closing(conn)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(TRACES_TABLE_DDL)
            existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(traces)").fetchall()}
            for col_name, col_def in TRACE_EXTRA_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE traces ADD COLUMN {col_name} {col_def}")

            conn.execute(SPANS_TABLE_DDL)
            conn.execute(EVENTS_TABLE_DDL)
            conn.execute(BASELINES_TABLE_DDL)
            for idx_ddl in INDEX_DDLS:
                conn.execute(idx_ddl)
            conn.commit()

    def _prune_traces_locked(self, conn: sqlite3.Connection) -> None:
        if self._max_rows <= 0:
            return
        total = int(conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0])
        if total <= self._max_rows:
            return
        excess = total - self._max_rows
        old_ids = [
            r[0]
            for r in conn.execute(
                "SELECT trace_id FROM traces ORDER BY created_at ASC LIMIT ?",
                (excess,),
            ).fetchall()
        ]
        if old_ids:
            placeholders = ",".join("?" for _ in old_ids)
            conn.execute(f"DELETE FROM trace_spans WHERE trace_id IN ({placeholders})", old_ids)
            conn.execute(f"DELETE FROM traces WHERE trace_id IN ({placeholders})", old_ids)

    def _prune_events_locked(self, conn: sqlite3.Connection) -> None:
        if self._max_rows <= 0:
            return
        cap = self._max_rows * 2
        total = int(conn.execute("SELECT COUNT(*) FROM component_events").fetchone()[0])
        if total <= cap:
            return
        excess = total - cap
        conn.execute(
            """
            DELETE FROM component_events WHERE event_id IN (
                SELECT event_id FROM component_events ORDER BY created_at ASC LIMIT ?
            )
            """,
            (excess,),
        )

    def save(self, trace: TelemetryTrace) -> None:
        router_ms, gate_ms, guard_ms, rag_ms, exec_ms = extract_stage_timings(trace)
        with self._lock, self._connect() as conn:
            conn.execute(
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
                (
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
                ),
            )
            conn.execute("DELETE FROM trace_spans WHERE trace_id = ?", (trace.trace_id,))
            if trace.spans:
                span_rows = [
                    (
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
                    )
                    for sp in trace.spans
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO trace_spans (
                        span_id, trace_id, request_id, parent_span_id, component, operation,
                        started_at, start_offset_ms, duration_ms, status, attributes_json, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    span_rows,
                )
            self._prune_traces_locked(conn)
            conn.commit()

    def save_event(self, event: ComponentEvent) -> None:
        safe_attrs = redact_dict(event.attributes)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO component_events (
                    event_id, created_at, request_id, trace_id, session_id,
                    environment, run_tag, component, operation, status, duration_ms,
                    attributes_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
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
                ),
            )
            self._prune_events_locked(conn)
            conn.commit()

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
        with self._lock, self._connect() as conn:
            rows = conn.execute(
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
            ).fetchall()
            return [dict(r) for r in rows]

    def get(self, trace_id: str) -> TelemetryTrace | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                return None
            return TelemetryTrace.model_validate(json.loads(row["payload_json"]))

    def get_spans(self, trace_id: str) -> list[TraceSpan]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT span_id, parent_span_id, trace_id, request_id, component, operation,
                       started_at, start_offset_ms, duration_ms, status, attributes_json, error
                FROM trace_spans
                WHERE trace_id = ?
                ORDER BY start_offset_ms ASC, span_id ASC
                """,
                (trace_id,),
            ).fetchall()
            return [
                TraceSpan(
                    span_id=r["span_id"],
                    parent_span_id=r["parent_span_id"],
                    trace_id=r["trace_id"],
                    request_id=r["request_id"],
                    component=r["component"],
                    operation=r["operation"],
                    started_at=r["started_at"],
                    start_offset_ms=float(r["start_offset_ms"]),
                    duration_ms=float(r["duration_ms"]),
                    status=r["status"],
                    attributes=json.loads(r["attributes_json"] or "{}"),
                    error=r["error"],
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
        where, params = build_trace_where(
            environment=environment,
            run_tag=run_tag,
            router_model=router_model,
            input_mode=input_mode,
            since=since,
            until=until,
        )
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM traces {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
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
        with self._lock, self._connect() as conn:
            rows = conn.execute(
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
            ).fetchall()
            return [
                ComponentEvent(
                    event_id=r["event_id"],
                    created_at=r["created_at"],
                    request_id=r["request_id"],
                    trace_id=r["trace_id"],
                    session_id=r["session_id"],
                    environment=r["environment"],
                    run_tag=r["run_tag"],
                    component=r["component"],
                    operation=r["operation"],
                    status=r["status"],
                    duration_ms=float(r["duration_ms"]),
                    attributes=json.loads(r["attributes_json"] or "{}"),
                    error=r["error"],
                )
                for r in rows
            ]

    def save_baseline(self, snapshot: BaselineSnapshot) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO baseline_snapshots (
                    baseline_id, name, created_at, environment, run_tag, router_model, n_traces, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.baseline_id,
                    snapshot.name,
                    snapshot.created_at,
                    snapshot.environment,
                    snapshot.run_tag,
                    snapshot.router_model,
                    snapshot.n_traces,
                    snapshot.model_dump_json(),
                ),
            )
            conn.commit()

    def list_baselines(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT baseline_id, name, created_at, environment, run_tag, router_model, n_traces
                FROM baseline_snapshots
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_baseline(self, baseline_id: str) -> BaselineSnapshot | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM baseline_snapshots WHERE baseline_id = ?",
                (baseline_id,),
            ).fetchone()
            if row is None:
                return None
            return BaselineSnapshot.model_validate(json.loads(row["payload_json"]))

    def counts(self) -> dict[str, int]:
        with self._lock, self._connect() as conn:
            return {
                "traces": int(conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]),
                "spans": int(conn.execute("SELECT COUNT(*) FROM trace_spans").fetchone()[0]),
                "events": int(conn.execute("SELECT COUNT(*) FROM component_events").fetchone()[0]),
                "baselines": int(conn.execute("SELECT COUNT(*) FROM baseline_snapshots").fetchone()[0]),
            }

    def flush(self, timeout_s: float = 5.0) -> bool:
        return True

    def backend_info(self) -> dict[str, Any]:
        return {
            "mode": "sqlite",
            "d1_configured": False,
            "d1_healthy": False,
            "db_path": str(self._db_path),
        }

    def sync_local_to_remote(self, *, limit: int = 10000) -> dict[str, Any]:
        return {"synced": False, "reason": "local_sqlite_only"}
