"""Agent-readable (non-zip) Cloudflare D1 + R2 archiver with verify-before-prune safety."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ROOT_DIR, Settings
from app.media.r2_store import CloudflareR2Client
from app.telemetry.d1_store import CloudflareD1Client, CloudflareD1TraceStore
from app.telemetry.store import (
    BASELINES_TABLE_DDL,
    EVENTS_TABLE_DDL,
    INDEX_DDLS,
    SPANS_TABLE_DDL,
    TRACE_EXTRA_COLUMNS,
    TRACES_TABLE_DDL,
)

D1_FREE_CAP_MB = 500.0
R2_FREE_CAP_GB = 10.0
SPILLOVER_PREFIX = "archives/d1_spillover"


def assert_within_snh_root(target: Path, *, snh_root: Path | None = None) -> Path:
    """Strictly reject any archive destination outside the SNH workspace root."""
    root = (snh_root or ROOT_DIR).resolve()
    resolved = Path(target).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Archive path must stay inside '{root}', got '{resolved}'")
    return resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return len(rows), _sha256_file(path)


def _read_index(out_root: Path) -> dict[str, Any]:
    idx_path = out_root / "index.json"
    if not idx_path.is_file():
        return {"archives": []}
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and isinstance(data.get("archives"), list) else {"archives": []}
    except Exception:
        return {"archives": []}


def _render_index_markdown(index_data: dict[str, Any]) -> str:
    lines = [
        "# KAIRO Archive Index",
        "",
        "Agent-readable, uncompressed snapshots of Cloudflare D1 telemetry and R2 media/audio assets.",
        "",
        "| Run ID | Cutoff (UTC) | Traces | Spans | Events | Baselines | R2 Files | R2 MB | Verified | Pruned | Path |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for entry in reversed(index_data.get("archives", [])):
        counts = entry.get("counts", {})
        lines.append(
            f"| `{entry.get('run_id', '')}` | `{entry.get('cutoff_utc', '')}` | "
            f"{counts.get('traces', 0)} | {counts.get('spans', 0)} | {counts.get('events', 0)} | "
            f"{counts.get('baselines', 0)} | {entry.get('r2_files', 0)} | {entry.get('r2_mb', 0.0):.2f} | "
            f"{'yes' if entry.get('verified') else 'no'} | {'yes' if entry.get('pruned') else 'no'} | "
            f"`{entry.get('relative_path', '')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    counts = manifest.get("counts", {})
    r2_info = manifest.get("r2", {})
    prune = manifest.get("prune") or {}
    lines = [
        f"# KAIRO Archive Snapshot `{manifest['run_id']}`",
        "",
        f"- **Created (UTC):** `{manifest['created_at']}`",
        f"- **Cutoff (UTC):** `{manifest['cutoff_utc']}`",
        f"- **Verified:** `{'YES' if manifest.get('verified') else 'NO'}`",
        f"- **Pruned Cloudflare:** `{'YES' if prune.get('executed') else 'NO'}`",
        "",
        "## D1 Telemetry Contents (`d1/`)",
        f"- `d1/traces.jsonl`: **{counts.get('traces', 0)}** rows",
        f"- `d1/spans.jsonl`: **{counts.get('spans', 0)}** rows",
        f"- `d1/events.jsonl`: **{counts.get('events', 0)}** rows",
        f"- `d1/baselines.jsonl`: **{counts.get('baselines', 0)}** rows",
        "- `d1/archive.sqlite`: portable queryable SQLite database (compatible with `establish_baseline.py inspect` / `diff`)",
        f"- **Merged R2 spillover batches:** {manifest.get('spillover_batches_merged', 0)}",
        "",
        "## R2 Media & Audio Contents (`r2/`)",
        f"- Downloaded objects: **{r2_info.get('file_count', 0)}** ({r2_info.get('total_bytes', 0) / (1024 * 1024):.2f} MB)",
        f"- `media/` images: {r2_info.get('media_files', 0)}",
        f"- `audio/` voice clips: {r2_info.get('audio_files', 0)}",
        f"- `spillover/` raw NDJSON backups: {r2_info.get('spillover_files', 0)}",
    ]
    if prune.get("executed"):
        d_del = prune.get("d1_deleted", {})
        lines.extend(
            [
                "",
                "## Pruning Audit",
                f"- D1 deleted: traces={d_del.get('traces', 0)}, events={d_del.get('events', 0)}, baselines={d_del.get('baselines', 0)}",
                f"- R2 objects deleted: {prune.get('r2_deleted', 0)}",
                f"- D1 file_size after prune: {prune.get('d1_file_size_after_bytes', 0)} bytes",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _build_archive_sqlite(
    db_path: Path,
    *,
    traces: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    events: list[dict[str, Any]],
    baselines: list[dict[str, Any]],
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(TRACES_TABLE_DDL)
        for col_name, col_def in TRACE_EXTRA_COLUMNS:
            conn.execute(f"ALTER TABLE traces ADD COLUMN {col_name} {col_def}")
        conn.execute(SPANS_TABLE_DDL)
        conn.execute(EVENTS_TABLE_DDL)
        conn.execute(BASELINES_TABLE_DDL)
        for idx_ddl in INDEX_DDLS:
            conn.execute(idx_ddl)

        for table, rows in (
            ("traces", traces),
            ("trace_spans", spans),
            ("component_events", events),
            ("baseline_snapshots", baselines),
        ):
            if not rows:
                continue
            table_cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            ph = ",".join("?" for _ in table_cols)
            col_sql = ",".join(table_cols)
            conn.executemany(
                f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({ph})",
                [[row.get(c) for c in table_cols] for row in rows],
            )
        conn.commit()


def _verify_staged_archive(
    stage_dir: Path,
    *,
    expected_counts: dict[str, int],
    jsonl_digests: dict[str, str],
    r2_files: list[dict[str, Any]],
) -> None:
    """Strictly verify SQLite row counts, JSONL validity/checksums, and R2 file hashes before pruning."""
    db_path = stage_dir / "d1" / "archive.sqlite"
    if not db_path.is_file():
        raise RuntimeError("Verification failed: missing d1/archive.sqlite")
    with closing(sqlite3.connect(str(db_path))) as conn:
        for table, key in (
            ("traces", "traces"),
            ("trace_spans", "spans"),
            ("component_events", "events"),
            ("baseline_snapshots", "baselines"),
        ):
            actual = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            expected = int(expected_counts[key])
            if actual != expected:
                raise RuntimeError(
                    f"Verification failed: SQLite table '{table}' count mismatch (actual={actual}, expected={expected})"
                )

    for key, filename in (
        ("traces", "traces.jsonl"),
        ("spans", "spans.jsonl"),
        ("events", "events.jsonl"),
        ("baselines", "baselines.jsonl"),
    ):
        jpath = stage_dir / "d1" / filename
        if not jpath.is_file():
            raise RuntimeError(f"Verification failed: missing d1/{filename}")
        if _sha256_file(jpath) != jsonl_digests[filename]:
            raise RuntimeError(f"Verification failed: checksum mismatch on d1/{filename}")
        line_count = 0
        with jpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                json.loads(line)
                line_count += 1
        if line_count != int(expected_counts[key]):
            raise RuntimeError(
                f"Verification failed: JSONL '{filename}' line count mismatch (actual={line_count}, expected={expected_counts[key]})"
            )

    for item in r2_files:
        fpath = stage_dir / item["local_path"]
        if not fpath.is_file():
            raise RuntimeError(f"Verification failed: missing R2 file '{item['local_path']}'")
        actual_size = fpath.stat().st_size
        if actual_size != int(item["size"]):
            raise RuntimeError(
                f"Verification failed: size mismatch for '{item['key']}' (actual={actual_size}, expected={item['size']})"
            )
        if _sha256_file(fpath) != item["sha256"]:
            raise RuntimeError(f"Verification failed: SHA-256 mismatch for '{item['key']}'")


def _build_clients(
    settings: Settings,
    *,
    d1_client: Any = None,
    r2_client: Any = None,
) -> tuple[Any, Any]:
    d1 = d1_client
    if d1 is None and settings.d1_configured:
        d1 = CloudflareD1Client(
            account_id=settings.cloudflare_account_id,
            api_token=settings.resolved_d1_api_token,
            database_id=settings.cloudflare_d1_database_id,
            timeout_s=max(15.0, settings.kairo_d1_timeout_s),
        )
    r2 = r2_client
    if r2 is None and settings.r2_configured:
        r2 = CloudflareR2Client(
            endpoint_url=settings.resolved_r2_endpoint,
            bucket=settings.cloudflare_r2_bucket,
            access_key_id=settings.cloudflare_r2_access_key_id,
            secret_access_key=settings.cloudflare_r2_secret_access_key,
            region=settings.cloudflare_r2_region,
            timeout_s=max(20.0, settings.kairo_r2_timeout_s),
        )
    return d1, r2


def get_cloud_usage(
    settings: Settings,
    *,
    out_dir: Path | None = None,
    snh_root: Path | None = None,
    d1_client: Any = None,
    r2_client: Any = None,
) -> dict[str, Any]:
    """Inspect live D1 size vs 500 MB cap, R2 size vs 10 GB cap, spillover files, and last archive age."""
    d1, r2 = _build_clients(settings, d1_client=d1_client, r2_client=r2_client)
    usage: dict[str, Any] = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "d1": {"configured": d1 is not None},
        "r2": {"configured": r2 is not None},
        "last_archive_at": None,
        "days_since_last_archive": None,
    }

    if d1 is not None:
        d1_store = CloudflareD1TraceStore(d1, max_rows=0)
        info = d1.get_database_info() if hasattr(d1, "get_database_info") else {}
        file_size = int(info.get("file_size") or 0)
        size_mb = round(file_size / (1024 * 1024), 3)
        usage["d1"] = {
            "configured": True,
            "name": info.get("name", ""),
            "file_size_bytes": file_size,
            "file_size_mb": size_mb,
            "cap_mb": D1_FREE_CAP_MB,
            "pct_of_cap": round((size_mb / D1_FREE_CAP_MB) * 100.0, 2),
            "counts": d1_store.counts(),
        }

    if r2 is not None:
        objs = r2.list_objects()
        media_prefix = f"{settings.kairo_r2_prefix.strip('/')}/"
        audio_prefix = f"{settings.kairo_r2_audio_prefix.strip('/')}/"
        spill_prefix = f"{SPILLOVER_PREFIX}/"
        total_bytes = 0
        media_bytes = 0
        media_count = 0
        audio_bytes = 0
        audio_count = 0
        spill_bytes = 0
        spill_count = 0
        other_bytes = 0
        other_count = 0
        for obj in objs:
            sz = int(obj.get("size") or 0)
            k = str(obj.get("key") or "")
            total_bytes += sz
            if k.startswith(media_prefix):
                media_bytes += sz
                media_count += 1
            elif k.startswith(audio_prefix):
                audio_bytes += sz
                audio_count += 1
            elif k.startswith(spill_prefix):
                spill_bytes += sz
                spill_count += 1
            else:
                other_bytes += sz
                other_count += 1
        total_gb = round(total_bytes / (1024 * 1024 * 1024), 5)
        usage["r2"] = {
            "configured": True,
            "bucket": settings.cloudflare_r2_bucket,
            "total_objects": len(objs),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 3),
            "total_gb": total_gb,
            "cap_gb": R2_FREE_CAP_GB,
            "pct_of_cap": round((total_gb / R2_FREE_CAP_GB) * 100.0, 3),
            "media": {"count": media_count, "bytes": media_bytes},
            "audio": {"count": audio_count, "bytes": audio_bytes},
            "spillover": {"count": spill_count, "bytes": spill_bytes},
            "other": {"count": other_count, "bytes": other_bytes},
        }

    target = assert_within_snh_root(out_dir or settings.kairo_archive_dir, snh_root=snh_root)
    idx = _read_index(target)
    if idx.get("archives"):
        last = idx["archives"][-1]
        last_ts = last.get("cutoff_utc") or last.get("created_at")
        if last_ts:
            usage["last_archive_at"] = last_ts
            try:
                dt = datetime.fromisoformat(str(last_ts).replace("Z", "+00:00"))
                usage["days_since_last_archive"] = round(
                    max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0), 2
                )
            except ValueError:
                pass
    return usage


def _should_trigger_auto(
    usage: dict[str, Any],
    *,
    d1_threshold_mb: float,
    r2_threshold_gb: float,
    cadence_days: int,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    d1 = usage.get("d1") or {}
    r2 = usage.get("r2") or {}
    if d1.get("configured") and float(d1.get("file_size_mb") or 0.0) >= float(d1_threshold_mb):
        reasons.append(f"d1_size_mb>={d1_threshold_mb}")
    if r2.get("configured") and float(r2.get("total_gb") or 0.0) >= float(r2_threshold_gb):
        reasons.append(f"r2_size_gb>={r2_threshold_gb}")
    if r2.get("configured") and int((r2.get("spillover") or {}).get("count") or 0) > 0:
        reasons.append("spillover_present")
    age = usage.get("days_since_last_archive")
    if age is None:
        reasons.append("no_prior_archive")
    elif float(age) >= float(cadence_days):
        reasons.append(f"cadence_days>={cadence_days}")
    return bool(reasons), reasons


def _dedupe_rows(rows: list[dict[str, Any]], pk: str) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get(pk) or "")
        if key:
            by_key[key] = row
    return sorted(
        by_key.values(),
        key=lambda r: (str(r.get("created_at") or r.get("started_at") or ""), str(r.get(pk) or "")),
    )


def run_archive_pipeline(
    settings: Settings,
    *,
    out_dir: Path | None = None,
    snh_root: Path | None = None,
    d1_client: Any = None,
    r2_client: Any = None,
    prune: bool = False,
    auto: bool = False,
    force: bool = False,
    d1_threshold_mb: float | None = None,
    r2_threshold_gb: float | None = None,
    cadence_days: int | None = None,
    prune_baselines: bool = False,
    cutoff_override: str | None = None,
) -> dict[str, Any]:
    """Download D1 + R2 into an uncompressed, agent-readable SNH subdirectory, verify, and optionally prune."""
    out_root = assert_within_snh_root(out_dir or settings.kairo_archive_dir, snh_root=snh_root)
    out_root.mkdir(parents=True, exist_ok=True)
    d1, r2 = _build_clients(settings, d1_client=d1_client, r2_client=r2_client)

    usage = get_cloud_usage(settings, out_dir=out_root, snh_root=snh_root, d1_client=d1, r2_client=r2)
    if auto and not force:
        triggered, reasons = _should_trigger_auto(
            usage,
            d1_threshold_mb=settings.kairo_archive_d1_threshold_mb if d1_threshold_mb is None else d1_threshold_mb,
            r2_threshold_gb=settings.kairo_archive_r2_threshold_gb if r2_threshold_gb is None else r2_threshold_gb,
            cadence_days=settings.kairo_archive_cadence_days if cadence_days is None else cadence_days,
        )
        if not triggered:
            return {"skipped": True, "reason": "below_thresholds", "usage": usage}
    else:
        reasons = ["manual_force" if force else "manual"]

    now_dt = datetime.now(timezone.utc)
    cutoff_utc = cutoff_override or now_dt.isoformat()
    run_id = now_dt.strftime("%Y-%m-%dT%H-%M-%SZ")
    final_dir = out_root / run_id
    if final_dir.exists():
        run_id = f"{run_id}_{now_dt.strftime('%f')[:3]}"
        final_dir = out_root / run_id
    stage_dir = out_root / f".staging_{run_id}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "d1").mkdir(parents=True, exist_ok=True)
    (stage_dir / "r2").mkdir(parents=True, exist_ok=True)

    try:
        # 1. Export live D1 rows <= cutoff_utc
        live_traces: list[dict[str, Any]] = []
        live_spans: list[dict[str, Any]] = []
        live_events: list[dict[str, Any]] = []
        live_baselines: list[dict[str, Any]] = []
        d1_store: CloudflareD1TraceStore | None = None
        if d1 is not None:
            d1_store = CloudflareD1TraceStore(d1, max_rows=0)
            exported = d1_store.export_rows_up_to(cutoff_utc)
            live_traces = exported["traces"]
            live_spans = exported["spans"]
            live_events = exported["events"]
            live_baselines = exported["baselines"]

        # 2. Download R2 media, audio, and any D1->R2 emergency spillover files
        r2_files: list[dict[str, Any]] = []
        spill_traces: list[dict[str, Any]] = []
        spill_spans: list[dict[str, Any]] = []
        spill_events: list[dict[str, Any]] = []
        spill_batches = 0
        media_count = 0
        audio_count = 0
        spill_file_count = 0
        total_r2_bytes = 0

        if r2 is not None:
            media_prefix = f"{settings.kairo_r2_prefix.strip('/')}/"
            audio_prefix = f"{settings.kairo_r2_audio_prefix.strip('/')}/"
            spill_prefix = f"{SPILLOVER_PREFIX}/"
            all_objs = r2.list_objects()
            for obj in all_objs:
                key = str(obj.get("key") or "")
                if not key or key.startswith("_healthcheck/"):
                    continue
                if not (key.startswith(media_prefix) or key.startswith(audio_prefix) or key.startswith(spill_prefix)):
                    continue
                fetched = r2.get_object(key)
                if fetched is None:
                    continue
                data, _ = fetched
                if key.startswith(spill_prefix):
                    rel_local = f"r2/spillover/{Path(key).name}"
                    spill_file_count += 1
                    spill_batches += 1
                    for raw_line in data.decode("utf-8", errors="replace").splitlines():
                        raw_line = raw_line.strip()
                        if not raw_line:
                            continue
                        rec = json.loads(raw_line)
                        kind = rec.get("kind")
                        row = rec.get("row")
                        if not isinstance(row, dict):
                            continue
                        if kind == "trace":
                            spill_traces.append(row)
                        elif kind == "span":
                            spill_spans.append(row)
                        elif kind == "event":
                            spill_events.append(row)
                else:
                    rel_local = f"r2/{key}"
                    if key.startswith(media_prefix):
                        media_count += 1
                    elif key.startswith(audio_prefix):
                        audio_count += 1
                dest = stage_dir / rel_local
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                total_r2_bytes += len(data)
                r2_files.append(
                    {
                        "key": key,
                        "local_path": rel_local,
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )

        # 3. Merge live D1 + R2 spillover rows cleanly and write agent-readable JSONL + SQLite
        all_traces = _dedupe_rows([*spill_traces, *live_traces], "trace_id")
        all_spans = _dedupe_rows([*spill_spans, *live_spans], "span_id")
        all_events = _dedupe_rows([*spill_events, *live_events], "event_id")
        all_baselines = _dedupe_rows(live_baselines, "baseline_id")

        counts = {
            "traces": len(all_traces),
            "spans": len(all_spans),
            "events": len(all_events),
            "baselines": len(all_baselines),
        }
        jsonl_digests: dict[str, str] = {}
        for fname, rows in (
            ("traces.jsonl", all_traces),
            ("spans.jsonl", all_spans),
            ("events.jsonl", all_events),
            ("baselines.jsonl", all_baselines),
        ):
            _, digest = _write_jsonl(stage_dir / "d1" / fname, rows)
            jsonl_digests[fname] = digest

        _build_archive_sqlite(
            stage_dir / "d1" / "archive.sqlite",
            traces=all_traces,
            spans=all_spans,
            events=all_events,
            baselines=all_baselines,
        )

        # 4. Verify EVERYTHING before finalizing or deleting anything remotely
        _verify_staged_archive(
            stage_dir,
            expected_counts=counts,
            jsonl_digests=jsonl_digests,
            r2_files=r2_files,
        )

        manifest: dict[str, Any] = {
            "run_id": run_id,
            "created_at": now_dt.isoformat(),
            "cutoff_utc": cutoff_utc,
            "trigger_reasons": reasons,
            "verified": True,
            "counts": counts,
            "live_d1_exported_counts": {
                "traces": len(live_traces),
                "spans": len(live_spans),
                "events": len(live_events),
                "baselines": len(live_baselines),
            },
            "spillover_batches_merged": spill_batches,
            "d1_jsonl_sha256": jsonl_digests,
            "r2": {
                "file_count": len(r2_files),
                "media_files": media_count,
                "audio_files": audio_count,
                "spillover_files": spill_file_count,
                "total_bytes": total_r2_bytes,
                "files": r2_files,
            },
            "prune": {"executed": False},
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (stage_dir / "SUMMARY.md").write_text(_render_summary_markdown(manifest), encoding="utf-8")

        # 5. Atomically publish verified snapshot inside SNH/archives/
        os.replace(stage_dir, final_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    # 6. Surgical pruning (ONLY exact verified pre-cutoff IDs and downloaded R2 keys)
    if prune:
        d1_deleted = {"traces": 0, "events": 0, "baselines": 0}
        if d1_store is not None:
            d1_deleted = d1_store.delete_exported_rows(
                trace_ids=[str(r["trace_id"]) for r in live_traces if r.get("trace_id")],
                event_ids=[str(r["event_id"]) for r in live_events if r.get("event_id")],
                baseline_ids=[str(r["baseline_id"]) for r in live_baselines if r.get("baseline_id")]
                if prune_baselines
                else None,
            )
        r2_deleted = 0
        if r2 is not None:
            for item in r2_files:
                if r2.delete_object(item["key"]):
                    r2_deleted += 1
        d1_after_size = 0
        if d1 is not None and hasattr(d1, "get_database_info"):
            try:
                d1_after_size = int((d1.get_database_info() or {}).get("file_size") or 0)
            except Exception:
                d1_after_size = 0
        manifest["prune"] = {
            "executed": True,
            "pruned_at": datetime.now(timezone.utc).isoformat(),
            "d1_deleted": d1_deleted,
            "r2_deleted": r2_deleted,
            "baselines_kept": not prune_baselines,
            "d1_file_size_after_bytes": d1_after_size,
        }
        (final_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (final_dir / "SUMMARY.md").write_text(_render_summary_markdown(manifest), encoding="utf-8")

    # 7. Update rolling INDEX.md and index.json
    index_data = _read_index(out_root)
    index_data["archives"].append(
        {
            "run_id": run_id,
            "created_at": manifest["created_at"],
            "cutoff_utc": cutoff_utc,
            "counts": counts,
            "r2_files": len(r2_files),
            "r2_mb": round(total_r2_bytes / (1024 * 1024), 3),
            "verified": True,
            "pruned": bool(manifest["prune"].get("executed")),
            "relative_path": run_id,
        }
    )
    (out_root / "index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    (out_root / "INDEX.md").write_text(_render_index_markdown(index_data), encoding="utf-8")

    return {
        "skipped": False,
        "archive_dir": str(final_dir),
        "manifest": manifest,
    }
