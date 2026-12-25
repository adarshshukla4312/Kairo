"""Keyless Infisical runtime secret loader using Google Cloud ID Token Auth.

When ``INFISICAL_IDENTITY_ID`` and ``INFISICAL_PROJECT_ID`` are configured (e.g.
as non-secret Cloud Run environment variables), this module:

1. Requests a Google-signed OIDC instance identity JWT from the local GCP
   metadata server using the attached Cloud Run service account.
2. Exchanges the JWT at ``/api/v1/auth/gcp-auth/login`` for a short-lived
   Infisical access token.
3. Fetches secrets from ``/api/v4/secrets`` and loads them directly into
   ``os.environ`` in memory without writing any files to disk or logging values.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger("kairo.infisical")

METADATA_IDENTITY_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/identity"
)
DEFAULT_INFISICAL_SITE_URL = "https://us.infisical.com"


@dataclass(frozen=True)
class InfisicalLoadResult:
    enabled: bool
    loaded_count: int = 0
    environment: str = ""
    secret_path: str = "/"
    error: str | None = None


def _fetch_gcp_id_token(identity_id: str, timeout: float = 5.0) -> str:
    """Request a Google-signed OIDC ID token bound to the Infisical identity ID."""
    url = f"{METADATA_IDENTITY_URL}?audience={quote(identity_id, safe='')}&format=full"
    resp = requests.get(url, headers={"Metadata-Flavor": "Google"}, timeout=timeout)
    resp.raise_for_status()
    token = resp.text.strip()
    if not token:
        raise RuntimeError("GCP metadata server returned an empty identity token")
    return token


def _exchange_for_infisical_token(
    site_url: str, identity_id: str, gcp_jwt: str, timeout: float = 10.0
) -> str:
    """Authenticate to Infisical via GCP ID Token Auth and return a Bearer token."""
    login_url = f"{site_url.rstrip('/')}/api/v1/auth/gcp-auth/login"
    resp = requests.post(
        login_url,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"identityId": identity_id, "jwt": gcp_jwt},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()
    access_token = str(payload.get("accessToken") or "").strip()
    if not access_token:
        raise RuntimeError("Infisical GCP Auth response did not include an accessToken")
    return access_token


def _fetch_infisical_secrets(
    site_url: str,
    access_token: str,
    project_id: str,
    environment: str,
    secret_path: str = "/",
    timeout: float = 10.0,
) -> dict[str, str]:
    """List secrets (including imports) from Infisical v4 API."""
    secrets_url = f"{site_url.rstrip('/')}/api/v4/secrets"
    resp = requests.get(
        secrets_url,
        headers={"Authorization": f"Bearer {access_token}"},
        params={
            "projectId": project_id,
            "environment": environment,
            "secretPath": secret_path,
            "viewSecretValue": "true",
            "expandSecretReferences": "true",
            "includeImports": "true",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()

    resolved: dict[str, str] = {}
    for imp in data.get("imports") or []:
        if not isinstance(imp, dict):
            continue
        for item in imp.get("secrets") or []:
            key = str(item.get("secretKey") or "").strip()
            if key and item.get("secretValue") is not None:
                resolved[key] = str(item["secretValue"])

    for item in data.get("secrets") or []:
        key = str(item.get("secretKey") or "").strip()
        if key and item.get("secretValue") is not None:
            resolved[key] = str(item["secretValue"])

    return resolved


def load_infisical_secrets(*, strict: bool | None = None) -> InfisicalLoadResult:
    """Load secrets from Infisical into os.environ when configured.

    Non-secret configuration env vars:
      - ``INFISICAL_IDENTITY_ID``: Machine Identity ID with GCP ID Token Auth
      - ``INFISICAL_PROJECT_ID``: Infisical project ID
      - ``INFISICAL_ENV``: Environment slug (default: ``prod``)
      - ``INFISICAL_SECRET_PATH``: Secret path (default: ``/``)
      - ``INFISICAL_SITE_URL``: Base URL (default: ``https://us.infisical.com``)
      - ``INFISICAL_STRICT``: Set to ``1``/``true`` to fail fast if Infisical
        loading fails (defaults to ``False`` unless explicitly enabled).
    """
    identity_id = os.getenv("INFISICAL_IDENTITY_ID", "").strip()
    project_id = os.getenv("INFISICAL_PROJECT_ID", "").strip()
    if not identity_id or not project_id:
        return InfisicalLoadResult(enabled=False)

    site_url = os.getenv("INFISICAL_SITE_URL", DEFAULT_INFISICAL_SITE_URL).strip() or DEFAULT_INFISICAL_SITE_URL
    environment = os.getenv("INFISICAL_ENV", "prod").strip() or "prod"
    secret_path = os.getenv("INFISICAL_SECRET_PATH", "/").strip() or "/"
    if strict is None:
        strict = os.getenv("INFISICAL_STRICT", "").strip().lower() in ("1", "true", "yes")

    try:
        gcp_jwt = _fetch_gcp_id_token(identity_id)
        access_token = _exchange_for_infisical_token(site_url, identity_id, gcp_jwt)
        secrets = _fetch_infisical_secrets(
            site_url=site_url,
            access_token=access_token,
            project_id=project_id,
            environment=environment,
            secret_path=secret_path,
        )
        loaded = 0
        for key, value in secrets.items():
            if key not in os.environ or not os.environ[key]:
                os.environ[key] = value
                loaded += 1
        logger.info(
            "Loaded %d secrets into memory from Infisical (env=%s, path=%s)",
            loaded,
            environment,
            secret_path,
        )
        return InfisicalLoadResult(
            enabled=True,
            loaded_count=loaded,
            environment=environment,
            secret_path=secret_path,
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error("Infisical GCP ID Token Auth failed (%s)", err_msg)
        if strict:
            raise RuntimeError(f"Failed to load secrets from Infisical: {err_msg}") from exc
        return InfisicalLoadResult(
            enabled=True,
            loaded_count=0,
            environment=environment,
            secret_path=secret_path,
            error=err_msg,
        )
