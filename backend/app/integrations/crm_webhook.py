from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

import httpx
from pydantic import BaseModel

from backend.app.core.config import AppSettings


class CRMDispatchResult(BaseModel):
    """Outcome of dispatching a support ticket or escalation to a configured CRM webhook."""

    configured: bool = False
    delivered: bool = False
    external_ticket_id: str | None = None
    status_code: int | None = None
    error: str | None = None


def sign_webhook_payload(payload_bytes: bytes, secret: str) -> str:
    """Compute HMAC-SHA256 signature header value for CRM webhook authenticity."""
    digest = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class CRMWebhookDispatcher:
    """Dispatches authenticated, HMAC-signed support ticket payloads to an external CRM webhook."""

    def __init__(
        self,
        *,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        static_token: str | None = None,
        oauth_token_url: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout_seconds: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._webhook_url = webhook_url.strip() if webhook_url else None
        self._webhook_secret = webhook_secret
        self._static_token = static_token
        self._oauth_token_url = oauth_token_url.strip() if oauth_token_url else None
        self._client_id = client_id
        self._client_secret = client_secret
        self._timeout = timeout_seconds
        self._external_client = client

    @classmethod
    def from_settings(cls, settings: AppSettings) -> CRMWebhookDispatcher:
        return cls(
            webhook_url=settings.crm_webhook_url,
            webhook_secret=settings.crm_webhook_secret,
            static_token=settings.crm_webhook_token,
            oauth_token_url=settings.crm_oauth_token_url,
            client_id=settings.crm_client_id,
            client_secret=settings.crm_client_secret,
            timeout_seconds=settings.crm_timeout_seconds,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self._webhook_url)

    def _fetch_oauth_token(self, client: httpx.Client) -> str | None:
        if not self._oauth_token_url or not self._client_id or not self._client_secret:
            return self._static_token

        resp = client.post(
            self._oauth_token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": "tickets:write",
            },
            timeout=self._timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"CRM OAuth token request failed with status {resp.status_code}")
        data = resp.json()
        token = data.get("access_token")
        if not token:
            raise RuntimeError("CRM OAuth token response missing access_token")
        return str(token)

    def dispatch_ticket(self, event_type: str, ticket_payload: dict[str, Any]) -> CRMDispatchResult:
        """Send a ticket/escalation event synchronously; never raises so support DB state stays safe."""
        if not self._webhook_url:
            return CRMDispatchResult(configured=False, delivered=False)

        envelope = {"event": event_type, "ticket": ticket_payload}
        body_bytes = json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._webhook_secret:
            headers["X-VoxAssist-Signature"] = sign_webhook_payload(body_bytes, self._webhook_secret)

        try:
            if self._external_client is not None:
                token = self._fetch_oauth_token(self._external_client)
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                resp = self._external_client.post(
                    self._webhook_url,
                    content=body_bytes,
                    headers=headers,
                    timeout=self._timeout,
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    token = self._fetch_oauth_token(client)
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    resp = client.post(
                        self._webhook_url,
                        content=body_bytes,
                        headers=headers,
                    )

            if 200 <= resp.status_code < 300:
                ext_id: str | None = None
                try:
                    resp_json = resp.json()
                    if isinstance(resp_json, dict) and resp_json.get("external_ticket_id"):
                        ext_id = str(resp_json["external_ticket_id"])
                except Exception:
                    ext_id = None
                return CRMDispatchResult(
                    configured=True,
                    delivered=True,
                    external_ticket_id=ext_id,
                    status_code=resp.status_code,
                )
            return CRMDispatchResult(
                configured=True,
                delivered=False,
                status_code=resp.status_code,
                error=f"CRM webhook returned HTTP {resp.status_code}",
            )
        except Exception as exc:
            return CRMDispatchResult(
                configured=True,
                delivered=False,
                error=str(exc),
            )
