from __future__ import annotations

from datetime import datetime, timedelta, timezone
import jwt
from pydantic import BaseModel

from backend.app.core.config import AppSettings


class AuthError(RuntimeError):
    """Raised when OAuth/JWT authentication fails or is invalid."""

    def __init__(self, message: str, *, code: str = "UNAUTHORIZED", status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class TokenClaims(BaseModel):
    """Decoded customer OAuth/JWT claims."""

    sub: str
    scope: str = "support:read support:write"
    iat: int
    exp: int


def issue_access_token(
    *,
    customer_id: str,
    settings: AppSettings,
    scope: str = "support:read support:write",
    ttl_seconds: int | None = None,
) -> dict[str, str | int]:
    """Issue a signed HS256 OAuth-style Bearer JWT for a verified customer."""
    now = datetime.now(timezone.utc)
    ttl = int(ttl_seconds if ttl_seconds is not None else settings.jwt_ttl_seconds)
    exp = now + timedelta(seconds=ttl)
    payload = {
        "sub": customer_id,
        "scope": scope,
        "iss": "voxassist",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm="HS256")
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": ttl,
        "customer_id": customer_id,
        "scope": scope,
    }


def decode_access_token(token: str, settings: AppSettings) -> TokenClaims:
    """Validate and decode a Bearer JWT, raising AuthError on expiry or tampering."""
    cleaned = token.strip()
    if not cleaned:
        raise AuthError("Missing bearer token.", code="MISSING_TOKEN", status_code=401)
    try:
        payload = jwt.decode(
            cleaned,
            settings.jwt_secret_key,
            algorithms=["HS256"],
            issuer="voxassist",
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("Bearer token has expired.", code="TOKEN_EXPIRED", status_code=401) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError("Invalid bearer token.", code="INVALID_TOKEN", status_code=401) from exc

    sub = str(payload.get("sub") or "").strip()
    if not sub:
        raise AuthError("Bearer token is missing subject claim.", code="INVALID_TOKEN", status_code=401)

    return TokenClaims(
        sub=sub,
        scope=str(payload.get("scope") or "support:read support:write"),
        iat=int(payload.get("iat", 0)),
        exp=int(payload.get("exp", 0)),
    )
