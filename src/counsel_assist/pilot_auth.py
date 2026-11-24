from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import HTTPException, Request, WebSocket
from pydantic import BaseModel, Field


PilotRole = Literal["agent", "reviewer", "admin"]
_ROLE_ORDER: dict[str, int] = {"agent": 1, "reviewer": 2, "admin": 3}


class PilotPrincipal(BaseModel):
    subject: str
    tenant_id: str
    roles: tuple[PilotRole, ...] = Field(min_length=1)
    display_name: str | None = None

    def has_role(self, required: PilotRole) -> bool:
        return max(_ROLE_ORDER[role] for role in self.roles) >= _ROLE_ORDER[required]

    def has_exact_role(self, required: PilotRole) -> bool:
        return required in self.roles


@dataclass(frozen=True)
class PilotAuthSettings:
    mode: Literal["off", "oidc"]
    tenant_id: str
    issuer: str | None
    audience: str | None
    jwks_url: str | None
    tenant_claim: str
    roles_claim: str
    cookie_name: str

    @classmethod
    def from_env(cls) -> PilotAuthSettings:
        mode = os.getenv("PILOT_AUTH_MODE", "off").strip().lower()
        if mode not in {"off", "oidc"}:
            raise ValueError("PILOT_AUTH_MODE must be off or oidc")
        settings = cls(
            mode=mode,  # type: ignore[arg-type]
            tenant_id=os.getenv("PILOT_TENANT_ID", "demo-telco").strip(),
            issuer=os.getenv("PILOT_OIDC_ISSUER"),
            audience=os.getenv("PILOT_OIDC_AUDIENCE"),
            jwks_url=os.getenv("PILOT_OIDC_JWKS_URL"),
            tenant_claim=os.getenv("PILOT_OIDC_TENANT_CLAIM", "tenant_id"),
            roles_claim=os.getenv("PILOT_OIDC_ROLES_CLAIM", "roles"),
            cookie_name=os.getenv("PILOT_AUTH_COOKIE", "counsel_access_token"),
        )
        if not settings.tenant_id:
            raise ValueError("PILOT_TENANT_ID is required")
        if settings.mode == "oidc" and not all(
            (settings.issuer, settings.audience, settings.jwks_url)
        ):
            raise ValueError(
                "OIDC mode requires PILOT_OIDC_ISSUER, "
                "PILOT_OIDC_AUDIENCE, and PILOT_OIDC_JWKS_URL"
            )
        return settings


class PilotAuthenticator:
    """Validate OIDC access tokens without ever persisting local credentials."""

    def __init__(self, settings: PilotAuthSettings | None = None) -> None:
        self.settings = settings or PilotAuthSettings.from_env()
        self._jwk_client: Any | None = None

    @property
    def enabled(self) -> bool:
        return self.settings.mode == "oidc"

    def _development_principal(self) -> PilotPrincipal:
        return PilotPrincipal(
            subject="local-development",
            tenant_id=self.settings.tenant_id,
            roles=("admin",),
            display_name="Local development",
        )

    @staticmethod
    def _bearer(value: str | None) -> str | None:
        if not value:
            return None
        scheme, _, token = value.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        return token.strip()

    def _claims_to_principal(self, claims: dict[str, Any]) -> PilotPrincipal:
        subject = claims.get("sub")
        tenant_id = claims.get(self.settings.tenant_claim)
        raw_roles = claims.get(self.settings.roles_claim, ())
        if isinstance(raw_roles, str):
            raw_roles = raw_roles.split()
        if not isinstance(raw_roles, (list, tuple)):
            raise ValueError("OIDC roles claim must be a list or space-delimited string")
        roles = tuple(
            role for role in (str(item) for item in raw_roles) if role in _ROLE_ORDER
        )
        if not isinstance(subject, str) or not subject:
            raise ValueError("OIDC subject is missing")
        if tenant_id != self.settings.tenant_id:
            raise ValueError("OIDC tenant is not authorized for this pilot")
        if not roles:
            raise ValueError("OIDC token has no recognized pilot role")
        return PilotPrincipal(
            subject=subject,
            tenant_id=tenant_id,
            roles=roles,  # type: ignore[arg-type]
            display_name=(
                str(claims["name"])
                if isinstance(claims.get("name"), str) and claims["name"]
                else None
            ),
        )

    def _decode_token_sync(self, token: str) -> dict[str, Any]:
        try:
            import jwt
        except ImportError as exc:
            raise RuntimeError("install the 'pilot' extra to enable OIDC") from exc
        if self._jwk_client is None:
            self._jwk_client = jwt.PyJWKClient(self.settings.jwks_url)
        signing_key = self._jwk_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=self.settings.audience,
            issuer=self.settings.issuer,
            options={"require": ["exp", "iat", "sub"]},
        )
        if not isinstance(claims, dict):
            raise ValueError("OIDC claims must be an object")
        return claims

    async def _authenticate(self, token: str | None) -> PilotPrincipal:
        if not self.enabled:
            return self._development_principal()
        if token is None:
            raise HTTPException(401, "authentication required")
        try:
            claims = await asyncio.to_thread(self._decode_token_sync, token)
            return self._claims_to_principal(claims)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(401, "invalid access token") from None

    async def from_request(self, request: Request) -> PilotPrincipal:
        token = self._bearer(request.headers.get("authorization")) or request.cookies.get(
            self.settings.cookie_name
        )
        return await self._authenticate(token)

    async def from_websocket(self, websocket: WebSocket) -> PilotPrincipal:
        token = self._bearer(websocket.headers.get("authorization")) or websocket.cookies.get(
            self.settings.cookie_name
        )
        return await self._authenticate(token)

    @staticmethod
    def require(principal: PilotPrincipal, role: PilotRole) -> None:
        if not principal.has_role(role):
            raise HTTPException(403, f"{role} role required")

    @staticmethod
    def require_exact(principal: PilotPrincipal, role: PilotRole) -> None:
        if not principal.has_exact_role(role):
            raise HTTPException(403, f"explicit {role} role required")

    def enforce_tenant(
        self,
        principal: PilotPrincipal,
        requested_tenant: str,
    ) -> str:
        if self.enabled and requested_tenant != principal.tenant_id:
            raise HTTPException(403, "cross-tenant access denied")
        return requested_tenant if not self.enabled else principal.tenant_id
