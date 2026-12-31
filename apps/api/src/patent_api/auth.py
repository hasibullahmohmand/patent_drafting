"""Authentication boundary separating dev single-user mode from token auth (Package B)."""

import hmac
import os
from dataclasses import dataclass


class AuthenticationError(Exception):
    """Raised when an HTTP request fails authentication."""


@dataclass(frozen=True, slots=True)
class AuthenticatedActor:
    actor_id: str
    auth_mode: str


class AuthBoundary:
    """Resolve authenticated actor identity without trusting raw X-Actor-Id in token mode."""

    def __init__(
        self,
        *,
        mode: str | None = None,
        api_tokens: dict[str, str] | None = None,
        dev_actor_id: str = "local-expert",
    ) -> None:
        self._mode = mode or os.getenv("PATENT_AUTH_MODE", "token")
        self._dev_actor_id = dev_actor_id
        if api_tokens is not None:
            self._tokens = dict(api_tokens)
        else:
            raw = os.getenv("PATENT_API_TOKEN", "").strip()
            self._tokens = {raw: "expert-1"} if raw else {}

    @property
    def mode(self) -> str:
        return self._mode

    def authenticate(self, authorization_header: str | None) -> AuthenticatedActor:
        """Authenticate request. Raw X-Actor-Id is NEVER trusted as identity."""
        if self._mode == "dev_single_user":
            return AuthenticatedActor(
                actor_id=self._dev_actor_id,
                auth_mode="dev_single_user",
            )

        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise AuthenticationError("Missing or invalid Bearer authorization header.")

        supplied = authorization_header[len("Bearer ") :].strip()
        if not supplied:
            raise AuthenticationError("Empty Bearer token.")

        for expected_token, actor_id in self._tokens.items():
            if hmac.compare_digest(supplied, expected_token):
                return AuthenticatedActor(actor_id=actor_id, auth_mode="token")

        raise AuthenticationError("Invalid API bearer token.")
