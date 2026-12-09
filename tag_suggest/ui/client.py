"""Client HTTP de l'API de suggestion. Seul module de l'interface qui fait des appels réseau."""

from __future__ import annotations

import os

import httpx

DEFAULT_API_URL = "http://localhost:8000"
API_URL_ENV = "TAG_SUGGEST_API_URL"


class ApiError(Exception):
    """Erreur de l'API, avec un message lisible. `status_code` vaut None si l'API est injoignable."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _describe_detail(detail) -> str:
    """Rend le champ `detail` d'une erreur FastAPI (liste de validation ou chaîne) lisible."""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        lines = []
        for item in detail:
            if not isinstance(item, dict):
                lines.append(str(item))
                continue
            location = " > ".join(str(part) for part in item.get("loc", []) if part not in ("body", "query"))
            message = item.get("msg", "valeur invalide")
            lines.append(f"{location} : {message}" if location else message)
        return "\n".join(lines)
    return str(detail)


def _error_from_response(response: httpx.Response) -> ApiError:
    status = response.status_code
    try:
        detail = _describe_detail(response.json().get("detail", ""))
    except (ValueError, AttributeError):
        detail = ""
    if status == 413:
        message = "Fichier trop volumineux pour l'API (limite : 1 Mo et 1 000 lignes par défaut)."
    elif status == 422:
        message = "Requête refusée par l'API."
    else:
        message = f"L'API a répondu avec une erreur {status}."
    if detail:
        message = f"{message}\n{detail}"
    return ApiError(message, status)


class TagSuggestClient:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 120.0,
    ):
        self.base_url = (base_url or os.environ.get(API_URL_ENV) or DEFAULT_API_URL).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, transport=transport, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as error:
            raise ApiError(f"L'API ({self.base_url}) a mis trop de temps à répondre.") from error
        except httpx.HTTPError as error:
            raise ApiError(f"API injoignable à l'adresse {self.base_url}. Est-elle lancée ?") from error
        if response.is_error:
            raise _error_from_response(response)
        return response.json()

    def suggest(self, title: str, *, model: str = "classic", k: int = 3, min_score: float = 0.0) -> dict:
        payload = {"title": title, "model": model, "k": k, "min_score": min_score}
        return self._request("POST", "/api/suggestions", json=payload)

    def suggest_batch(
        self, content: bytes, *, filename: str = "titles.csv", model: str = "classic", k: int = 3,
        min_score: float = 0.0,
    ) -> dict:
        return self._request(
            "POST",
            "/api/suggestions/batch",
            files={"file": (filename, content, "text/csv")},
            data={"model": model, "k": str(k), "min_score": str(min_score)},
        )

    def models(self) -> dict:
        return self._request("GET", "/api/models")
