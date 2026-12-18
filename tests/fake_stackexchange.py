"""Une fausse API Stack Exchange pour les tests de collecte : un transport HTTP simulé, sans réseau.

Elle reproduit la forme des réponses de `/2.3/questions` (enveloppe `items`, `has_more`,
`quota_max`, `quota_remaining`, `backoff` éventuel ; questions avec `owner`, titre encodé en HTML)
et les erreurs de l'API (corps JSON avec `error_id`). Les posts sont inventés : pour une fenêtre
`fromdate` -> `todate`, elle rend `pagesize` questions, une par minute à partir de `fromdate`.
"""

from __future__ import annotations

import httpx

TAGS = [["python"], ["java", "c#"], ["rust"], ["python", "null"]]  # `rust` est hors vocabulaire de test


class FakeStackExchange:
    def __init__(
        self,
        daily_quota=10_000,
        backoffs=None,
        fail_on=None,
        echo_key_in_errors=False,
        tags=TAGS,
        interrupt_on=None,
        unavailable_on=None,
        refuse=None,
    ):
        """`backoffs` : {numéro de requête (1, 2, ...) : secondes} ; `fail_on` : numéros de requête
        qui échouent comme une panne réseau ; `daily_quota` : au-delà, l'API refuse (erreur 502) ;
        `interrupt_on` : numéros de requête où l'utilisateur interrompt (Ctrl-C) ; `unavailable_on` :
        numéros de requête où l'API répond 503 sans JSON ; `refuse` : `(HTTP, error_id, nom, message)`,
        un refus de toutes les requêtes (une clé invalide, par exemple)."""
        self.daily_quota = daily_quota
        self.backoffs = backoffs or {}
        self.fail_on = set(fail_on or ())
        self.interrupt_on = set(interrupt_on or ())
        self.unavailable_on = set(unavailable_on or ())
        self.refuse = refuse
        self.echo_key_in_errors = echo_key_in_errors
        self.tags = tags
        self.calls: list[dict[str, str]] = []  # paramètres de chaque requête reçue, clé comprise

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.calls.append(params)
        number = len(self.calls)
        if number in self.fail_on:
            raise httpx.ConnectError("connexion coupée", request=request)
        if number in self.interrupt_on:
            raise KeyboardInterrupt
        assert request.url.path == "/2.3/questions" and request.method == "GET"
        assert params["site"] == "stackoverflow"
        if number in self.unavailable_on:
            return httpx.Response(503, text="<html>Service Unavailable</html>")
        if self.refuse:
            status, error_id, name, message = self.refuse
            error = {"error_id": error_id, "error_message": message, "error_name": name}
            return httpx.Response(status, json=error)

        quota_max = 10_000 if "key" in params else 300
        if number > self.daily_quota:
            message = "no more quota available"
            if self.echo_key_in_errors:
                message += f" for key {params.get('key')}"
            error = {"error_id": 502, "error_message": message, "error_name": "throttle_violation"}
            return httpx.Response(400, json=error)

        first, last = int(params["fromdate"]), int(params["todate"])
        count = min(int(params["pagesize"]), (last - first) // 60 + 1)
        body = {
            "items": [self.question(first * 1000 + i, first + 60 * i, i) for i in range(count)],
            "has_more": True,
            "quota_max": quota_max,
            "quota_remaining": min(quota_max, self.daily_quota) - number,
        }
        if number in self.backoffs:
            body["backoff"] = self.backoffs[number]
        return httpx.Response(200, json=body)

    def question(self, question_id, created, index):
        return {
            "question_id": question_id,
            "creation_date": created,
            "title": f"How to &quot;sort&quot; &amp; filter #{question_id}? It&#39;s hard",
            "tags": list(self.tags[index % len(self.tags)]),
            # Champs que la collecte ne doit pas garder.
            "owner": {"display_name": "Some Author", "user_id": 42, "reputation": 1234},
            "score": 3,
            "view_count": 99,
            "link": f"https://stackoverflow.com/questions/{question_id}",
            "is_answered": True,
        }
