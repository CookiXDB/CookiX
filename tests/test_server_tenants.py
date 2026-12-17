"""Multi-tenant isolation tests.

Isolation here is by *separate database*, not by filtering a shared one. That
distinction is the whole security argument: there is no query path that could
leak across tenants, because a request never holds a handle to another tenant's
graph. These tests try to break that anyway — asking for another tenant's object
by exact id is the attack, and it must return nothing rather than data.
"""

from __future__ import annotations

import pytest

import cookix
from cookix.server.security import ServerConfig

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cookix.server import create_app  # noqa: E402

ACME, GLOBEX = "key-acme", "key-globex"


def _app():
    """Two tenants, each with its own in-memory database."""
    cfg = ServerConfig(
        api_keys={ACME: "write", GLOBEX: "write"},
        api_key_tenants={ACME: "acme", GLOBEX: "globex"},
    )
    dbs: dict[str, object] = {}

    def factory(tenant: str):
        if tenant not in dbs:
            dbs[tenant] = cookix.connect(f"tenant-{tenant}")
        return dbs[tenant]

    return create_app(cookix.connect("default"), cfg, tenant_db=factory), dbs


def _hdr(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


def test_config_parses_key_role_tenant(monkeypatch):
    """`key:role:tenant`, alongside the existing `key:role`, from one variable."""
    monkeypatch.setenv("COOKIX_API_KEYS",
                       "k1:write:acme,k2:read:globex,k3:admin")
    cfg = ServerConfig.from_env()
    assert cfg.api_keys == {"k1": "write", "k2": "read", "k3": "admin"}
    assert cfg.api_key_tenants == {"k1": "acme", "k2": "globex"}
    assert cfg.multi_tenant is True
    assert cfg.tenant_for("k1") == "acme"
    assert cfg.tenant_for("k3") is None      # no tenant → default database
    assert cfg.tenant_for("nonsense") is None

    monkeypatch.setenv("COOKIX_API_KEYS", "k1:write,k2:read")
    plain = ServerConfig.from_env()
    assert plain.multi_tenant is False, "tenantless config must stay single-tenant"


def test_writes_land_in_the_writing_tenants_database():
    app, dbs = _app()
    c = TestClient(app)
    assert c.post("/api/insert", json={"_id": "secret", "content": "acme data"},
                  headers=_hdr(ACME)).status_code == 200
    assert len(dbs["acme"]) == 1
    assert "globex" not in dbs or len(dbs["globex"]) == 0


def test_a_tenant_cannot_read_another_tenants_object_by_exact_id():
    """The attack: I know your id, so I ask for it directly."""
    app, _ = _app()
    c = TestClient(app)
    c.post("/api/insert", json={"_id": "secret", "content": "acme data"},
           headers=_hdr(ACME))

    # Globex queries the id it should not be able to see.
    r = c.post("/api/query", json={"anchor": "secret", "mode": "graph"},
               headers=_hdr(GLOBEX))
    assert r.status_code == 200
    assert r.json()["results"] == [], "tenant isolation breached via anchor lookup"

    # And it must not appear in the graph dump either.
    g = c.get("/api/graph", headers=_hdr(GLOBEX)).json()
    ids = {n.get("id") for n in g.get("nodes", [])}
    assert "secret" not in ids, "tenant isolation breached via /api/graph"


def test_the_owning_tenant_does_see_its_own_object():
    """The isolation must not be achieved by breaking retrieval for everyone."""
    app, _ = _app()
    c = TestClient(app)
    c.post("/api/insert", json={"_id": "secret", "content": "acme data"},
           headers=_hdr(ACME))
    g = c.get("/api/graph", headers=_hdr(ACME)).json()
    assert "secret" in {n.get("id") for n in g.get("nodes", [])}


def test_same_id_can_exist_independently_in_two_tenants():
    """Ids are per-tenant, so a collision is not a conflict."""
    app, dbs = _app()
    c = TestClient(app)
    c.post("/api/insert", json={"_id": "shared", "content": "acme version"},
           headers=_hdr(ACME))
    c.post("/api/insert", json={"_id": "shared", "content": "globex version"},
           headers=_hdr(GLOBEX))
    assert dbs["acme"].get("shared").content == "acme version"
    assert dbs["globex"].get("shared").content == "globex version"


def test_a_key_without_a_tenant_uses_the_default_database():
    """Adding tenants to some keys must not relocate the others."""
    cfg = ServerConfig(
        api_keys={ACME: "write", "key-legacy": "write"},
        api_key_tenants={ACME: "acme"},
    )
    made: list[str] = []

    def factory(tenant: str):
        made.append(tenant)
        return cookix.connect(f"t-{tenant}")

    default = cookix.connect("shared-default")
    c = TestClient(create_app(default, cfg, tenant_db=factory))
    c.post("/api/insert", json={"_id": "legacy", "content": "x"},
           headers=_hdr("key-legacy"))
    assert len(default) == 1, "a tenantless key should write to the default db"
    assert "acme" not in made, "no tenant db should have been created for it"


def test_single_tenant_deployments_are_unaffected():
    """Without tenant_db the server behaves exactly as before."""
    db = cookix.connect("plain")
    c = TestClient(create_app(db, ServerConfig()))
    assert c.post("/api/insert", json={"_id": "a", "content": "a"}).status_code == 200
    assert len(db) == 1
