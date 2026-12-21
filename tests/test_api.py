from api import db, provenance as prov


def _sample(client, run_id, seed=7):
    r = client.post("/sample_ddpm", json={"run_id": run_id, "seed": seed, "n": 2})
    assert r.status_code == 200, r.text
    return r.json()["samples"]


def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ok"


def test_sample_ddpm_is_deterministic(client, run_id):
    a, b = _sample(client, run_id), _sample(client, run_id)
    assert [x["image_sha256"] for x in a] == [x["image_sha256"] for x in b]


def test_verify_and_tamper(client, run_id):
    s = _sample(client, run_id)[0]
    v = client.get(f"/samples/{s['sample_id']}/verify", params={"reproduce": True}).json()
    assert v["signature_valid"] and v["reproduced"]
    bad = {**s["manifest"], "claim": {**s["manifest"]["claim"], "format": "image/forged"}}
    assert not prov.verify_bundle(bad, [bad["key_id"]])["signature_valid"]


def test_database_outage(client, run_id, monkeypatch):
    _sample(client, run_id)  # warm the model cache

    @db.guarded
    def down(*a, **k):
        raise ConnectionError("supabase down")

    for name in ("insert_dataset", "insert_samples"):
        monkeypatch.setattr(db, name, down)
    r = client.post("/datasets", json={"name": "x", "n_rows": 100})
    assert r.status_code == 503 and "Retry-After" in r.headers
    assert _sample(client, run_id)[0]["persisted"] is False
