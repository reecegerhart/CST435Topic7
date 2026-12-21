import pytest
from fastapi.testclient import TestClient

from api import db, main

NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture(scope="session")
def client():
    mp = pytest.MonkeyPatch()
    ds, runs, art, samples, manifests = {}, {}, {}, {}, {}

    def insert_dataset(**kw):
        row = {"id": len(ds) + 1, "created_at": NOW, **kw}
        ds[row["id"]] = row
        return row

    def insert_run(dataset_id, lr, batch_size, epochs, metrics, artifacts, extra=None):
        row = {"id": len(runs) + 1, "dataset_id": dataset_id, "lr": lr, "batch_size": batch_size,
               "epochs": epochs, "created_at": NOW, **metrics, **(extra or {})}
        runs[row["id"]] = row
        art.update({(row["id"], k): v for k, v in artifacts.items()})
        return row

    def insert_samples(s, m):
        samples.update({x["sample_id"]: x for x in s})
        manifests.update({x["sample_id"]: x for x in m})

    fakes = dict(
        ping=lambda: True, insert_dataset=insert_dataset, get_dataset=ds.get, insert_run=insert_run,
        get_run=runs.get, get_run_artifact=lambda r, k="vae": art.get((r, k)),
        insert_samples=insert_samples, get_sample=samples.get, get_manifest=manifests.get,
    )
    for name, fn in fakes.items():
        mp.setattr(db, name, fn)
    with TestClient(main.app) as c:
        yield c
    mp.undo()


@pytest.fixture(scope="session")
def run_id(client):
    d = client.post("/datasets", json={"name": "t", "n_rows": 100}).json()
    r = client.post("/train", json={"dataset_id": d["id"], "epochs": 1, "ddpm_epochs": 1, "ddpm_timesteps": 10})
    assert r.status_code == 200, r.text
    return r.json()["run_id"]
