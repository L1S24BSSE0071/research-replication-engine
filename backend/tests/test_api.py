def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_demo_pipeline_end_to_end(client):
    r = client.post("/demo/run", json={"seeds": [0, 1, 2]})
    assert r.status_code == 200, r.text
    body = r.json()
    run = body["run"]
    assert run["verdict"] in ("Replicated", "Partially Replicated")
    assert len(run["results"]) == 3
    assert run["assumptions"]
    assert "Verdict:" in body["report_markdown"]


def test_demo_inflated_claim_is_flagged(client):
    r = client.post("/demo/run", json={"claimed_value": 0.999, "seeds": [0, 1, 2]})
    assert r.json()["run"]["verdict"] in ("Partially Replicated", "Not Replicated")


def test_paper_claim_run_flow(client):
    r = client.post("/papers", json={
        "title": "Test paper",
        "text": "A Random Forest achieves accuracy of 0.97 on the "
                "Breast Cancer Wisconsin dataset."})
    assert r.status_code == 201
    paper_id = r.json()["id"]
    r = client.post(f"/papers/{paper_id}/extract-claims")
    claims = r.json()["claims"]
    assert claims and claims[0]["reported_value"] == 0.97
    claim_id = claims[0]["id"]
    r = client.patch(f"/claims/{claim_id}", json={"confirmed": True})
    assert r.json()["confirmed"] is True
    r = client.post("/runs", json={"claim_id": claim_id, "seeds": [0, 1], "async_run": False})
    assert r.status_code == 201
    run = r.json()
    assert run["verdict"]
    r = client.get(f"/reports/{run['id']}/markdown")
    assert r.status_code == 200 and "Replication Report" in r.text
    r = client.get(f"/papers/{paper_id}")
    assert r.json()["claims"]


def test_paper_requires_source(client):
    assert client.post("/papers", json={}).status_code == 422
    assert client.get("/papers/999999").status_code == 404
    assert client.post("/runs", json={"claim_id": 999999}).status_code == 404
