"""Idempotency-Key, /v1/usage and reserved slots through the real routes."""
import asyncio
import json
import uuid

import boto3
import httpx
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

import main
from policies import AdmissionController, TokenBudget
from repositories import ApiKeyRepository, ConversationRepository, ensure_local_tables
from stores import FallbackBudgetStore, FallbackKV, LocalBudgetStore, LocalKV
from test_app import FAKE, fake_llama


@pytest.fixture()
def env():
    with mock_aws():
        ddb = boto3.client("dynamodb", region_name="us-east-1")
        ensure_local_tables(ddb, "keys", "conversations")
        keys = ApiKeyRepository("keys", ddb, cache_ttl_s=0)
        main.api_keys = keys
        main.conversations = ConversationRepository("conversations", client=ddb)
        main.budget = TokenBudget(FallbackBudgetStore(None, LocalBudgetStore()), window_s=60)
        main.kv = FallbackKV(None, LocalKV())
        saved_admission = main.admission
        FAKE["tokens"] = ["A load", " balancer", " spreads", " traffic."]
        with TestClient(main.app) as client:
            main.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_llama))
            yield client, keys
        main.admission = saved_admission
        main.api_keys = main.conversations = None


def ask(client, headers=None, **kw):
    body = {"messages": [{"role": "user", "content": "Explain a load balancer."}], "max_tokens": 50}
    body.update(kw)
    return client.post("/v1/chat", json=body, headers=headers or {})


def test_retry_with_the_same_key_replays_without_generating(env):
    client, _ = env
    k = {"Idempotency-Key": "retry-" + uuid.uuid4().hex}
    first = ask(client, k)
    assert first.status_code == 200 and "idempotent-replayed" not in first.headers
    FAKE["last_payload"] = None
    second = ask(client, k)
    assert second.status_code == 200
    assert second.headers["idempotent-replayed"] == "true"
    assert second.json() == first.json()
    assert FAKE["last_payload"] is None            # llama-server was not called again


def test_same_key_with_another_body_is_422(env):
    client, _ = env
    k = {"Idempotency-Key": "mismatch-" + uuid.uuid4().hex}
    assert ask(client, k).status_code == 200
    r = ask(client, k, max_tokens=60)
    assert r.status_code == 422 and r.json()["error"] == "idempotency_mismatch"


def test_same_key_while_running_is_409(env):
    client, _ = env
    key = "running-" + uuid.uuid4().hex
    body_hash = "will-not-match"   # any pending record makes the hash check run first
    asyncio.run(main.kv.set("idem:anonymous:" + key, json.dumps({"state": "pending", "hash": body_hash}), 60))
    assert ask(client, {"Idempotency-Key": key}).status_code == 422
    # a pending record with the right hash: compute it through a first claim
    key2 = "running-" + uuid.uuid4().hex
    claim, _ = asyncio.run(_claim(key2))
    r = ask(client, {"Idempotency-Key": key2})
    assert r.status_code == 409 and r.headers["retry-after"] == "5"


async def _claim(key):
    from starlette.requests import Request
    req = main.ChatRequest(messages=[{"role": "user", "content": "Explain a load balancer."}], max_tokens=50)
    scope = {"type": "http", "headers": [(b"idempotency-key", key.encode())]}
    return await main.idempotency_check(Request(scope), req, main.Identity("anonymous", "anonymous", 8000))


def test_a_refused_request_frees_its_key(env):
    client, _ = env
    k = {"Idempotency-Key": "refused-" + uuid.uuid4().hex}
    main.admission.in_flight = main.admission.limit
    try:
        assert ask(client, k).status_code == 429
    finally:
        main.admission.in_flight = 0
        main.admission.anon_in_flight = 0
    assert ask(client, k).status_code == 200       # the retry runs for real


def test_idempotency_key_rules(env):
    client, _ = env
    assert ask(client, {"Idempotency-Key": "short"}).status_code == 400
    assert ask(client, {"Idempotency-Key": "stream-" + uuid.uuid4().hex}, stream=True).status_code == 400


def test_usage_counts_tokens_and_requests(env):
    client, keys = env
    key = keys.create("usage-" + uuid.uuid4().hex[:8])
    h = {"X-Api-Key": key}
    before = client.get("/v1/usage", headers=h).json()
    assert before["today"] == {"date_utc": before["today"]["date_utc"], "tokens": 0, "requests": 0}
    ask(client, h)
    ask(client, h)
    after = client.get("/v1/usage", headers=h).json()
    assert after["tier"] == "key" and after["today"]["requests"] == 2
    assert after["today"]["tokens"] > 0
    assert after["window"]["used"] == after["today"]["tokens"]
    assert after["window"]["remaining"] == after["window"]["limit"] - after["window"]["used"]


def test_usage_needs_a_valid_key_if_one_is_sent(env):
    client, _ = env
    assert client.get("/v1/usage", headers={"X-Api-Key": "dc_forged"}).status_code == 401
    assert client.get("/v1/usage").json()["tier"] == "anonymous"


def test_keyed_user_is_served_when_the_anonymous_share_is_full(env):
    client, keys = env
    main.admission = AdmissionController(limit=4, slots_total=4, reserved_for_keys=2)
    main.admission.in_flight = main.admission.anon_in_flight = 2      # anonymous share used up
    anon = ask(client)
    assert anon.status_code == 429 and "X-Api-Key" in anon.json()["detail"]
    keyed = ask(client, {"X-Api-Key": keys.create("vip")})
    assert keyed.status_code == 200
    main.admission.in_flight = main.admission.anon_in_flight = 0


def test_limits_publish_the_reserved_slots(env):
    client, _ = env
    body = client.get("/v1/limits").json()
    assert body["keyed_reserved_slots"] == body["admission_limit"] - body["anonymous_limit"]
