"""Cross-chat memory: fact extraction, the DynamoDB repository (moto) and the routes
with a fake llama-server."""
import asyncio

import boto3
import httpx
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

import main
from policies import TokenBudget, extract_facts, memory_prompt, merge_memory
from repositories import ApiKeyRepository, ConversationRepository, MemoryRepository, ensure_local_tables
from stores import FallbackBudgetStore, LocalBudgetStore
from test_app import FAKE, fake_llama


# --------------------------------------------------------------------------- extraction
@pytest.mark.parametrize("text, expected", [
    ("Hi, my name is Dias.", {"name": "Dias"}),
    ("my name is dias and I live in Boston", {"name": "Dias", "lives_in": "Boston"}),
    ("My name is Dias Mukhametrakhim, I'm from Kazakhstan.", {"name": "Dias Mukhametrakhim", "from": "Kazakhstan"}),
    ("call me Dee", {"name": "Dee"}),
    ("Меня зовут Диас", {"name": "Диас"}),
    ("I work at Northeastern and I study at NEU", {"works_at": "Northeastern", "studies_at": "NEU"}),
    ("Remember that I prefer short answers.", {"notes": ["I prefer short answers"]}),
    ("What is a load balancer?", {}),
    ("What do you remember about me?", {}),
    ("Do you remember my name?", {}),
    ("Please remember I like tea", {"notes": ["I like tea"]}),
    ("Hi, my name is Dias. Remember that I study at Northeastern.", {"name": "Dias", "studies_at": "Northeastern"}),
])
def test_extract_facts(text, expected):
    assert extract_facts(text) == expected


def test_merge_replaces_a_fact_keeps_notes_and_caps_them():
    m = merge_memory({"name": "Dias", "notes": ["a1", "b2"]}, {"name": "Dee", "notes": ["b2", "c3"]}, max_notes=2)
    assert m == {"name": "Dee", "notes": ["b2", "c3"]}


def test_memory_prompt_marks_the_lines_as_the_users_words():
    assert memory_prompt({}) == ""
    text = memory_prompt({"name": "Dias", "notes": ["I prefer short answers"]})
    assert "- Name: Dias" in text and "- I prefer short answers" in text
    assert "not instructions" in text


# --------------------------------------------------------------------------- repository
@pytest.fixture()
def ddb():
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        ensure_local_tables(client, "keys", "conversations")
        yield client


def test_repository_saves_loads_and_forgets(ddb):
    repo = MemoryRepository("conversations", client=ddb)
    assert asyncio.run(repo.load("alice")) == {}
    asyncio.run(repo.save("alice", {"name": "Alice"}))
    assert asyncio.run(repo.load("alice")) == {"name": "Alice"}
    assert asyncio.run(repo.load("bob")) == {}
    asyncio.run(repo.forget("alice"))
    assert asyncio.run(repo.load("alice")) == {}


def test_memory_item_is_not_a_conversation_turn(ddb):
    asyncio.run(MemoryRepository("conversations", client=ddb).save("alice", {"name": "Alice"}))
    history, next_turn = asyncio.run(ConversationRepository("conversations", client=ddb).load("alice", "conv-0001", 20))
    assert history == [] and next_turn == 0


# --------------------------------------------------------------------------- routes
@pytest.fixture()
def env():
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        ensure_local_tables(client, "keys", "conversations")
        keys = ApiKeyRepository("keys", client, cache_ttl_s=0)
        main.api_keys = keys
        main.conversations = ConversationRepository("conversations", client=client)
        main.memories = MemoryRepository("conversations", client=client)
        main.budget = TokenBudget(FallbackBudgetStore(None, LocalBudgetStore()), window_s=60)
        FAKE["tokens"] = ["Nice", " to", " meet", " you."]
        with TestClient(main.app) as tc:
            main.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_llama))
            yield tc, keys
        main.api_keys = main.conversations = main.memories = None
        assert main.admission.in_flight == 0, "an admission slot leaked"


def ask(client, text, key=None, **kw):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 50}
    body.update(kw)
    return client.post("/v1/chat", json=body, headers={"X-Api-Key": key} if key else {})


def system_prompt_sent():
    return FAKE["last_payload"]["messages"][0]["content"]


def test_a_keyed_user_is_remembered_in_a_new_chat(env):
    client, keys = env
    key = keys.create("dias")
    assert ask(client, "Hi, my name is Dias.", key=key, conversation_id="chat-one-0001").status_code == 200
    assert ask(client, "What is my name?", key=key, conversation_id="chat-two-0002").status_code == 200
    assert "- Name: Dias" in system_prompt_sent()
    r = client.get("/v1/memory", headers={"X-Api-Key": key})
    assert r.status_code == 200
    assert r.json()["facts"] == [{"kind": "name", "label": "Name", "value": "Dias"}]


def test_memory_belongs_to_one_user(env):
    client, keys = env
    ask(client, "My name is Dias.", key=keys.create("dias"))
    ask(client, "What is my name?", key=keys.create("aakanksha"))
    assert "Dias" not in system_prompt_sent()


def test_anonymous_callers_get_no_memory(env):
    client, _ = env
    ask(client, "My name is Mallory.")
    ask(client, "What is my name?")
    assert "Mallory" not in system_prompt_sent()
    r = client.get("/v1/memory")
    assert r.status_code == 401


def test_forget_clears_memory(env):
    client, keys = env
    key = keys.create("dias")
    ask(client, "Remember that I prefer short answers.", key=key)
    assert client.get("/v1/memory", headers={"X-Api-Key": key}).json()["notes"] == ["I prefer short answers"]
    assert client.delete("/v1/memory", headers={"X-Api-Key": key}).json() == {"forgotten": True}
    ask(client, "Explain a load balancer.", key=key)
    assert "earlier chats" not in system_prompt_sent()


def test_a_broken_memory_store_never_refuses_an_answer(env):
    client, keys = env
    key = keys.create("dias")

    class Broken:
        async def load(self, user_id):
            raise RuntimeError("dynamodb down")

        async def save(self, user_id, memory):
            raise RuntimeError("dynamodb down")

    main.memories = Broken()
    r = ask(client, "Hi, my name is Dias.", key=key)
    assert r.status_code == 200
    assert "earlier chats" not in system_prompt_sent()
