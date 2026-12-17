"""DynamoDB repositories against moto (W2/W5L2: mock AWS locally, no account needed)."""
import asyncio
import os

import boto3
import pytest
from moto import mock_aws

os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

from repositories import (  # noqa: E402
    ApiKeyRepository,
    ConversationConflict,
    ConversationRepository,
    ensure_local_tables,
    hash_key,
)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def ddb():
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        ensure_local_tables(client, "keys", "conversations")
        yield client


def test_api_key_is_stored_only_as_a_hash(ddb):
    repo = ApiKeyRepository("keys", ddb)
    key = repo.create("alice", tokens_per_min=5000)
    items = ddb.scan(TableName="keys")["Items"]
    assert len(items) == 1
    assert items[0]["key_hash"]["S"] == hash_key(key)
    assert key not in str(items)
    assert run(repo.lookup(key)) == {"user_id": "alice", "tokens_per_min": 5000}


def test_unknown_and_revoked_keys_are_refused(ddb):
    repo = ApiKeyRepository("keys", ddb, cache_ttl_s=0)
    assert run(repo.lookup("dc_not-a-key")) is None
    key = repo.create("bob")
    assert run(repo.lookup(key))["user_id"] == "bob"
    repo.revoke(key)
    assert run(repo.lookup(key)) is None


def test_lookups_are_cached(ddb):
    repo = ApiKeyRepository("keys", ddb, cache_ttl_s=60)
    key = repo.create("carol")
    assert run(repo.lookup(key))
    ddb.delete_table(TableName="keys")          # a second lookup must not touch DynamoDB
    assert run(repo.lookup(key))["user_id"] == "carol"


def test_conversation_turns_build_the_history(ddb):
    repo = ConversationRepository("conversations", ttl_days=7, client=ddb)
    history, turn = run(repo.load("alice", "conv-0001", 20))
    assert (history, turn) == ([], 0)
    run(repo.begin_turn("alice", "conv-0001", 0, "Hi, I am Alice."))
    run(repo.complete_turn("alice", "conv-0001", 0, "Hello Alice!", 3))
    run(repo.begin_turn("alice", "conv-0001", 1, "What is my name?"))
    run(repo.complete_turn("alice", "conv-0001", 1, "Alice.", 2))
    history, turn = run(repo.load("alice", "conv-0001", 20))
    assert turn == 2
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert history[-1]["content"] == "Alice."


def test_same_turn_twice_is_a_conflict(ddb):
    repo = ConversationRepository("conversations", client=ddb)
    run(repo.begin_turn("alice", "conv-0002", 0, "first"))
    with pytest.raises(ConversationConflict):
        run(repo.begin_turn("alice", "conv-0002", 0, "second, concurrent"))


def test_aborted_turn_frees_the_number_and_pending_turn_blocks(ddb):
    repo = ConversationRepository("conversations", client=ddb)
    run(repo.begin_turn("alice", "conv-0003", 0, "lost"))
    run(repo.abort_turn("alice", "conv-0003", 0))          # compensation: the turn is gone
    assert run(repo.load("alice", "conv-0003", 20)) == ([], 0)
    run(repo.begin_turn("alice", "conv-0003", 0, "in progress"))
    with pytest.raises(ConversationConflict):               # someone is answering right now
        run(repo.load("alice", "conv-0003", 20))


def test_stale_pending_turn_is_skipped(ddb):
    repo = ConversationRepository("conversations", client=ddb, pending_stale_s=0)
    run(repo.begin_turn("alice", "conv-0007", 0, "the task died here"))
    history, turn = run(repo.load("alice", "conv-0007", 20))
    assert history == [] and turn == 1


def test_users_cannot_read_each_others_conversations(ddb):
    repo = ConversationRepository("conversations", client=ddb)
    run(repo.begin_turn("alice", "conv-0004", 0, "secret plan"))
    run(repo.complete_turn("alice", "conv-0004", 0, "ok", 1))
    history, _ = run(repo.load("mallory", "conv-0004", 20))
    assert history == []


def test_turns_carry_a_ttl(ddb):
    repo = ConversationRepository("conversations", ttl_days=7, client=ddb)
    run(repo.begin_turn("alice", "conv-0005", 0, "hi"))
    item = ddb.scan(TableName="conversations")["Items"][0]
    assert int(item["ttl"]["N"]) - int(item["created_at"]["N"]) == 7 * 86400


def test_history_is_limited_to_the_last_turns(ddb):
    repo = ConversationRepository("conversations", client=ddb)
    for t in range(5):
        run(repo.begin_turn("alice", "conv-0006", t, "q{}".format(t)))
        run(repo.complete_turn("alice", "conv-0006", t, "a{}".format(t), 1))
    history, turn = run(repo.load("alice", "conv-0006", 2))
    assert turn == 5
    assert [m["content"] for m in history] == ["q3", "a3", "q4", "a4"]
