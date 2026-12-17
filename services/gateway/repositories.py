"""DynamoDB repositories (W2 Repository: the only gateway module that imports boto3).

boto3 is synchronous, so every call runs in a worker thread through
asyncio.to_thread; a direct call inside `async def` would freeze the event loop
for every other request (W4 Scenario B, W5 async hint).

  ApiKeyRepository        key hash -> user. Only the SHA-256 of a key is stored,
                          so a table dump does not leak usable keys. Lookups are
                          cached for a short TTL (W3 cache-aside).
  ConversationRepository  one item per exchange, (pk = user#conversation, turn).
                          A turn is claimed with a conditional put before
                          generation, completed after it, and deleted if
                          generation fails: reserve, act, compensate (W11 saga).
                          Two concurrent requests for the same turn: the second
                          loses the conditional put and gets 409 before any
                          compute is spent (W11 primary key as race arbiter).
  MemoryRepository        cross-chat memory: one item per keyed user in the same
                          table, read at the start of each request.
"""
import asyncio
import hashlib
import json
import os
import secrets
import time
from typing import Callable, List, Optional, Tuple

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

_BOTO_CONFIG = Config(retries={"max_attempts": 3, "mode": "adaptive"},
                      connect_timeout=2, read_timeout=5)


def dynamodb_client(endpoint_url: Optional[str] = None):
    return boto3.client(
        "dynamodb",
        endpoint_url=endpoint_url or None,
        region_name=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1",
        config=_BOTO_CONFIG,
    )


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class ConversationConflict(Exception):
    """Another request already claimed this turn of the conversation."""


class ApiKeyRepository:
    def __init__(self, table_name: str, client=None, cache_ttl_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.table = table_name
        self.client = client or dynamodb_client()
        self.cache_ttl_s = cache_ttl_s
        self.clock = clock
        self._cache = {}

    def _get(self, key_hash: str) -> Optional[dict]:
        resp = self.client.get_item(TableName=self.table, Key={"key_hash": {"S": key_hash}})
        item = resp.get("Item")
        if not item or not item.get("active", {}).get("BOOL", True):
            return None
        record = {"user_id": item["user_id"]["S"]}
        if "tokens_per_min" in item:
            record["tokens_per_min"] = int(item["tokens_per_min"]["N"])
        return record

    async def lookup(self, api_key: str) -> Optional[dict]:
        key_hash = hash_key(api_key)
        cached = self._cache.get(key_hash)
        if cached and cached[1] > self.clock():
            return cached[0]
        record = await asyncio.to_thread(self._get, key_hash)
        self._cache[key_hash] = (record, self.clock() + self.cache_ttl_s)
        return record

    def create(self, user_id: str, tokens_per_min: Optional[int] = None) -> str:
        """Returns the new key; it is shown once and never stored in clear."""
        api_key = "dc_" + secrets.token_urlsafe(24)
        item = {"key_hash": {"S": hash_key(api_key)}, "user_id": {"S": user_id},
                "active": {"BOOL": True}, "created_at": {"N": str(int(time.time()))}}
        if tokens_per_min:
            item["tokens_per_min"] = {"N": str(int(tokens_per_min))}
        self.client.put_item(TableName=self.table, Item=item,
                             ConditionExpression="attribute_not_exists(key_hash)")
        return api_key

    def revoke(self, api_key: str) -> None:
        self.client.update_item(TableName=self.table, Key={"key_hash": {"S": hash_key(api_key)}},
                                UpdateExpression="SET active = :f",
                                ExpressionAttributeValues={":f": {"BOOL": False}})


class ConversationRepository:
    def __init__(self, table_name: str, ttl_days: int = 7, client=None, pending_stale_s: float = 180.0):
        self.table = table_name
        self.ttl_s = int(ttl_days * 86400)
        self.client = client or dynamodb_client()
        # A pending turn older than this belongs to a request that died (a task
        # crash between claim and compensation); it is skipped, not waited for.
        self.pending_stale_s = pending_stale_s

    @staticmethod
    def pk(user_id: str, conversation_id: str) -> str:
        return "{}#{}".format(user_id, conversation_id)

    def _load(self, pk: str, limit: int) -> Tuple[List[dict], int]:
        # Strongly consistent: the next turn must see the one just written
        # (W2 PACELC, read-your-writes at twice the read cost).
        resp = self.client.query(
            TableName=self.table,
            KeyConditionExpression="pk = :pk",
            ExpressionAttributeValues={":pk": {"S": pk}},
            ScanIndexForward=False,
            Limit=max(1, limit) + 1,
            ConsistentRead=True,
        )
        items = resp.get("Items", [])
        if items and items[0].get("status", {}).get("S") == "pending":
            age = time.time() - int(items[0].get("created_at", {"N": "0"})["N"])
            if age < self.pending_stale_s:
                raise ConversationConflict(pk)   # another request is answering right now
        next_turn = int(items[0]["turn"]["N"]) + 1 if items else 0
        messages = []
        for item in reversed(items[:limit]):
            if item.get("status", {}).get("S") != "done":
                continue  # a claimed or abandoned turn is not history
            messages.append({"role": "user", "content": item["user_text"]["S"]})
            messages.append({"role": "assistant", "content": item["assistant_text"]["S"]})
        return messages, next_turn

    async def load(self, user_id: str, conversation_id: str, limit: int) -> Tuple[List[dict], int]:
        return await asyncio.to_thread(self._load, self.pk(user_id, conversation_id), limit)

    def _begin(self, pk: str, turn: int, user_text: str) -> None:
        try:
            self.client.put_item(
                TableName=self.table,
                Item={"pk": {"S": pk}, "turn": {"N": str(turn)}, "status": {"S": "pending"},
                      "user_text": {"S": user_text}, "created_at": {"N": str(int(time.time()))},
                      "ttl": {"N": str(int(time.time()) + self.ttl_s)}},
                ConditionExpression="attribute_not_exists(pk)",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                raise ConversationConflict(pk) from exc
            raise

    async def begin_turn(self, user_id, conversation_id, turn, user_text) -> None:
        await asyncio.to_thread(self._begin, self.pk(user_id, conversation_id), turn, user_text)

    def _complete(self, pk: str, turn: int, assistant_text: str, output_tokens: int) -> None:
        self.client.update_item(
            TableName=self.table,
            Key={"pk": {"S": pk}, "turn": {"N": str(turn)}},
            UpdateExpression="SET #s = :done, assistant_text = :a, output_tokens = :o",
            ConditionExpression="#s = :pending",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":done": {"S": "done"}, ":pending": {"S": "pending"},
                                       ":a": {"S": assistant_text}, ":o": {"N": str(output_tokens)}},
        )

    async def complete_turn(self, user_id, conversation_id, turn, assistant_text, output_tokens=0):
        await asyncio.to_thread(self._complete, self.pk(user_id, conversation_id), turn,
                                assistant_text, output_tokens)

    def _abort(self, pk: str, turn: int) -> None:
        self.client.delete_item(
            TableName=self.table,
            Key={"pk": {"S": pk}, "turn": {"N": str(turn)}},
            ConditionExpression="#s = :pending",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":pending": {"S": "pending"}},
        )

    async def abort_turn(self, user_id, conversation_id, turn) -> None:
        try:
            await asyncio.to_thread(self._abort, self.pk(user_id, conversation_id), turn)
        except ClientError:
            pass  # already completed or gone: nothing to compensate


class MemoryRepository:
    """Cross-chat memory: what a keyed user told the assistant in earlier chats.

    One item per user in the conversations table, pk = '<user>#!memory', turn = 0.
    A conversation id may hold only letters, digits and '-', so no conversation's
    pk can ever equal it. Read-modify-write without a version check: two parallel
    requests that both teach a new fact can drop one of them (last write wins),
    which is acceptable for convenience data. TTL keeps it at most ttl_days after
    the last change; DELETE /v1/memory removes it at once."""

    def __init__(self, table_name: str, client=None, ttl_days: int = 30):
        self.table = table_name
        self.client = client or dynamodb_client()
        self.ttl_s = int(ttl_days * 86400)

    @staticmethod
    def key(user_id: str) -> dict:
        return {"pk": {"S": "{}#!memory".format(user_id)}, "turn": {"N": "0"}}

    def _get(self, user_id: str) -> dict:
        item = self.client.get_item(TableName=self.table, Key=self.key(user_id),
                                    ConsistentRead=True).get("Item")
        return json.loads(item["facts"]["S"]) if item else {}

    async def load(self, user_id: str) -> dict:
        return await asyncio.to_thread(self._get, user_id)

    def _put(self, user_id: str, memory: dict) -> None:
        now = int(time.time())
        item = dict(self.key(user_id))
        item.update({"facts": {"S": json.dumps(memory, ensure_ascii=False)},
                     "updated_at": {"N": str(now)}, "ttl": {"N": str(now + self.ttl_s)}})
        self.client.put_item(TableName=self.table, Item=item)

    async def save(self, user_id: str, memory: dict) -> None:
        await asyncio.to_thread(self._put, user_id, memory)

    def _delete(self, user_id: str) -> None:
        self.client.delete_item(TableName=self.table, Key=self.key(user_id))

    async def forget(self, user_id: str) -> None:
        await asyncio.to_thread(self._delete, user_id)


def ensure_local_tables(client, api_keys_table: str, conversations_table: str) -> None:
    """Local development only (DynamoDB Local in docker-compose): create the two
    tables if missing, like the W6 compose 'describe-table || create-table' step.
    On AWS the CDK stack owns the tables."""
    existing = set(client.list_tables().get("TableNames", []))
    if api_keys_table and api_keys_table not in existing:
        client.create_table(TableName=api_keys_table, BillingMode="PAY_PER_REQUEST",
                            AttributeDefinitions=[{"AttributeName": "key_hash", "AttributeType": "S"}],
                            KeySchema=[{"AttributeName": "key_hash", "KeyType": "HASH"}])
    if conversations_table and conversations_table not in existing:
        client.create_table(TableName=conversations_table, BillingMode="PAY_PER_REQUEST",
                            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"},
                                                  {"AttributeName": "turn", "AttributeType": "N"}],
                            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"},
                                       {"AttributeName": "turn", "KeyType": "RANGE"}])
