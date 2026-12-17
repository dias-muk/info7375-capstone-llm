"""Create or revoke gateway API keys (W10: API keys identify callers).

Only the SHA-256 of a key is stored; the key itself is printed once.

  # AWS (table name from the stack outputs)
  python3 scripts/api_keys.py create --user alice --table "$(get_out ApiKeysTableName)" --profile study
  # local docker-compose (DynamoDB Local on port 8008)
  python3 scripts/api_keys.py create --user alice --table llm-api-keys --endpoint http://127.0.0.1:8008
  python3 scripts/api_keys.py revoke --key dc_... --table llm-api-keys --endpoint http://127.0.0.1:8008
"""
import argparse
import hashlib
import os
import secrets
import time

import boto3


def hash_key(api_key: str) -> str:
    # Must match services/gateway/repositories.py hash_key
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("create", "revoke"):
        p = sub.add_parser(name)
        p.add_argument("--table", required=True)
        p.add_argument("--endpoint", default=None, help="DynamoDB Local URL for local runs")
        p.add_argument("--profile", default=None)
        p.add_argument("--region", default="us-east-1")
        if name == "create":
            p.add_argument("--user", required=True)
            p.add_argument("--tokens-per-min", type=int, default=None)
        else:
            p.add_argument("--key", required=True)
    args = parser.parse_args()

    if args.endpoint:
        os.environ.setdefault("AWS_ACCESS_KEY_ID", "local")
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "local")
    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    ddb = session.client("dynamodb", region_name=args.region, endpoint_url=args.endpoint)

    if args.cmd == "create":
        api_key = "dc_" + secrets.token_urlsafe(24)
        item = {"key_hash": {"S": hash_key(api_key)}, "user_id": {"S": args.user},
                "active": {"BOOL": True}, "created_at": {"N": str(int(time.time()))}}
        if args.tokens_per_min:
            item["tokens_per_min"] = {"N": str(args.tokens_per_min)}
        ddb.put_item(TableName=args.table, Item=item, ConditionExpression="attribute_not_exists(key_hash)")
        print(api_key)
    else:
        ddb.update_item(TableName=args.table, Key={"key_hash": {"S": hash_key(args.key)}},
                        UpdateExpression="SET active = :f", ExpressionAttributeValues={":f": {"BOOL": False}})
        print("revoked")


if __name__ == "__main__":
    main()
