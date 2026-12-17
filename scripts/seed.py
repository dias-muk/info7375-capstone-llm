"""Upload the GGUF model file to S3 (this course's "seed" step for the LLM week).

The Gist pattern does not work for a 1-3 GB binary, so the model goes to S3
and the ModelFetcher init container pulls it at task start.

Usage:
  python3 scripts/seed.py --file models/Qwen3.5-2B-Q4_K_M.gguf \
      --bucket $MODEL_BUCKET --key models/Qwen3.5-2B-Q4_K_M.gguf
"""
import argparse
import os
import sys
import time

import boto3
from boto3.s3.transfer import TransferConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--bucket", default=os.environ.get("MODEL_BUCKET"))
    parser.add_argument("--key", required=True)
    args = parser.parse_args()

    if not args.bucket:
        print("Set --bucket or export MODEL_BUCKET")
        return 1
    if not os.path.exists(args.file):
        print("File not found: {}".format(args.file))
        return 1

    size = os.path.getsize(args.file)
    s3 = boto3.client("s3")
    try:
        head = s3.head_object(Bucket=args.bucket, Key=args.key)
        if head["ContentLength"] == size:
            print("Already uploaded with matching size ({:.1f} MB). Nothing to do.".format(size / 1e6))
            return 0
    except s3.exceptions.ClientError:
        pass

    print("Uploading {} ({:.1f} MB) to s3://{}/{}".format(args.file, size / 1e6, args.bucket, args.key))
    start = time.time()
    config = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=8)
    s3.upload_file(args.file, args.bucket, args.key, Config=config)
    print("Done in {:.0f}s".format(time.time() - start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
