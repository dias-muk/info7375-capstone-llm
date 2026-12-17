"""Init container: copy the GGUF model from S3 to the shared task volume.

Runs once per task, exits 0 on success. llama-server starts only after this
container exits successfully (ECS container dependency condition SUCCESS).

Design question for your spec: this download is part of every cold start.
Measure it in the logs ("download_seconds") and compare with the alternatives
(bake the model into the image, or mount it from EFS).
"""
import json
import os
import sys
import time

import boto3
from boto3.s3.transfer import TransferConfig

BUCKET = os.environ["MODEL_BUCKET"]
KEY = os.environ["MODEL_KEY"]
PATH = os.environ.get("MODEL_PATH", "/models/model.gguf")


def log(**fields):
    fields["component"] = "model_fetcher"
    print(json.dumps(fields), flush=True)


def main() -> int:
    s3 = boto3.client("s3")
    head = s3.head_object(Bucket=BUCKET, Key=KEY)
    size = head["ContentLength"]

    if os.path.exists(PATH) and os.path.getsize(PATH) == size:
        log(event="model_already_present", path=PATH, bytes=size)
        return 0

    log(event="download_start", bucket=BUCKET, key=KEY, bytes=size)
    start = time.time()
    config = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=8)
    tmp_path = PATH + ".part"
    s3.download_file(BUCKET, KEY, tmp_path, Config=config)
    os.replace(tmp_path, PATH)
    elapsed = time.time() - start
    log(
        event="download_complete",
        bytes=size,
        download_seconds=round(elapsed, 1),
        mb_per_second=round(size / 1e6 / max(elapsed, 0.001), 1),
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - we want the message in the logs
        log(event="download_failed", error=repr(exc))
        sys.exit(1)
