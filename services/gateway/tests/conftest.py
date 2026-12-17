import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# main.py reads its configuration at import time, so set it before any test imports it.
os.environ.update({
    "INFERENCE_URL": "http://fake-llama",
    "SAFETY_MODE": "strict",
    "SECRET_IN_PROMPT": "true",
    "ADMIN_API_KEY": "test-admin",
    "EMIT_METRICS": "false",
    "INFERENCE_SLOTS_TOTAL": "2",
    "ADMISSION_QUEUE": "0",
    "MAX_TOKENS_CAP": "512",
    "CTX_PER_SLOT": "2048",
    "MAX_INPUT_CHARS": "20000",
    "METRICS_POLL_S": "3600",
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
})
