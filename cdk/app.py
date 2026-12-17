#!/usr/bin/env python3
"""CDK entry point for the INFO7375 capstone LLM serving stack."""
import os

import aws_cdk as cdk

from stack import LlmServingStack

app = cdk.App()
LlmServingStack(
    app,
    "LlmServingStack",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
    ),
)
app.synth()
