"""Optional adapter for the supplemental feed. No access to validator storage needed."""

import os
from pathlib import Path
from functools import lru_cache


@lru_cache
def store():
    import boto3
    from botocore.config import Config

    env = Path(os.environ["SITE_ENV"])
    vals = {}
    for line in env.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip().removeprefix("TEUTONIC_SITE_R2_")] = (
                v.strip().strip('"').strip("'")
            )
    bucket = vals["BUCKET"]
    if bucket != "teutonic-site":
        raise ValueError("incorrect bucket")
    return bucket, boto3.client(
        "s3",
        endpoint_url=vals["ENDPOINT"],
        aws_access_key_id=vals["ACCESS_KEY_ID"],
        aws_secret_access_key=vals["SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            connect_timeout=6,
            read_timeout=15,
            retries={"max_attempts": 2},
        ),
    )


def put(name, body):
    if name not in ("blocks.json", "live.json"):
        raise ValueError("unknown dashboard feed")
    bucket, client = store()
    client.put_object(
        Bucket=bucket,
        Key="dashboard-v4/" + name,
        Body=body,
        ContentType="application/json; charset=utf-8",
        CacheControl="no-cache, must-revalidate",
    )
