"""Feishu Event v2 / OpenClaw bridge adapter for Nexus Agent OS."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import time
import urllib.request
from typing import Any


def sign_nexus_webhook(body: bytes, timestamp: str, secret: str, nonce: str) -> str:
    material = f"{timestamp}.{nonce}.".encode("utf-8") + body
    return hmac.new(secret.encode("utf-8"), material, hashlib.sha256).hexdigest()


def verify_feishu_v2_signature(
    timestamp: str, nonce: str, encrypt_key: str, raw_body: bytes, received_sig: str
) -> bool:
    expected = hashlib.sha256(f"{timestamp}{nonce}{encrypt_key}".encode("utf-8") + raw_body).hexdigest()
    return hmac.compare_digest(expected, received_sig.strip().lower())


def forward_event(
    endpoint_url: str,
    payload: dict[str, Any],
    webhook_secret: str,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ts = str(int(time.time()))
    nonce = hashlib.sha256(raw + ts.encode("utf-8")).hexdigest()[:12]
    sig = sign_nexus_webhook(raw, ts, webhook_secret, nonce)
    headers = {
        "Content-Type": "application/json",
        "X-Timestamp": ts,
        "X-Nonce": nonce,
        "X-Signature": sig,
        "X-Idempotency-Key": str(payload.get("header", {}).get("event_id", "")),
    }
    if dry_run:
        return {"dry_run": True, "url": endpoint_url, "headers": headers, "body": payload}
    req = urllib.request.Request(endpoint_url, data=raw, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return {"status": resp.status, "response": json.loads(resp.read().decode("utf-8"))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus Feishu / OpenClaw bridge helper")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--endpoint", default=os.getenv("NEXUS_WEBHOOK_URL", "http://127.0.0.1:8780/api/webhooks/feishu"))
    parser.add_argument("--secret", default=os.getenv("NEXUS_WEBHOOK_SECRET", "nexus-dev-secret-change-me"))
    args = parser.parse_args()
    sample = {
        "header": {"event_id": "bridge-sample-0001", "event_type": "aftersales.triage", "source": "openclaw_bridge"},
        "event": {"query": "耳机签收 5 天左耳无声，电话 13800138000", "sku": "HD-ANC-3", "days_since_delivery": 5},
    }
    print(json.dumps(forward_event(args.endpoint, sample, args.secret, dry_run=True), ensure_ascii=False, indent=2))
    return 0 if args.check else 0


if __name__ == "__main__":
    raise SystemExit(main())
