"""
quant-ai-notify-forwarder — AWS Lambda triggered by the SNS `quant-ai-training`
topic. Formats the training event and forwards it to a Discord webhook.

Zero third-party deps (urllib only) so it deploys as a single-file zip — no
Lambda layer needed. DISCORD_WEBHOOK is injected as an environment variable.
"""

import json
import os
import urllib.request


def lambda_handler(event, context):
    webhook = os.environ.get("DISCORD_WEBHOOK", "")
    forwarded = 0

    for rec in event.get("Records", []):
        sns = rec.get("Sns", {})
        subject = sns.get("Subject") or "Quant AI"
        raw = sns.get("Message", "")
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            data = {"message": raw}

        lines = [f"**📡 {subject}**"]
        if isinstance(data, dict):
            for k, v in data.items():
                lines.append(f"• **{k}**: `{v}`")
        else:
            lines.append(str(data))
        content = "\n".join(lines)[:1900]

        print(f"[forwarder] subject={subject} payload={json.dumps(data)[:400]}")

        if webhook:
            body = json.dumps({"content": content}).encode("utf-8")
            req = urllib.request.Request(
                webhook,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "quant-ai-notify-forwarder",  # Discord 403s without a UA
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    print(f"[forwarder] discord status={resp.status}")
                forwarded += 1
            except Exception as e:  # noqa: BLE001 — best-effort notifier
                print(f"[forwarder] discord post FAILED: {e}")

    return {"statusCode": 200, "forwarded": forwarded}
