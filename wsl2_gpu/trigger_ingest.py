"""
Project Aether — Manual Ingest Trigger (Container-Internal)

Publishes a video.ingest event to NATS JetStream from inside the
orchestrator container.

Usage (inside container):
    python wsl2_gpu/trigger_ingest.py <path_to_video>
    python wsl2_gpu/trigger_ingest.py               # defaults to /data/input_videos/input.mp4
"""
import asyncio
import hashlib
import json
import os
import sys
import time
from typing import Optional

import nats


async def trigger_ingest(
    nats_url: str,
    source_path: str,
    target_shorts_count: Optional[int] = None,
    framing_mode: Optional[str] = None,
    content_profile: Optional[str] = None,
    vlm_persona: Optional[str] = None,
    whisper_language: Optional[str] = None,
) -> dict:
    """Publishes a video.ingest event with full pipeline configuration to NATS JetStream."""
    resolved_count = int(target_shorts_count or os.getenv("AETHER_TARGET_SHORTS", 4))
    resolved_framing = str(framing_mode or os.getenv("AETHER_FRAMING_MODE", "CINEMATIC_3ZONE_916"))
    resolved_profile = str(content_profile or os.getenv("AETHER_CONTENT_PROFILE", "AUTO"))
    resolved_persona = str(vlm_persona or os.getenv("AETHER_VLM_PERSONA", "VIRAL_HOOK"))
    resolved_lang = str(whisper_language or os.getenv("AETHER_WHISPER_LANGUAGE", "auto"))

    file_size = os.path.getsize(source_path) if os.path.exists(source_path) else 0
    now = time.time()

    payload = {
        "source_path": source_path,
        "file_size": file_size,
        "timestamp": now,
        "target_shorts_count": resolved_count,
        "framing_mode": resolved_framing,
        "content_profile": resolved_profile,
        "vlm_persona": resolved_persona,
        "whisper_language": resolved_lang,
    }

    nc = await nats.connect(nats_url)
    try:
        js = nc.jetstream()
        # 5-second bucketed Nats-Msg-Id prevents duplicate triggers from racing callers
        bucket = int(now // 5)
        dedup_seed = f"{os.path.basename(source_path)}:{bucket}"
        msg_id = hashlib.md5(dedup_seed.encode("utf-8")).hexdigest()
        await js.publish(
            "video.ingest",
            json.dumps(payload).encode("utf-8"),
            headers={"Nats-Msg-Id": msg_id},
        )
        print(f"Published ingest event for: {source_path}")
    finally:
        await nc.close()
    return payload


async def main():
    target_shorts_count = int(os.getenv("AETHER_TARGET_SHORTS", 4))
    if len(sys.argv) > 2 and sys.argv[-1].isdigit():
        target_shorts_count = int(sys.argv[-1])
        source_path = " ".join(sys.argv[1:-1])
    elif len(sys.argv) > 1:
        source_path = " ".join(sys.argv[1:])
    else:
        source_path = "/data/input_videos/input.mp4"

    nats_url = os.getenv("NATS_URL", "nats://nats:4222")
    await trigger_ingest(
        nats_url=nats_url,
        source_path=source_path,
        target_shorts_count=target_shorts_count,
    )


if __name__ == "__main__":
    asyncio.run(main())
