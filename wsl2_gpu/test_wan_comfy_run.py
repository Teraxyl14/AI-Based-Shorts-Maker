"""
wsl2_gpu/test_wan_comfy_run.py
End-to-End Test for Live ComfyUI Wan 14B Inference Submission
"""

import sys
import json
import uuid
import time
import subprocess
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def main():
    print("=== Testing ComfyUI Wan 14B Live Pipeline ===")

    # 1. Generate test conditioning image
    anchor_p = BASE_DIR / "data" / "test_anchor.png"
    anchor_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", "color=c=0x0a101d:s=720x1280:d=0.1",
        "-vframes", "1", str(anchor_p)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Upload image to ComfyUI /upload/image
    boundary = uuid.uuid4().hex
    with open(anchor_p, "rb") as f:
        img_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="test_anchor.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + img_bytes + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    req = urllib.request.Request("http://127.0.0.1:8188/upload/image", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=15) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        uploaded_name = res["name"]
        print(f"✅ Uploaded conditioning image: {uploaded_name}")

    # 3. Load and mutate workflow
    wf_path = BASE_DIR / "wsl2_gpu" / "comfyui_workflows" / "wan14b_i2v_api.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)

    wf["6"]["inputs"]["image"] = uploaded_name
    wf["9"]["inputs"]["steps"] = 4

    client_id = str(uuid.uuid4())
    payload = {"prompt": wf, "client_id": client_id}
    req_p = urllib.request.Request(
        "http://127.0.0.1:8188/prompt",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req_p, timeout=15) as resp:
            p_res = json.loads(resp.read().decode("utf-8"))
            prompt_id = p_res.get("prompt_id")
            print(f"🎉 Successfully enqueued Wan 14B job! Prompt ID: {prompt_id}")
            if "node_errors" in p_res:
                print("Node errors:", p_res["node_errors"])
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8")
        print(f"HTTP Error {e.code}: {err_body}")

if __name__ == "__main__":
    main()
