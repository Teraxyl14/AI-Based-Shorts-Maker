# Project Aether — Local Setup, Launch & Full Run Guide

Everything runs locally on Windows + Docker Desktop (WSL2 backend) with an NVIDIA GPU (developed on an RTX 5080 Laptop, 16 GB VRAM). All data, models and caches live on the **M:** drive.

> [!NOTE]
> Status (Dec 2026): Division 2 (input video → shorts) and the web studio are working end-to-end. Division 1 (from-scratch 1-minute videos) runs, but its output quality is still being fixed (VAE/TTS fixes landed; Wan VRAM thrashing at ~15.4 GB still open). See "Known issues" below.

---

## 1. Services

| Container | Port | Role |
|---|---|---|
| `aether-orchestrator` | `8888` | Pipeline orchestrator + embedded web studio (frontend + REST API) |
| `aether-vllm-brain` | `8000` | Qwen3-VL-8B FP8 (editorial selection, script writing). Sleeps between phases to free VRAM |
| `aether-nats` | `4222`, `8222` | Job message bus (JetStream) |
| `aether-comfyui` | `8188` | Optional (compose profile), legacy ComfyUI Wan workflow |

Host folders (bind-mounted into the containers):

| Host path | Contents |
|---|---|
| `M:\Projects\ProjectAether\models\` | Model weights + `HF_HOME` / `TORCH_HOME` caches |
| `M:\Projects\ProjectAether\data\input_videos\` | Drop source videos here (Division 2) |
| `M:\Projects\ProjectAether\data\output_shorts\<hash>\` | Division 2 outputs: `short_N.mp4`, thumbnails, `metadata.json` |
| `M:\Projects\ProjectAether\data\narrative_renders\job_<id>\` | Division 1 outputs: `master_narrative_short_1080p30.mp4` |

## 2. One-time setup

1. Install Docker Desktop (WSL2 backend) and a current NVIDIA driver. Set Docker's disk image location to M: (Settings → Resources → Advanced).
2. Keep WSL swap off C: — `%USERPROFILE%\.wslconfig`:
   ```ini
   [wsl2]
   memory=24GB
   swap=32GB
   swapfile=M:\\wsl_swap.vhdx
   ```
   Recommended: move the Windows paging file to M: as well (System Properties → Advanced → Performance → Virtual memory). During Wan renders `C:\pagefile.sys` has grown past 40 GB.
3. Clone and configure:
   ```powershell
   cd M:\Projects
   git clone https://github.com/Teraxyl14/AI-Based-Shorts-Maker.git ProjectAether
   cd ProjectAether
   # create .env (not committed) with any tokens you need, e.g. HF_TOKEN=...
   ```
4. Build the image (first time or after changing `wsl2_gpu/Dockerfile.unified` / `requirements-unified.txt`):
   ```powershell
   docker compose build orchestrator
   ```
   Model weights download into `models\` on first use.

## 3. Start / check / stop

```powershell
cd M:\Projects\ProjectAether
docker compose up -d                 # nats + vllm-brain + orchestrator
docker compose ps                    # all should be "Up"
docker logs -f aether-orchestrator   # pipeline logs
```

Health checks (vLLM takes a few minutes to load on first start):
```powershell
curl.exe http://127.0.0.1:8000/v1/models     # should list Qwen/Qwen3-VL-8B-Instruct-FP8
curl.exe http://127.0.0.1:8888/api/status    # {"status":"idle", ...}
```

Open the studio: **http://127.0.0.1:8888**

Stop:
```powershell
docker compose down
```

## 4. Full run

### A. Division 2 — input video → shorts
1. Copy a video to `M:\Projects\ProjectAether\data\input_videos\` (e.g. `test_video.mp4`).
2. In the studio, pick the video and start the job, or call the API:
   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:8888/api/ingest -Method Post -ContentType application/json `
     -Body '{"video_name":"test_video.mp4","target_shorts_count":4,"framing_mode":"SMART_PORTRAIT_PAN","whisper_language":"auto"}'
   ```
3. Watch progress in the studio or `GET /api/status` (phase 1 ASR → phase 2 vision + VLM editorial → phase 3 render). A 5-minute source takes about 4 minutes.
4. Results: studio gallery, or `data\output_shorts\<hash>\short_1.mp4 …`. List via `GET /api/shorts`; stream via `GET /api/media/<hash>/short_1.mp4` (supports HTTP Range).

Re-running the same video skips already-extracted ranges. To start fresh, remove that video's entry from `data/extracted_ranges.json` and delete its `data/output_shorts/<hash>` folder.

### B. Division 1 — from-scratch 1-minute 9:16 video
1. In the studio's generative tab enter a topic and optional style, or:
   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:8888/api/generative/story -Method Post -ContentType application/json `
     -Body '{"topic":"A lighthouse keeper befriends a lost whale","style":"1990s Studio Ghibli watercolor storybook"}'
   ```
   Optional fields: `genre` (default `PHOTOREAL_CINEMATIC`), `narrative_mode` (default `SINGLE_CONTINUOUS_STORY`).
2. Monitor with `GET /api/generative/status`. Expect a long run (tens of minutes per video on 16 GB VRAM).
3. Results: `GET /api/generative/videos`, the studio gallery, or `data\narrative_renders\job_<id>\master_narrative_short_1080p30.mp4`.

## 5. Tests

```powershell
python -m pytest tests -q                                       # host
docker exec aether-orchestrator python3 -m pytest /app/tests -q # container
npx playwright test --reporter=list                             # browser E2E (studio must be running)
```
Last full results: host 639 passed / 4 skipped, container 638 passed / 5 skipped, Playwright UI 5 passed.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| GPU out of memory / stuck job | `docker restart aether-orchestrator` (the vLLM container sleeps/wakes automatically) |
| vLLM not responding | `docker logs aether-vllm-brain`; `docker restart aether-vllm-brain` |
| M: filling up | `docker builder prune -f`; `docker image prune -f` |
| C: filling up | Check `C:\pagefile.sys` (move paging file to M:) and `%LOCALAPPDATA%\Temp` |
| `publication_history.json` | Must stay `[]` unless you intentionally publish |

## 7. Known issues (open work)

- **Division 1 quality**: last independent review scored 1.6/5 before the VAE/TTS/script fixes; the fixed pipeline has not completed a full re-render yet. Wan 14B with batched CFG peaked at ~15.4 GB VRAM and stalled on WDDM paging — needs a ≤12.8 GB budget.
- **Division 2 on low-res sources**: `test_video.mp4` (1080p) passed review at 4.0/5; `TestVid.mp4` (640×320) at 3.67/5. A pending fix wires `src_width`/`src_height` from `vram_orchestrator.py` into `EngagementEvaluator`.
