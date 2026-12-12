# Local Reader

A local service for this Mac. It reads an image or a PDF, writes a clean text version and a short summary, and speaks both with Kokoro on Apple Silicon.

The web page is at [http://127.0.0.1:8000](http://127.0.0.1:8000) after you start the server. One Python process stays up so the speech model is loaded once.

## How a PDF is read

Each page is classified before any model call.

| Page | What you see | What the app does |
| --- | --- | --- |
| Digital text | A real text layer, dense enough to read | Reads the text from the file |
| Digital text plus a figure | Body text and a large chart or photo | Reads the text from the file, then asks the vision model to describe the figure |
| Scan with an OCR layer | A full-page image plus hidden selectable text | Reads that OCR layer |
| Scan | A full-page image and little or no text | Renders the page and sends it to the vision model |
| Vector lettering | Glyphs drawn as paths | Renders the page and sends it to the vision model |
| Blank | No text and no image | Skips the page |

Pages are read together, up to 40 by default, with up to 4 vision calls in flight. The summary covers the whole document. Long documents are summarized in sections, then those sections are summarized again. Running headers and footers that repeat across pages are dropped before the summary.

A single image is always a vision page.

## Memory

These are planning figures for a 64 GB Mac mini, so the models can stay resident between requests.

| Piece | Resident size |
| --- | --- |
| FastAPI process | about 300 MB |
| `qwen2.5vl:32b` in Ollama, 4-bit | about 20.5 GB |
| KV cache, 4 slots, q8_0, 8K context | about 4 GB |
| Kokoro 82M through MLX | about 0.6 GB |

`scripts/setup_ollama.sh` sets Ollama's parallel slots, KV cache type, context length, and keep-alive. Every API call also sends `keep_alive=-1`, so a request keeps the vision model loaded even before that script is run. Speech uses one Kokoro copy. A second Uvicorn worker would load it again, so the server always runs with one worker.

## Setup

Use Python 3.12. The system `python3` on this Mac may be newer than the MLX wheels.

```bash
cd /Users/lakshmana/projects/img_txt_aud
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Generate a key before you expose the service past localhost, and put it in `.env`:

```bash
python3.12 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Prepare Ollama and pull the vision model (about 20 GB):

```bash
./scripts/setup_ollama.sh
ollama pull qwen2.5vl:32b
```

The first server start downloads Kokoro into the Hugging Face cache under your home directory. English speech uses the `misaki[en]` extra and the `en_core_web_sm` model, both listed in `requirements.txt`.

`qwen2.5vl:32b` is not in the local Ollama library yet. Digital PDFs can still be extracted before that pull finishes. Summary and scanned pages wait for the model.

## Run

```bash
./scripts/serve.sh
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The page accepts a PNG, JPEG, WEBP, or PDF, shows the per-page classification, and plays the summary and the full reading.

With an empty `API_KEY`, only this machine should be able to reach the port. The process refuses to bind anything other than localhost until `API_KEY` is at least 16 characters.

Curl, waiting for the whole job:

```bash
curl -X POST "http://127.0.0.1:8000/process-image" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/document.pdf" \
  -F "voice=af_heart" \
  -F "speed=1"
```

The page uses the async job API instead, so a long PDF can show progress:

```bash
curl -X POST "http://127.0.0.1:8000/api/jobs" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/document.pdf" \
  -F "voice=af_heart"

curl "http://127.0.0.1:8000/api/jobs/JOB_ID" -H "X-API-Key: $API_KEY"
```

`GET /api/health` needs no key. It reports whether each model is resident.

Voices you can pass: `af_heart`, `af_bella`, `af_nova`, `af_sky`, `am_adam`, `am_echo`, `bf_alice`, `bf_emma`, `bm_daniel`, `bm_george`. Other Kokoro ids such as `jf_alpha` work too. The language code is chosen from the voice prefix.

## Remote access

Leave Uvicorn on `127.0.0.1:8000`. Put Caddy, or Tailscale, in front of it. `deploy/Caddyfile` proxies a Tailscale name to the local port. Set `API_KEY` in `.env` before anyone else on the tailnet can open the page. The browser stores the key in the tab and sends `X-API-Key`. Audio players cannot set headers, so finished jobs include a token that is valid only for that file.

Keep the router's public port forward closed for 8000 and for the proxy port.

## Start at login

```bash
cp deploy/com.local.multimodal-ai.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.multimodal-ai.plist
```

Logs go to `~/Library/Logs/multimodal-ai.log` and `multimodal-ai.err`. The agent reads `.env` through the Python process. To stop it:

```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.local.multimodal-ai.plist
```

## Cleanup

Job uploads, page renders, and wav files live in `data/jobs/<id>/`. The server deletes folders older than `RETENTION_MINUTES` (60 by default). `scripts/cleanup.sh` does the same sweep if you also want cron:

```bash
*/30 * * * * /Users/lakshmana/projects/img_txt_aud/scripts/cleanup.sh
```

## Tests

```bash
source venv/bin/activate
pytest
```

The tests build digital, scanned, searchable-scan, mixed, and blank PDFs and check the classifier. They also exercise API key rejection and a text PDF that is extracted while the vision model is absent.
