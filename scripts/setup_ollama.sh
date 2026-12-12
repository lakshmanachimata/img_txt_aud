#!/bin/bash
# Pin Ollama's model in memory and allow four overlapping vision requests.
# This restarts the Ollama service.
set -euo pipefail

launchctl setenv OLLAMA_NUM_PARALLEL 4
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
launchctl setenv OLLAMA_CONTEXT_LENGTH 8192
launchctl setenv OLLAMA_KEEP_ALIVE -1

brew services restart ollama
echo "Ollama restarted with 4 parallel slots, q8_0 KV cache, and 8192 context."
echo "Pull the vision model with: ollama pull qwen2.5vl:32b"
