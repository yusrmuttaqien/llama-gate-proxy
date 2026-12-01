# llm-gate

Queue admission proxy for a local LLM inference engine. It sits in
front of one engine at a time (ninfer, or basalt from the Adamant
fork) and answers on a fixed port, so clients never change their
endpoint when the engine changes.

The policy is small: a request goes upstream as soon as the GPU can
take it. The proxy parks a request only when the model is suspended
and VRAM is at or above the threshold, waiting in a FIFO queue until
room appears or the hold timeout expires. It never wakes the model
itself, because the engine wakes on any generation request.

## Why this exists

One consumer GPU is shared between an LLM engine and ComfyUI
workflows. Both want the memory back at the same moments. The gate
keeps the shared box predictable:

- Engine state is read with read-only probes that do not wake the
  model (`/v1/models/<id>/residency` for ninfer, `/health` for
  basalt).
- Routes that free memory are forwarded without waiting. If a
  "which models are loaded" call queued behind the VRAM rule, the
  unload could never run and the gate would wait on a reading that
  nothing can lower.
- Every parking, admission, refusal, and state change is logged.

The companion ComfyUI side lives in
[comfyui-vram_purge-plugin](https://github.com/yusrmuttaqien/comfyui-vram_purge-plugin):
ComfyUI frees VRAM, the gate notices, parked requests go.

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python gate.py --listen 0.0.0.0:30001 --upstream http://127.0.0.1:30000
curl -s localhost:30001/_gate/status
```

## Files

- `gate.py` — the proxy. Python 3, aiohttp only.
- `local-ai` — supervisor script used on my box. It starts the
  engine and the gate for a chosen mode (ninfer or strata). The
  defaults carry my paths under `/mnt/AI`; every knob is an
  environment variable, so treat it as a working example rather
  than a universal launcher.

## Status

Running in daily use on an RTX 4060 Ti (16 GB) with quantized
models up to 256K context. See the module docstring in `gate.py`
for the full admission design and the log format.
