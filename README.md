# llama-gate-proxy

Queue admission proxy for a local LLM inference engine. It sits in
front of one engine at a time (ninfer, or basalt from the Adamant
fork) and answers on a fixed port, so clients never change their
endpoint when the engine changes.

The policy is small. A request goes upstream as soon as the GPU can
take it. The proxy parks a request only when the model is suspended
and VRAM is at or above the threshold. A parked request waits in a
FIFO queue until room appears or the hold timeout expires. The
proxy never wakes the model itself, because the engine wakes on any
generation request.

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

## Works both ways with ComfyUI-VRAM-Purge

This proxy and [comfyui-vram_purge-plugin](https://github.com/yusrmuttaqien/comfyui-vram_purge-plugin)
cover the two directions of one shared GPU, so neither half can
stall the other.

The plugin frees, this proxy admits. When ComfyUI is done, its Purge
VRAM button, its deep purge, or its LLM Unload node returns GPU
memory. This proxy watches the nvidia-smi reading, and parked
generation requests go upstream the moment the reading drops below
the threshold.

This proxy unblocks, the plugin acts. The LLM Unload node first asks
the engine which models are loaded, and that call passes through
this proxy. Routes that free memory are exempt from the parking
rule, so the question reaches the engine even while generation
traffic waits. Without that exemption the pair would deadlock: the
unload never answers, so the memory is never freed, so the reading
this gate waits for never drops.

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python gate.py --listen 0.0.0.0:30001 --upstream http://127.0.0.1:30000
curl -s localhost:30001/_gate/status
```

## Files

- `gate.py` is the proxy. Python 3, aiohttp only.
- `local-ai` is the supervisor script used on my box. It starts the
  engine and the gate for a chosen mode (ninfer or strata). The
  defaults carry my paths under `/mnt/AI`. Every knob is an
  environment variable, so treat it as a working example rather
  than a universal launcher.

## Status

Running in daily use on an RTX 4060 Ti (16 GB) with quantized
models up to 256K context. See the module docstring in `gate.py`
for the full admission design and the log format.
