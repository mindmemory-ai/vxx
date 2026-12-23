# VXX

A malware generative-function modeling prototype for defensive security research. Two generative targets:

- **Target A (`decompiled`)**: binary → ClamAV verdict → family labeling → decompile to C (Ghidra / Claude+REA dual engine) → virus library → full fine-tune a "decompiled-C generative model".
- **Target B (`source`)**: source snippets or GitHub repos → standalone corpus (not in the virus library) → full fine-tune a "source-C generative model".

Training uses [ChunkFT](https://github.com/misonsky/chunk) (NeurIPS 2026) to full fine-tune a small model.

## Setup

1. **WSL2 memory** — edit `%UserProfile%\.wslconfig` on the Windows side:

   ```ini
   [wsl2]
   memory=48GB
   processors=24
   swap=8GB
   ```

   then `wsl --shutdown`.

2. **External tools**:
   - ClamAV (`clamscan`)
   - Ghidra (`analyzeHeadless`, for `decompile.engine=ghidra`)
   - `claude` + REA (`npx rea-agents setup`, for `decompile.engine=claude`; REA needs Node 22.19+)
   - `git` (Target B, GitHub clones)
   - `aria2c` (torrent input)

3. **ChunkFT**: `git clone https://github.com/misonsky/chunk third_party/chunk`

4. **Dependencies**: `pip install -e ".[dev]"` (torch/transformers must match the GPU's CUDA)

## Configuration

Copy `config/local.yaml` and adjust; use `config/lab.yaml` for lab machines. The key knobs are each target's `model` / `data_source` / `enabled` and `decompile.engine` (ghidra | claude).

## Usage

```bash
malgen doctor                          # preflight (memory/VRAM/tools)
malgen ingest <file|archive|torrent>   # feed Target A (auto-detects input type)
malgen source --text "<C code>"        # feed Target B (snippet)
malgen source --github <url>           # feed Target B (GitHub repo)
malgen run                             # run Target A pipeline (scan→decompile→corpus→train)
malgen train [decompiled|source|all]   # train by target
malgen watch                           # poll the inbox and auto-ingest
malgen serve                           # start the inference API + web console
```

Web console (`malgen serve`): open `http://127.0.0.1:8000/` — overview, config, training supervision, results, virus library, corpus library.

Inference API (`malgen serve`): `POST /generate`, `POST /logprob`, `POST /embed` (each with a `target_id`).

## Security

- Unpacked/downloaded content is treated as untrusted (zip-slip / zip-bomb guards in `malgen.ingest`).
- With `decompile.engine=claude`, samples are sent to the model provider and malicious binaries may contain prompt-injection strings; AI output is stored only, never executed, and the `engine` source is recorded. Clear sensitive samples through lab data policy before using the AI engine.
