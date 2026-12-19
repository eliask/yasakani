# Clef-2 decisions and optional literal extraction

## Original Cloudflare checkpoint

Use `serve-clef` for the original BF16 text and vision backbone and its matching joint
head. This Transformers backend defaults to decisions only. It needs no `.yskn`
conversion, Swift weights or native library. It loads local safetensors,
not Python code from the checkpoint.

```sh
python -m pip install './python[clef-full]'
hf download Cloudflare/clef-2 --local-dir clef-2
yasakani serve-clef --checkpoint clef-2 --port 8765
```

Allow about 107 GiB of disk space for the release. CPU mode maps the shards
and gathers n-gram rows on demand. On a machine with limited RAM, paging
through the experts can make requests slow. `--device cuda` places the text and vision
layers on the GPU while keeping n-gram and output lookups on CPU.
The head computes in FP32. The model ID is `Cloudflare/clef-2`.
Use `POST /v1/systemone` with the example below. Generation routes always
return 404. Extraction is disabled unless a pointer head is supplied.
Text requests skip the vision pass.

## Optional pointer head

The [50K pointer-v2 release](https://huggingface.co/audreyt/clef-2-pointer/tree/ef429083eb5f81d6401a4e9ecb6a21b18d72b414)
provides `clef-pointer-v2-50k.npz` separately from the original weights.
Verify the file's SHA-256 against the release manifest. Then start the
server with both paths:

```sh
yasakani serve-clef --checkpoint clef-2 --pointer-head clef-pointer-v2-50k.npz --port 8765
```

`GET /v1/models` now advertises `extraction.head: pointer-v2`. The same
resident model handles decisions and `POST /v1/clairic` (alias `POST
/v1/extract`). For example:

```json
{
  "state": "The workshop took place on 12 May 2026.",
  "fields": {"day": {"type": "date", "instructions": "When was the workshop?"}}
}
```

Each extraction makes one prefill and reads four query positions per field
at each full-attention layer. There is no generation loop. The plain v2
head supports up to 32 named fields of type `text`, `number`, `date` or
`time`, and at most 32,768 source tokens times fields within the model's
16,384-token context. Each non-null answer includes the literal interval
(`span` for text and `source_span` for typed values), measured in Unicode
code points, with an exclusive end. The head can abstain or point to the
wrong occurrence of repeated text. It cannot perform arithmetic, resolve
relative dates or extract from images. Image decisions remain available.

## Request

Send a JSON body such as:

```json
{
  "state": "Paris is in France.",
  "questions": {
    "fact": {"type": "noul", "instructions": "Is Paris in France?"},
    "country": {"type": "choice", "instructions": "Which country contains Paris?",
                "criteria": {"fr": "France", "de": "Germany"}}
  }
}
```

One prefill supplies final states for all tokens and output embedding rows for
the options. The head runs in FP32 on CPU. Its on-disk weights are 208 MiB;
allow additional RAM for FP32 weights and activations. It generates no tokens.
Responses use YASAKANI's existing `noul`, `choice` and `score` conventions,
including concentration for confidence. Use text or JSON with `debias: "none"`
(the default). Add up to four still images in `images`, in the order you want
the model to see them. Each entry is a `data:image/png;base64,...` URL or
an object with `mediaType` and `base64`. The server reads no remote URLs or
local paths. Images follow the state and precede the questions. The 16,384
token limit includes all image grids, the state and the question schema.
Video and oversized requests are rejected.

For example, with `receipt.png` in the current folder:

```python
import base64
import json
from pathlib import Path

print(json.dumps({
    "state": "Review this receipt.",
    "images": [{"mediaType": "image/png", "base64": base64.b64encode(Path("receipt.png").read_bytes()).decode()}],
    "questions": {"legible": {"type": "noul", "instructions": "Is the total legible?"}},
}))
```

Pipe the output to `curl -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8765/v1/systemone`.

The encoder and head adapt [Cloudflare's Apache-2.0 reference](https://huggingface.co/Cloudflare/clef-2/blob/main/joint_schema_model.py).

## What was verified

`serve-clef` ran the text weights and head from `Cloudflare/clef-2` revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df` on Linux arm64 (Python 3.12.15,
PyTorch 2.15.0+cpu, Transformers 5.27.1, safetensors 0.8.0, four CPU threads).
The Paris example and its Berlin counterpart each used 209 input tokens
and zero output tokens. In the second record the state was "Berlin is in
Germany." and both questions replaced Paris with Berlin.

| Record | P(city is in France) | Top country | HTTP time |
| --- | ---: | --- | ---: |
| Paris | 0.99688 | France (0.99900) | 44.63 s |
| Berlin | 0.00107 | Germany (0.99814) | 45.50 s |

The full-checkpoint CUDA option was not tested.

With the released head (SHA-256 `c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55`)
and identical synthetic FP32 states and lexical rows, a mixed 286-token
record matched the reference question and option spans. The largest absolute
logit difference was `1.2e-7`. This comparison isolates the head.

## Native Qwen4 engine

`serve-clef` can also run the backbone on YASAKANI's native Qwen4 engine. It
needs `yskn_q4_prefill_hidden`, which returns every token's final hidden state.
Use a current Vulkan (`src/qwen4_vk`) or CUDA (`-DYSKN_WITH_QWEN4=ON`)
build. Pass `--dll FILE` to select the library. `--device cuda` without
`--weights` still selects the original Transformers backend. Build the trellis
kernel as described in `tools/convert/README.md`, convert the release once, then
pass the converted weights and the PLE sidecar:

```sh
python -m pip install './python[clef]'
python tools/convert/qwen4_lnord_convert.py --checkpoint clef-2 --work work --out-dir out \
    --profiles p1_max32 --hc-dtype q8_32 --ple-mode q4 --cal-windows 32 --cal-len 1024 \
    --native tools/convert/native/build/bin/libyskn_trellis.so
yasakani serve-clef --checkpoint clef-2 --weights out/qwen4_p1_max32.yq4 --ple out/qwen4.ple4 --port 8765
```

`p1_max32` keeps the experts in LNORD K=8 and the dense, hyper-connection,
embedding and head weights in Q8_32: 17.9 GiB, plus a 9.8 GiB PLE sidecar. The
original checkpoint is still required. The joint head and the tokenizer come
from it, and so do the option rows, which are read from the BF16 output
embedding rather than the quantized copy. The engine keeps a BF16 KV cache
and generates no tokens. This backend scores text and JSON; requests with
images are rejected. For literal extraction add the same `--pointer-head`
file as above. The native library must report `prefill_pointer=1` as well
as `prefill_hidden=1`. A library without the requested capability is
rejected at startup.

On a GB10 (DGX Spark), build the trellis kernel with
`-DYSKN_TRELLIS_CUDA_ARCHS=121`, and set `CU_CTX_SCHED_BLOCKING_SYNC` on the
CUDA primary context before PyTorch starts, for example with
`cuDevicePrimaryCtxSetFlags` from a `sitecustomize.py` on `PYTHONPATH`. There,
CUDA's default spin-wait synchronization intermittently misses GPU completions,
which slows the conversion severalfold and can stall it for minutes.

Weights converted from revision `0fe0dd34811ce7402715d7f37ea48ae3147394df` by
the converter in `tools/convert` at `006f290` ran on an Apple M2 Max under
Asahi Linux (Mesa Honeykrisp Vulkan). The Paris and Berlin records above each
used 209 input tokens:

| Record | P(city is in France) | Top country | HTTP time |
| --- | ---: | --- | ---: |
| Paris | 0.99738 | France (0.99918) | 2.23 s |
| Berlin | 0.00118 | Germany (0.99815) | 2.02 s |

The largest difference from the BF16 run is 0.0005, in P(city is in France)
for Paris. A repeat request returned identical scores, and a 1,194-token
record was scored across several prefill chunks.
