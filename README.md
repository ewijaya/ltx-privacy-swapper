# LTX Privacy Swapper — anonymizing PII in screen recordings

Screen recordings leak secrets: names, emails, API keys, card numbers. Blur boxes are ugly and
error-prone. This project replaces on-screen PII with **realistic, consistent fakes** while leaving
the rest of the recording untouched. I built and compared two approaches:

1. **Generative:** an **LTX-2.5 (22B) video-to-video IC-LoRA** that I fine-tuned to "re-render the
   same recording with the PII swapped".
2. **Hybrid:** OCR-based PII detection plus rendered fakes composited over the original pixels.

![demo](docs/demo.gif)

▶ Full 3-panel demo (Original | IC-LoRA | Hybrid, all 5 UI types): [`docs/demo.mp4`](docs/demo.mp4) ·
LoRA weights on Hugging Face:
[`littleworth/ltx-privacy-swapper-ic-lora`](https://huggingface.co/littleworth/ltx-privacy-swapper-ic-lora)

## Results (held-out clips, unseen PII)

5 held-out recordings, one per UI type, generated with a different seed. None of their PII strings
appear in the 120 training clips. Scoring is automatic:

- **PII visible:** tracked PII strings that OCR can read in the *original*.
- **Leaked:** of those, still readable in the output. Matching is exact or fuzzy, so OCR typos like
  "Arnold"→"Amold" still count. Dark frames are also OCR'd inverted.
- **Non-PII words kept:** share of the original's ordinary words (UI labels, message text) that are
  still readable.

| UI | Method | PII visible | Leaked | Non-PII words kept |
|---|---|---|---|---|
| gmail | hybrid | 17 | 0 | 81% |
| gmail | IC-LoRA v2 | 17 | 0 | 36% |
| slack | hybrid | 23 | 0 | 78% |
| slack | IC-LoRA v2 | 23 | 0 | 30% |
| dashboard | hybrid | 51 | 0 | 56% |
| dashboard | IC-LoRA v2 | 51 | 0 | 42% |
| vscode | hybrid | 10 | 0 | 62% |
| vscode | IC-LoRA v2 | 10 | 0 | 38% |
| support | hybrid | 6 | 0 | 74% |
| support | IC-LoRA v2 | 6 | 0 | 36% |
| **all (5)** | **hybrid** | **107** | **0 (0.0%)** | **70%** |
| **all (5)** | **IC-LoRA v2** | **107** | **0 (0.0%)** | **36%** |

The **hybrid** keeps the recording readable (it only touches PII boxes). The **IC-LoRA** also leaks
nothing on this set, but it re-renders the whole frame, so small text comes out soft. The next
section explains why.

![frames](docs/frames/support.png)

## What I learned

### The key diagnostic: why the first LoRA garbled *all* text
My first LoRA (trained on a 24 GB L4) removed all PII… by turning **every** word into gibberish.
Rather than tune hyper-parameters blindly, I isolated the video VAE. I encoded and decoded clean
clips with no model or LoRA involved, then measured OCR legibility:

![vae](docs/vae_legibility.png)

To fit the L4, the reference video had been fed at **half resolution** (`reference_spatial_scale_factor=2`).
At that scale the VAE latent keeps **0–2%** of readable words, so the model never *saw* the text
it was supposed to copy. At full resolution 45–58% survives. Retraining at full resolution on an
A100 took non-PII legibility from **0% → 26%** and, with 3× more data, to ~36%. It also exposed the
ceiling: 768×512 latents can't hold small UI text crisply. That finding motivated the hybrid design.

### Engineering problems solved along the way
Training a 22B video model on Colab credits meant fixing upstream bugs and flaky infrastructure:

| Problem | Root cause | Fix |
|---|---|---|
| `SIGKILL 9` at the end of int4 quantization (53 GB L4 host) | quantized blocks copied back to CPU while 44 GB bf16 host buffers were still referenced | keep quantized blocks on GPU (patch to `ltx-trainer`) |
| `Expected A.dtype() == BFloat16` on step 1 | quanto's int4 kernel needs bf16 input; upstream exclude globs miss root-level fp32 timestep embedders | keep root modules unquantized + bf16 input-cast hooks |
| CUDA OOM at checkpoint save (and at LoRA load) | `get_state_dict` / PEFT's loader unpack the **whole** int4 base model on GPU | collect/load LoRA tensors directly |
| Idle GPU billed for **12 h** | Colab websocket dropped; CLI hung forever, so cleanup never ran | detached remote jobs + polling, timeouts on every call, stall/unreachable/wall-clock watchdogs |
| Uploads > ~100 MB fail (HTTP 500/400) | Jupyter contents-API limit; missing parent dirs | chunked, SHA-256-verified uploads |
| Gemma-4 12B and diffusion-VAE OOM at inference on 24 GB | text encoder / decoder co-resident with transformer | CPU prompt encoding; park transformer on CPU during decode |
| Leak checker **overstated safety** | OCR typos + light-on-dark blind spot | fuzzy (edit-distance) matching + inverted OCR for dark frames |

### Building the hybrid detector: let the eval drive it
A wider evaluation (2 → 5 UI types) immediately exposed real gaps, and each fix came from inspecting
what OCR *actually* outputs:
- Masked cards `4242 •••• •••• 1100` are read by OCR as **"4242 sees sees 1100"**, so the regexes
  match OCR reality instead of the ideal string.
- Per-frame OCR misses whole strings at random. A box found in any frame is reused wherever that
  screen region is pixel-identical, and every detected string is searched for in every frame.
- Names split across cells (`Christie` / `Harrell`) and truncated emails (`lindsay.martin55…`) are
  matched by name parts and fuzzy prefixes.
- Fakes are length-matched, and the font size/weight is fitted from how the *original* string fills
  its box.

Dashboard leaks went 18 → 0 and support 3 → 0 without regressing gmail/slack.

### Auditing the evaluator itself
Before publishing I looked at every demo frame instead of trusting the 0-leak number, and found a
name still visible in the code-editor clip. The bug was in my **data generator**: it swapped that
name (and a phone) in the clean target but never recorded them in the PII manifest the scorer checks
against. So the scorer couldn't see the leak. I fixed the generator, audited every UI type for swapped
fields missing from the manifest, and regenerated the manifest. The videos came out byte-identical,
so existing model outputs stayed valid. Then I fixed the two detector gaps it exposed (`KEY=value`
tokens and OCR-split emails) and re-ran everything. Lesson: "0 leaks" is only as good as the ground
truth behind it.

## Limitations (honest)
- **Synthetic data only.** All recordings come from my own HTML templates. The name detector uses
  Faker's name lists, the same ones the generator uses, so name recall here is **optimistic**. Real
  footage needs an NER model.
- **OCR-bound.** Text OCR can't read (tiny, stylized, rotated, motion-blurred) can't be detected,
  and it can't be scored either. "0 leaked" means *0 of the PII OCR can see*.
- Clips are normalized to 768×512 and 81 frames (3.4 s). Long recordings would need chunking.
- **Partial fragments** can survive: e.g. the first few characters of a secret, or the second line of a wrapped address.
- Cosmetic issues on dense UIs: occasional weight/size mismatches, a wrapped address's second line
  is missed, and the dashboard shows small overlap artifacts.
- The IC-LoRA output is soft. Fixing that needs higher-resolution training, which is beyond this
  project's compute budget.

## Pipeline

| Script | Runs on | Purpose |
|---|---|---|
| `01_generate_pairs.py` | local | Playwright renders pixel-locked (PII, clean) clip pairs from `templates/scenes.html` |
| `02_validate_dataset.py` | local | checks resolution / 8n+1 frames / pixel alignment |
| `03_launch_colab_train.sh` → `03_train_ic_lora_colab.py` | Colab A100 | IC-LoRA training with upstream patches, detached + watchdogs, checkpoint backups |
| `05_anonymize_colab.py` → `05_colab_infer_worker.py` | Colab | IC-LoRA inference (trainer's sampler, same base/quantization as training) + leak check |
| `06_vae_roundtrip_colab.py` | Colab | the VAE legibility diagnostic |
| `07_composite_anonymize.py` | local (0 GPU) | **hybrid anonymizer** |
| `08_eval_composite.py`, `09_benchmark.py` | local | scoring; `09` produces the table above |
| `10_make_demo.py` | local | demo video/GIF/figures |

```bash
uv sync
# hybrid anonymizer on any 768x512 recording (CPU only)
uv run python scripts/07_composite_anonymize.py --input in.mp4 --out out.mp4
# benchmark + demo assets
uv run python scripts/09_benchmark.py && uv run python scripts/10_make_demo.py
# training on Colab (needs google-colab-cli + HF access to Lightricks/LTX-2.5)
DATASET=paired_v2 RUN_NAME=my_lora COLAB_GPU="A100 G4" \
  ./scripts/03_launch_colab_train.sh --steps 800 --ref-scale 1 --val-interval 0
```

## Training & compute
- Base model: **LTX-2.5 22B dev** (int8 on a 40 GB A100), reference-video IC-LoRA, rank 32, full-res reference.
- v1: 40 clips, 500 steps, 2 h, ~17 CU. **v2:** + 80 clips (120 total), +800 steps from v1, 3.5 h, ~28 CU. Speed 15.7 s/step.
- Total budget used: ~154 of 192 Google Colab compute units. About a third went on failures (the
  12 h hang, crashes) that the hardened launcher now prevents.

## License
Code: Apache-2.0 (see `LICENSE`). Some scripts patch upstream
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) (Apache-2.0) at runtime.
Model weights are a derivative of LTX-2.5 and are distributed under the
**LTX-2.x Community License** (see the Hugging Face model card).
