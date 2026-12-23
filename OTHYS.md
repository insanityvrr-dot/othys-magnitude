# Train with Othys, run with Magnitude

This fork of [Magnitude](https://github.com/magnitudedev/magnitude) is maintained by The Tinker Group, the makers of [Othys](https://othys.ai). It is not affiliated with the Magnitude team. The engine code here is upstream Magnitude, unchanged, under Apache-2.0.

**Othys** trains and fine-tunes models that are bigger than your memory by streaming weight blocks from your SSD. **Magnitude** runs big models on everyday hardware by spreading them across GPU, RAM and SSD. Used together, one machine can fine-tune a model and then serve it.

## 1. Fine-tune with open-othys

```sh
pip install "open-othys[import] @ git+https://github.com/insanityvrr-dot/open-othys"   # builds from source; needs Rust

othys import ~/models/Qwen3-8B-mlx qwen8b          # an mlx-lm model directory
othys train qwen8b --mode lora --data chats.jsonl --eval-data eval.jsonl --steps 1000 --keep-best
othys sample qwen8b --prompt "Hello"                 # quick check
othys export-adapters qwen8b ./adapters              # mlx-lm adapter format
```

Requirements and the full option list are in the [open-othys README](https://github.com/insanityvrr-dot/open-othys).

## 2. Fuse the adapters into a full model

```sh
pip install mlx-lm
mlx_lm.fuse --model ~/models/Qwen3-8B-mlx --adapter-path ./adapters \
            --save-path ./qwen8b-tuned --de-quantize
```

`--de-quantize` writes plain Hugging Face safetensors, which the GGUF converter expects.

## 3. Convert to GGUF

Magnitude runs GGUF models from supported families.

```sh
git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py ./qwen8b-tuned --outfile qwen8b-tuned-f16.gguf --outtype f16
```

To make the file smaller, quantize it with llama.cpp's `llama-quantize`, for example to `Q4_K_M`.

## 4. Run it with Magnitude

Install Magnitude from the [upstream repo](https://github.com/magnitudedev/magnitude#get-started) and load the GGUF file. The [Magnitude docs](https://docs.magnitude.dev) cover loading local models and which families are supported. Your fine-tune must be a family Magnitude supports; check [magnitude.dev/models](https://magnitude.dev/models) before you train.

## Othys Enterprise

open-othys trains on one Mac or one NVIDIA GPU. **Othys Enterprise** is for teams:

- multi-GPU and multi-node training over NCCL
- NVIDIA DGX Spark, RTX workstations and data-centre GPU clusters
- Slurm and Kubernetes launchers, crash-safe resumable runs
- signed licence keys, compiled wheels and private support

Enterprise is not in any public repo. Email **rsteindesigns@gmail.com** or book a call at [othys.ai](https://othys.ai/?edition=enterprise), and we send a private download link.

## Licences

- Magnitude: Apache-2.0, © the Magnitude authors. See [LICENSE](LICENSE).
- open-othys: Apache-2.0, © The Tinker Group LLC. See its repo.
- The files this fork adds are listed in [FORK-NOTICE.md](FORK-NOTICE.md).
