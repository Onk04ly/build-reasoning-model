# Build a Reasoning Model like DeepSeek-R1

This project trains a reasoning model using **GRPO (Group Relative Policy Optimization)** — the same technique used by DeepSeek-R1 — on the GSM8K math dataset using Unsloth.

---

## Model History

### Originally Used
| Setting | Value |
|---|---|
| Model | `meta-llama/meta-Llama-3.1-8B-Instruct` |
| Quantization | 4-bit (via Unsloth) |
| Fine-tuning | LoRA |
| Hardware target | High-end GPU (24GB+ VRAM) |
| Issue | Requires ~14GB VRAM for GRPO training — not viable on consumer hardware |

### Current Plan
| Setting | Value |
|---|---|
| Primary model | `Qwen2.5-Math-7B-Instruct` (4-bit) |
| Fallback model | `Qwen2.5-Math-1.5B-Instruct` (4-bit) |
| Quantization | 4-bit (via Unsloth) |
| Fine-tuning | LoRA |
| Hardware target | Google Colab Free Tier (T4 GPU, 15GB VRAM) |
| Training dataset | GSM8K (grade school math) |
| Algorithm | GRPO |

**Why Qwen2.5-Math?**
- Math-specialized pre-training makes it a stronger baseline for GSM8K
- No Hugging Face license gate (unlike Llama models)
- 7B fits on a T4 GPU with Unsloth's memory optimizations
- Shows more meaningful GRPO improvement than a general-purpose model on math tasks

---

## Setup and Installation

**Requirements:**
- Google Colab free tier (T4 GPU, 15GB VRAM) — recommended
- Or a local GPU with 15GB+ VRAM

**Install Dependencies:**
```bash
pip install unsloth vllm
```

---

## Hardware Notes

| GPU | VRAM | Recommended Model |
|---|---|---|
| Colab T4 (free) | 15GB | Qwen2.5-Math-7B-Instruct (primary) |
| Colab T4 (free) | 15GB | Qwen2.5-Math-1.5B-Instruct (fallback if OOM) |
| RTX 3090 / A100 | 24GB+ | Llama-3.1-8B-Instruct (original) |
| Local (4GB GPU) | 4GB | Not supported for training — use Colab |

**Practical tip for Colab free tier — add these to your `GRPOConfig` to stay within memory limits:**
```python
GRPOConfig(
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,   # simulates larger batch without memory cost
    num_generations = 4,               # reduce from 6 → 4 if OOM errors occur
    max_completion_length = 256,       # reduce from 512 if needed
)
```
If you still hit out-of-memory errors, switch to the 1.5B fallback model.

---

## Contribution

Contributions are welcome! Please fork the repository and submit a pull request with your improvements.
