# WuNLP at COILD-INDIC-MT 2026

Code for the paper **"WuNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic–Indic Translation and the Cost of Romanization"** (Ravi Kiran Chikkala, Jemsungba Walling, Lennart Keller, Goran Glavaš), our system for the [COILD-INDIC-MT 2026 shared task](https://coildsharedtask.github.io/home/) at ICON 2026. Our systems rank first in all twelve directions of the open track.

## Repository structure

| Folder / file | Content |
|---|---|
| `common/` | language metadata and prompts (`langs.py`), data preparation, romanization (`romanize.py`), word-by-word uroman-to-native conversion (`uroman2native.py`), IndicTrans2 data preparation, result tables |
| `fewshot/run_prompt.py` | zero-, one- and three-shot prompting |
| `lora/` | LoRA training: `train_llm.py` (JURECA-DC, full-data 28k runs) and `train_llm_julia2.py` (Julia 2, 6k runs); the number of training pairs per direction is set with `--max_per_direction`. Decoding with `infer_llm.py`; IndicTrans2 baseline with `infer_it2.py` |
| `exp2_convert.py` | Exp. 2: word-by-word conversion of the uroman output back to native script |
| `lexdec.py`, `exp2_lmdecode.py` | Exp. 3: MMS zero-shot decoding (lexicon + n-gram LM + beam search) of the uroman output |
| `jobs/` | Slurm job scripts for all experiments |
| `requirements*.txt`, `llm_freeze_clean.txt` | Python environments (LLMs, IndicXlit, IndicTrans2) and exact package versions |

## Models

| Model | Hugging Face |
|---|---|
| Sarvam-30B | [sarvamai/sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b) |
| Gemma-3-12B-it | [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) |
| Qwen3-14B | [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) |
| Tiny-Aya-Fire-3B | [CohereLabs/tiny-aya-fire](https://huggingface.co/CohereLabs/tiny-aya-fire) |
| Llama-3.1-8B-Instruct | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| Hunyuan-MT-7B | [tencent/Hunyuan-MT-7B](https://huggingface.co/tencent/Hunyuan-MT-7B) |
| IndicTrans2-1B (baseline) | [ai4bharat/indictrans2-indic-indic-1B](https://huggingface.co/ai4bharat/indictrans2-indic-indic-1B) |

These are the models used in our experiments.

## Data

The shared-task data is **not included**: it is available only to registered participants under the organizers' data usage policy. See the [shared-task page](https://coildsharedtask.github.io/home/) for access. After downloading, `common/prepare_data.py` and `common/prepare_test.py` create the JSONL files in `data/jsonl/`, and `jobs/romanize_jureca.sh` and `jobs/romanize_dev_targets.sh` create the romanized versions (uroman and IndicXlit).

## Paths and cluster settings

The job scripts read four optional environment variables: `ICON_ROOT` (this folder; default: the current folder), `CONDA_ROOT` (default: `$HOME/miniforge3`), `HF_CACHE` (default: `$HOME/hf_cache`) and `CACHE_ROOT` (default: `$HOME/.cache`). The `#SBATCH` lines are written for the JURECA-DC and Julia 2 clusters; replace `YOUR_ACCOUNT` and the partitions with your own.

## Running the experiments

| Experiment | Script |
|---|---|
| Prompting (zero-, one- and three-shot) | `MODEL=<model> bash jobs/prompt_all.sh` (official dev set by default; input scripts via `SCRIPTS`) |
| LoRA fine-tuning (multilingual adapters) | `jobs/train_llm.sh`, decoding with `jobs/eval_lora.sh` / `jobs/eval_lora_nat.sh` |
| Submitted test runs | `jobs/test_sarvam_nat28k.sh`, `jobs/test_gemma_nat28k.sh`, `jobs/test_sarvam_nat6k.sh` |
| IndicTrans2 baseline | `jobs/it2_dev.sh` |
| Romanization adapters (uroman), Exp. 1–3 | decoding with `jobs/infer_r2r.sh`; Exp. 2 with `exp2_convert.py`; Exp. 3 with `jobs/exp2lm.sh` (tuning) and `jobs/exp2lm_final.sh` |

See the header of each script for its options. Hyperparameters and compute details are given in Appendices C and D of the paper.
## Citation

If you use this code, please cite our paper:

```bibtex
@misc{chikkala2026wunlp,
  title         = {{W{\"u}NLP} at {COILD-INDIC-MT} 2026: {LoRA}-Tuned {LLMs} for Direct {Indic--Indic} Translation and the Cost of Romanization},
  author        = {Chikkala, Ravi Kiran and Walling, Jemsungba and Keller, Lennart and Glava{\v{s}}, Goran},
  year          = {2026},
  eprint        = {2612.13565},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.13565}
}
```
