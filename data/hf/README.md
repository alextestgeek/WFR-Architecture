# Hugging Face — Local Datasets for WFR

## `wikitext-2-raw-v1`

- **Card:** [wikitext](https://huggingface.co/datasets/wikitext) (config `wikitext-2-raw-v1`).
- **Purpose:** small real text (~2–4 MB) for next-token / language fine-tuning without GPT-4-level benchmarking.
- **Splits:** `train`, `validation`, `test`.
- **License:** WikiText-2 is licensed under CC BY-SA 4.0.

Download:

```bash
pip install datasets
python data/hf/download_wikitext2.py
```

Artifact: folder `data/hf/wikitext-2-raw-v1/` (`DatasetDict` from `datasets.save_to_disk`).
