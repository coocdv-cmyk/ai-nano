# COLAB-RUNBOOK-LFM3 — Google Colab تدريب LFM3-OMEGA-G

> **بصراحة:** في البيئة المحلية دي مفيش أداة Google Colab مدمجة. أقدر أجهز الملفات والـ notebook والـ secrets، لكن **تنفيذ التدريب يتم داخل Colab runtime بتاعك**. لا ترسل أي token في الشات.
> Kaggle runbook الموجود في `RESEARCH/KAGGLE-RUNBOOK-LFM3.md` لنفس pipeline على Kaggle.

## 1. اللي محتاجه بالظبط منك

| # | المطلوب | التفاصيل |
|---|---|---|
| 1 | Google account | لفتح Colab. |
| 2 | Colab runtime | `Runtime → Change runtime type → T4 GPU` (T4×1 يكفي للبداية). |
| 3 | notebook | ارفع `EXPERIMENTS/EXP-027-lfm3-omega-g/notebooks/sft.ipynb`. أو أعطني/ضيف الريبو. **الـ notebook الحالي skeleton وليس runnable end-to-end بعد.** |
| 4 | Hugging Face account | وحساب `write` token. |
| 5 | accept licenses | LFM3 **LFM1.0** + راجع OCRia. |
| 6 | secrets | Colab `🔑 Secrets`، مش في الكود. |
| 7 | dataset | `HF_DATA_REPO` فيه `o3-v1.jsonl` + `manifest.json`. |
| 8 | approval | مالك المشروع يوافق على downloads + pushes. **لا ترسل الـ token هنا.** |

### Secrets بالأسماء دي بالضبط

```text
HF_TOKEN=hf_...                         # write token, in Colab Secrets only
HF_DATA_REPO=YOUR_HF_USER/omega-o3-v1   # private dataset repo
HF_MODEL_ID=YOUR_HF_USER/omega-sft      # private output repo
HF_GRPO_MODEL_ID=YOUR_HF_USER/omega-grpo
```

## 2. البيانات اللي لازم تكون جاهزة قبل Colab

من الريبو المحلي:

```bash
python -m omega_g forge --n 20000 --seed 42 \
  --out artifacts/forge/lfm3-omega-g/o3-v1 \
  --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1

python -m omega_g leakcheck \
  --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1 \
  --file artifacts/forge/lfm3-omega-g/o3-v1/forge-42.jsonl
```

ارفع `artifacts/forge/lfm3-omega-g/o3-v1/*` إلى `HF_DATA_REPO` private. `accepted_without_execution=0`, `leak_check=clean`, `source_license` allowlist. **sealed benchmarks لا تدخل التدريب.** `artifacts/` مش committed.

**ملاحظة:** `n=2000` اتنفّذ فعليًا، و`n=20000` اتنفّذ فعليًا في `o3-v1-20k` (leak 0, accepted_without_execution=0, sha256 `0b5aff77…92ecda`). **الباقي المطلوب قبل تدريب قوي: 50/50 public clean + 30% عربي حقيقي + داتا تدقيق مجهّلة، مش synthetic فقط.** لا يوجد bulk internet download بلا license check.

## 3. خطوات Colab بالضبط

1. `File → Upload notebook` → `sft.ipynb`.
2. `Runtime → Change runtime type → T4 GPU`.
3. `🔑 Secrets` → أضف الأسماء الأربعة. لا tokens في الكود.
4. secrets cell:
```python
from google.colab import userdata
import os
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
os.environ['HF_DATA_REPO'] = userdata.get('HF_DATA_REPO')
os.environ['HF_MODEL_ID'] = userdata.get('HF_MODEL_ID')
os.environ['HF_GRPO_MODEL_ID'] = userdata.get('HF_GRPO_MODEL_ID')
os.environ['HUGGING_FACE_HUB_TOKEN'] = os.environ['HF_TOKEN']
```
5. أول cell:
```python
!pip -q install 'transformers>=4.57' 'peft>=0.13' 'trl>=0.9' accelerate bitsandbytes datasets huggingface_hub
```
5. dataset cell:
```python
from datasets import load_dataset
dataset = load_dataset(os.environ['HF_DATA_REPO'], split='train')
```
6. model cell: `LiquidAI/LFM3-1.7B`, `trust_remote_code=True`, 4-bit, `torch.float16`, LFM3 chat template.
7. **Assistant-Only Loss Masking**.
8. `SFTConfig`/`SFTTrainer`: `save_steps=50`, `save_total_limit=2`, `push_to_hub=True`, `hub_strategy='every_save'`, `resume_from_checkpoint=True`.
9. `trainer.train(resume_from_checkpoint=True)`.
10. تحقق HF repo فيه `checkpoint-*`.

## 4. ما لن أفعله دون أداة Colab مباشرة

- لن أقول إني شغلت Colab إن لم يكن هناك runtime متصل.
- لن أستخدم token من الشات.
- لن أدّعي checkpoint بعد `not run`.
- لن أدمج OCRia داخل أوزان LFM3.
- لن أنشر بيانات عملاء أو production outputs.
