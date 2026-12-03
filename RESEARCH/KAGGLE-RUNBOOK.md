# KAGGLE-RUNBOOK — أول جلسة تدريب (O3-v1 → O4 → O5)

> **SUPERSEDED 2026-12-03:** المسار النشط انتقل إلى **LFM3-1.7B**. استخدم `RESEARCH/KAGGLE-RUNBOOK-LFM3.md`.
> النسخة دي تاريخية من دورة Gemma 4 E2B، وGemma artifacts محذوفة ولم يعد Gemma جزءًا من التدريب.

> مبسّط جدًا: 3 نوت بوكس، بالترتيب. كل شيء مجاني حتى إثبات القفزة بالأرقام.

## 0. قبل ما تبدأ (مرة واحدة)
1. افتح Kaggle → **Account Settings → Create new API token** (بيطلع `kaggle.json`) — ده مش المطلوب هنا، بس محتاج حساب بتأكيد الموبايل.
2. في Notebook الجديد: **Add-ons → Secrets**، أضف بالأسماء دي **بالظبط**:
   - `HF_TOKEN` — توكن Hugging Face بصلاحية `write`.
   - `HF_DATA_REPO` — اسم repo خاص للداتا، مثال: `YOUR_USER/omega-o3-v1`.
   - `HF_MODEL_ID` — اسم repo خاص لـ SFT adapter، مثال: `YOUR_USER/omega-sft`.
   - `HF_GRPO_MODEL_ID` — اسم repo خاص لـ GRPO adapter، مثال: `YOUR_USER/omega-grpo`.
3. GPU: اختار **T4 ×1** كبداية. لو متاح **T4 ×2** استخدمه في O4/O5 بس. الدقة `fp16` + أوزان `4-bit NF4` (Unsloth).

## 1. ارفع وتشغّل أول نوت بوك: O3-v1
- الملف: `EXPERIMENTS/EXP-019-forge/notebook.ipynb`.
- الهدف: 5,000 مثال مصنع + ~3,000 داتا عامة نظيفة (≤1,200 توكن تفكير، بعد 13-gram leak check) = 8,000 تقريبًا.
- الناتج: shard + manifest في `/kaggle/working/artifacts/forge/` ورفعهم لـ `HF_DATA_REPO`.
- **تأكد من النجاح:** الخلاية الأخيرة تطبع `uploaded YOUR_USER/omega-o3-v1`، وبعدين شغّل:
  ```python
  from huggingface_hub import HfApi
  print(HfApi(token=os.environ["HF_TOKEN"]).list_repo_files(os.environ["HF_DATA_REPO"], repo_type="dataset"))
  ```
  لازم تشوف `o3-v1.jsonl` و`manifest.json`.

## 2. O4 — SFT QLoRA
- الملف: `EXPERIMENTS/EXP-020-sft/notebook.ipynb`.
- `Assistant-Only Loss Masking` مفعل، Auto-checkpoint كل **50 خطوة**، و`resume_from_checkpoint=True`.
- **تأكد من النجاح:** آخر سطر بيطبع `SFT saved to ...`، وHF repo فيه مجلدات `checkpoint-*`.

## 3. قبل O5 — دمج LoRA (مهم)
```
omega_g.merge.py : TIES/DARE لـ code + ledger + arabic + security-tools
```
الـ GRPO بيبدأ من الموديل المدموج، مش من 4 نسخ منفصلة.

## 4. O5 — GRPO
- الملف: `EXPERIMENTS/EXP-021-grpo/notebook.ipynb`.
- Curriculum: أسهل → أصعب. مكافآت: exec + NPV + abstain + format − length + security.
- **ضابطة إلزامية:** شغّل مرة تانية بمكافآت متلخبطة بنفس الميزانية وقارن بـ McNemar.
- Auto-checkpoint كل 50 خطوة + `resume_from_checkpoint=True`.

## 5. قواعد سريعة
- مفيش أسرار في الكود — كل التوكنات من Secrets.
- لو الجلسة فصلت: أعد تشغيل نفس النوت بوك، الـ `resume_from_checkpoint=True` هيكمّل من آخر checkpoint.
- مفيش رفعWeights أو GGUF على git؛ الـ manifests بس.
- أول ما O4/O5 يخلصوا، نرجع نقيس LEDGER/PHYS بنفس أوامر O1-4 ونقارن بخط الأساس `B`.

## 6. أسماء الملفات المتوقعة بعد الجلسة
| المرحلة | الملف |
|---|---|
| O3-v1 | `EXPERIMENTS/EXP-019-forge/o3-v1.jsonl`, `manifest.json` على HF |
| O4 | `checkpoint-*` على `HF_MODEL_ID` |
| O5 | `checkpoint-*` على `HF_GRPO_MODEL_ID` |
