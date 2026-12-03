# KAGGLE-RUNBOOK-LFM3 — OMEGA-G على LFM3-1.7B

> نفس pipeline، بس base = `LiquidAI/LFM3-1.7B`. مفيش Unsloth لـ LFM3 لحد ما يتأكد (feature request). نستخدم `transformers + peft + trl`.

## Secrets بالأسماء دي
`HF_TOKEN`, `HF_DATA_REPO`, `HF_MODEL_ID`, `HF_GRPO_MODEL_ID`. مفيش أسرار في الكود. مفيش client data.

## GPU
T4 ×1 للبداية، T4 ×2 لو متاح. `fp16` + QLoRA 4-bit. Auto-checkpoint **كل 50 خطوة** لـ private HF repo + `resume_from_checkpoint=True`.

## الترتيب
1. **O3-v1**: shard من `omega_g.forge` + 50/50 clean public +30% عربي +13-gram + `TrainingExample.validate()`.
2. **O4 SFT**: `model_name=LiquidAI/LFM3-1.7B`, chat template بتاع LFM3, **Assistant-Only Loss Masking**, QLoRA r=64/alpha=128, replay 20%.
3. **Merge**: TIES/DARE لـ code+ledger+arabic+security-tools **قبل O5**.
4. **O5 GRPO**: `R = r_exec + r_npv + r_abstain + r_format − r_length + r_security`, curriculum, **random-reward control**, manual review 50 traces.
5. **DPO** على أزواج متحقق منها. **Wake-Sleep**. **TVQ** → GGUF.

## تحقق
HF repo فيه `checkpoint-*`. `python -m pytest -q`. بعدها قياس LEDGER/PHYS بنفس أوامر O1-4/EXP-026 ومقارنة بخط الأساس LFM3.

## الترخيص
LFM1.0 تجارة <$10M/سنة. OCRia modified OpenRAIL-M (<$2M + <$2M + no competing parser clause) — **مراجعة قبل production**. Apache-2.0 مش لـ LFM3.
