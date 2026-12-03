# LFM3-OMEGA-G — الخطة النشطة (v2.0)

> القرار من المالك (2026-12-03): **base model = `LiquidAI/LFM3-1.7B`**، و**`llamaindex/OCRia-nano-1`** معاه.
> إزالة Gemma 4 E2B من الجهاز ومن الطريق، والاعتماد على LFM3. الخطة السابقة `RESEARCH/OMEGA-G-MASTER-INSTRUCTIONS.md` تاريخية، والقواعد تبقى.
> **مفيش ادعاء أقوى موديل في العالم؛ الهدف أقوى موديل صغير في المهام القابلة للتحقق.**

## 1. ليه غيّرنا الأساس؟ (بالأدلة الحالية)

| | LFM3-1.7B (اختيارنا) | Gemma 4 E2B (محذوف) |
|---|---|---|
| الحجم | 1.73B، Q4_K_M = 1.10 GB | 2.3B eff / 5.1B، Q4_K_M = 3.11 GB |
| السرعة المقاسة | **12.086 tok/s**، RSS 2464 MB | 8.547 tok/s، RSS 2715 MB |
| PHYS pilot n=50 | **34%** | 1.33% n=150 |
| LEDGER pilot n=50 | 6% | **14.0%** n=150 |
| Context | 256K | 128K |
| تدريب رسمي | Liquid TRL SFT/DPO/GRPO/CPT | Unsloth Gemma notebooks |
| الترخيص | **LFM1.0** — تجارة <$10M/سنة، مراجعة قبل إنتاج | Apache-2.0 |

**الحكم:** LFM3 أصغر وأسرع وأقوى في PHYS في pilot، لكن LEDGER أضعف في pilot والترخيص أشد. القرار من المالك. **مش نهائي علميًا** لحد ما نقيس n=150 same-harness.

## 2. OCRia-nano-1 — ليست دمج أوزان

OCRia-nano-1 **8.1M params**، **LiteParse**، CPU. **مش** نفس معمارية LFM3، و**ما ينفعش** task-vector merge. الدمج في النظام:

```
صفحة/مستند → OCRia-nano-1 (OCR + layout + tables) → Markdown/JSON + bounding boxes + source + page
→ (اختياري) قصّ الأرقام/الحسابات من أدوات LEDGER/PHYS → LFM3 → verifier + NPV + grounding → إجابة/امتناع
```

**الترخيص الحرج:** OCRia-nano-1 modified OpenRAIL-M: free research/personal; commercial needs org under **$2M revenue AND $2M total funding**; **ممنوع** لأي منتج/خدمة document-parsing/OCR/extraction منافس لـ LlamaParse/LlamaCloud. LiteParse Apache-2.0، ONNX Runtime MIT. **مراجعة قانونية قبل production.** لكن **ما فيش حجب للشغل الآن**.

## 3. نفس طريقة التدريب بالكامل — بس الأساس LFM3

نفس هيكل OMEGA-G، نفس المصنع، نفس المكافآت، نفس الحراس. **مفيش تغيير في التدريب**، بس `model_name=LiquidAI/LFM3-1.7B` وchat template بتاع LFM3، و**مش Unsloth لحد ما نتأكد دعم LFM3** (في feature request مفتوح). نستخدم `transformers + peft + trl` الرسمي.

| المرحلة | اللي بيحصل | ما يتغيرش |
|---|---|---|
| O3-v1 | forge 50/50 + 30% عربي + 13-gram + SecurityVerifier | `accepted_without_execution=0`, `leak_check clean`, `TrainingExample.validate()` |
| O4 SFT | **Assistant-Only Loss Masking** + QLoRA | replay 20%, dev split, forgetting guard |
| 3.3 merge | TIES/DARE **قبل O5** | code + ledger + arabic + security/tools adapters |
| O5 GRPO | `R = r_exec + r_npv + r_abstain + r_format − r_length + r_security` | curriculum + random-reward control + manual review |
| O5-3 DPO | verified pairs | chosen/rejected معروفة |
| O6 Wake-Sleep | replay + forgetting guard | stop at <1 point twice |
| O7 compression | merge LoRA → GGUF → imatrix → TVQ | kill speculation at ≤1.0× |
| O8 runtime | llama-server + tools + NPV + verify + N3 + best-of-N k≤3 | every number ← results.json |

## 4. المصنع يعمل دلوقتي

```bash
python -m omega_g forge --n 2000 --seed 42 \
  --out artifacts/forge/lfm3-omega-g/o3-v1 \
  --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1
python -m omega_g leakcheck --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1 --file artifacts/forge/lfm3-omega-g/o3-v1/forge-42.jsonl
python -m omega_g stats --k K --n N
```

**تنفيذ فعلي في الجلسة:** 2000 مثال، `accepted=2000`, `accepted_without_execution=0`, `leak_rejected=0`, family 667/667/666، lang 1001/999، SHA-256 `ffd3254c…a8bd451a`. الملفات في `artifacts/` (gitignored)؛ manifest في `EXPERIMENTS/EXP-027-lfm3-omega-g/forge-o3-v1-manifest.json`.

## 5. جمع الداتا من الإنترنت — نظيفة فقط

**ممنوع** تحميل داتا عشوائية أو تدريب على نصوص المعايير. المسار: `RESEARCH/LFM3-DATA-SOURCES.md`.

- كل مصدر رخصته على الـ allowlist (Apache-2.0/MIT/BSD/CC0/CC BY-SA بـ attribution/CC BY) ولازم مراجعة.
- 50% عامة نظيفة + 50% مصنع OMEGA + 30% عربي/مصري.
- OpenThoughts مقصوصة ≤1200 توكن + ToolACE + When2Call + 13-gram leak check. **اسم المصدر ورخصته تتثبت قبل التحميل.**
- داتا تدقيق حقيقية بس **anonymised** بعد موافقة المالك، من غير أسماء عملاء.
- نصوص IFRS/SOCPA/ETA/قوانين → **استرجاع حي**، مش تدريب.
- داتا OCRia → blocks + bbox + source + page، مفيش client data تخرج الجهاز.

## 6. البنش المختومة

ممنوع التدريب عليها. seeds ≥1,000,000. N0-v1 + LEDGER/PHYS + PHYS + HALLU-TRAP + N0-v2-code + SEC-CODE-v1 + RESEARCH-QA + AR-CODE + forgetting (MMLU-Pro + ArabicMMLU).

## 7. ما ينكسرش

- مفيش تعديل `constructive/`, `omega_nano/`, results تاريخية, `task_suite/v1`.
- مفيش وزن/GGUF/ONNX committed؛ manifests بس.
- مفيش claims بلا `results.json` + أمر + جهاز + شرط أدوات + CI.
- مفيش امتناع زايد >10% ولا هلوسة عدّت البوابة.
- مفيش client data للموديل أو للبحث الخارجي.
