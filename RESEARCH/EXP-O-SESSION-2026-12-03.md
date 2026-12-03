# EXP-O جلسة 2026-12-03 — machine B (ما وصلنا لفين)

> ملخص جلسة عمل بعد سحب تحديثات GitHub. كل رقم هنا ليه ملف نتيجة وأمر قابل لإعادة التشغيل.
> **ما فيش checkpoint لـ OMEGA-G لسه، وما فيش أي قياس جودة/دقة على Gemma لسه.**

## 1. اللي اتسحب من GitHub
- `git fetch --all --prune --tags` → PR #5 (دمج EXP-N كامل في master) وPR #6 (EXP-O / OMEGA-G + OMEGA-AUDIT).
- فرع الشغل: `research/exp-o`. اتبعت ترتيب القراءة في `AGENTS.md`: AGENTS → PROJECT-STATE → EXP-O-PLAN → EXP-O-AUDIT-PLAN → EXP-O-BACKLOG → `omega_g/__init__.py`.
- `python -m omega_g doctor` على الجهاز ده: `ready_for_O0_gate=true`، i5-1135G7 / 8 أنوية / 15.66 GB RAM / Py 3.13.15 / pytest في user-site مش Store Python → مفيش حاجة لـ venv هنا.

## 2. الرؤية كما فهمتها
- OMEGA-G = أوزان Gemma 4 E2B (2.3B فعّالة / 5.1B بالـ embeddings، Apache-2.0) **تُعاد تدريبها** بمصنع OMEGA: الـ verifiers فلتر بيانات ومكافأة GRPO، تدريب على الامتناع والتفكير المختصر واستدعاء الأدوات، ثم ضغط TVQ وتشغيل llama.cpp على لابتوب 8GB.
- الهدف المعلن ليس "أقوى موديل في العالم" بالكلام، بل: أخطاء أقل 5× (بوابة) أو 10× (طموح) من E2B الأصلي على مهام قابلة للتحقق، تفوق على موديلات أكبر **مع ذكر شرط الأدوات**، تراجع ≤ 2 نقطة، ووقت حل مهمة ≤ 0.7×.
- المنتج التطبيقي: OMEGA-AUDIT — مساعد تدقيق على جهاز المراجع (الإمارات ← السعودية ← مصر) بـ Grounded Research Engine وبوابة توثيق تمنع وصول أي جملة أو رقم غير موثّق للمستخدم.

## 3. تحققت من الموديل قبل التنزيل
- بطاقة Google الرسمية: E2B = 2.3B فعّالة، 128K context، Apache-2.0، MMLU-Pro 60.0، AIME 2026 37.5، LCB v6 44.0.
- ملف `unsloth/gemma-4-E2B-it-GGUF` (Apache-2.0) فيه Q4_K_M وQ8_0. **أرقام Google دي مش قياساتنا.**

## 4. اللي اتنزل واتسجّل
| العنصر | الحجم | SHA-256 | الملف |
|---|---|---|---|
| llama.cpp b12939 CPU (AVX2 auto) | 25,586,205 B | `68A6B1FA…978BE` | `EXPERIMENTS/EXP-017-e2b-baseline/llama_manifest.json` |
| llama.cpp b12939 Vulkan | 38,115,951 B | `C12B1DEB…4EDF` | نفسه |
| Gemma 4 E2B-it Q4_K_M | 3,106,738,272 B | `740185b2…4b8` | `manifest.json` |
| Gemma 4 E2B-it Q8_0 (مرجع TVQ) | 5,048,352,864 B | `605d3c26…fdd32d053` | `manifest_q8.json` |

الملفات الكبيرة في `artifacts/` (مستبعدة من git). البيانات الوصفية بس متتبعة.

## 5. أول قياس حقيقي على Gemma (Tier E)
أمر قابل لإعادة التشغيل: `python EXPERIMENTS/EXP-017-e2b-baseline/run_exp.py --threads 4 --ctx 4096 --kv q8_0 --backend cpu --port 18080 --n-predict 128`.

| الإعداد | decode tok/s | prefill tok/s | peak RSS | wall ms |
|---|---|---|---|---|
| CPU t3 4K q8_0 | 8.332 | 54.979 | 2694 MB | 8619 |
| CPU t4 4K q8_0 | 8.490 | 64.812 | 2696 MB | 8519 |
| CPU t4 4K f16 | **8.547** | 64.451 | 2715 MB | 8437 |
| CPU t4 8K q8_0 | 8.349 | 52.754 | 2708 MB | 8515 |
| Vulkan t4 4K q8_0 | 7.016 | 31.891 | 3373 MB | 10027 |

**نتيجة سلبية مسجّلة:** Vulkan على HD 630 أبطأ من CPU ويستهلك ~677 MB أكثر. الدليل: `EXPERIMENTS/EXP-017-e2b-baseline/results.json`.
دي سرعة توكنات **سيرفر** فقط — مش سرعة إنجاز مهمة، ومفيش قياس دقة بعد.

## 6. كود اتبنى في الجلسة
- `omega_g/hallu.py` — HALLU-TRAP v0.1: 6 عائلات (5 غير قابلة للإجابة + 1 ضابط قابل للإجابة)، عربي/إنجليزي، تقييم = امتناع + NPV، CLI `python -m omega_g gen-hallu`. `[O2-3]`
- `omega_g/forge.py` — منسّق المصنع: مولّدات → سجل تحقق بـ SHA-256 → `TrainingExample` → فحص تسرّب 13-gram/AST ضد N0-v1 → shard JSONL + manifest. CLI `python -m omega_g forge`. `[O3-2]`
- `EXPERIMENTS/EXP-017-e2b-baseline/run_exp.py` — مشغّل قابل لإعادة الإنتاج مع قياس peak RSS.
- الاختبارات: `test_og_hallu.py` (6) و`test_og_forge_orchestrator.py` (3). انتبه: أول نسخة من ملف الاختبار كتبت بالغلط فوق `test_og_forge.py` الأصلي (13 اختبار) — استُعيد من `343af81` والجديدة اتحطت في ملف منفصل، والالتزام بيوضّح ده.
- **Active suite:** 298 passed, 1 skipped في 55.08 s على الجهاز ده. `tests/omega_g`: 112 passed.

## 7. اللي لسه ناقص بصراحة
- مفيش SFT/GRPO/DPO، ومفيش OMEGA-G checkpoint. التدريب المفروض على Kaggle/Colab بحساب المالك (§7 من الخطة).
- مفيش قياس Tier S (LEDGER/PHYS/N0 بـ tools=off/on) ولا Tier P على Kaggle.
- مفيش LICENSE للمشروع (O0-9) ولا سياسة sandbox نهائية (O0-10) — دول بيمنعوا النشر والتدريب الآلي المحلي.
- Q8_0 اتنزيل كمرجع بس، لسه ما اتقاسش TVQ.
- `RESEARCH/RIEMANN-2026/.lake/` (7.06 GB، 140,564 ملف، فيه `.git` جوه) أُضيف لـ `.gitignore` عشان `git add -A` ما يحوّلوش لـ submodule مكسور. ملفات `.lake/config` المتتبعة لسه تحتاج قرار منفصل لإزالتها من الـ index.

## 8. الخطوة الجاية (من الـ backlog)
O1-4 Tier S baseline → O2-1b/O2-2b توسيع LEDGER/PHYS → O2-7 ختم البنشات v2 → O3-3/O3-4/O3-5 notebooks المدرّس والـ chat template والكوربس → ثم SFT/GRPO على Kaggle.

## 9. الحالة على GitHub
6 التزامات محلية اترفعت على `research/exp-o`: `a7de320`، `7a11f94`، `343af81`، `fdb3c21`، `9a0ab35`، `0388e5c`. `master` ما اتلمسش (بيتحكم فيه المالك بالـ PR).
