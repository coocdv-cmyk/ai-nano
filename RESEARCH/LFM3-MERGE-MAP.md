# LFM3-MERGE-MAP — نقدر ندمج إيه، وإيه لا؟

> الحقيقة: **مفيش "دمج كامل لكل حاجة" داخل أوزان LFM3-1.7B.** في دمج **بيانات/مسارات/runtime/adapters**، ودمج **weights** بين adapters على نفس base. الباقي يبقى نظام حول الموديل أو تدريب.
> القرار النشط: base `LiquidAI/LFM3-1.7B` + `llamaindex/OCRia-nano-1`. Gemma محذوف.

## 1. أنواع الدمج

| النوع | نقدر؟ | التفاصيل |
|---|---|---|
| **A. Runtime merge** | نعم | LFM3 + tools + verifiers + NPV + grounding + memory + research + OCRia + audit. `omega_nano` يبقى control plane. |
| **B. Training merge** | نعم تدريجيًا | نولّد traces متحقق منها من كل المحركات وندرّب LFM3 عليها بنفس pipeline. |
| **C. Adapter weight merge** | نعم لو نفس base | بعد O4، adapters `code`, `ledger`, `arabic`, `security/tools`. TIES/DARE/task arithmetic قبل O5. `omega_g.merge`. |
| **D. Full FT merge** | ممكن لاحقًا | full fine-tune لو GPU/RAM يسمح، ومعاه replay + forgetting guard. مش الآن. |
| **E. Cross-architecture weight merge** | **لا** | LFM3 + OCRia + LEDGER + `omega_nano` + `constructive` ماينفعش تُدمج أوزان. |
| **F. Train on sealed benchmarks** | **لا** | sealed N0/v2/SEC-CODE/HALLU-TRAP/RESEARCH-QA للاختبار فقط. |
| **G. Put safety/sandbox inside weights** | **لا** | permissions, SSRF, privacy, NPV, verifier, hash-chain تبقى خارجية. |
| **H. Put all world knowledge in 1.73B** | **لا** | ذاكرة خارجية + استرجاع + sources أقوى من حفظ الدنيا. |

## 2. إيه اللي موجود في المشروع ونقدر ندمجه؟

### `omega_g/` — مصنع OMEGA-G
- `forge`: verified data factory.
- `schema`: `TrainingExample`.
- `npv`: Number Provenance Verifier + normalization + allowlist.
- `numbers`: Arabic/English digits.
- `units`: SymPy dimensional analysis + conversion.
- `physics_tasks`: physics generator.
- `ledger`: `decimal.Decimal` double-entry + invariants.
- `ledger_tasks`: accounting tasks.
- `hallu`: HALLU-TRAP.
- `rewards`: GRPO rewards + abstention + infra exclusion.
- `leakcheck`: 13-gram + AST.
- `mutation`: bug injection + known fix.
- `merge`: LFM3 adapter merge.
- `report`: skeleton reports + per-claim gate.
- `runtime`: GBNF tool calls + tools + NPV + correction.
- `research_qa_bench`.
- `documents`: OCRia + LiteParse.
- `research/`: privacy, fetch, sources, evidence, consensus, grounding, pipeline.
- `audit/`: classify, statements, analytics, forensics.
- `jurisdictions`: AE/SA/EG.
- `bench_*`, `stats`, `envcheck`.

### `omega_nano/` — مشورع أصلي
- engine/store/recovery/security/tools/memory/reasoner/verify.
- `brain/verifiers.py`, `brain/repair.py`, `brain/repo_graph.py`, `brain/synthesizer.py`, `brain/blind_eval.py`, `brain/evolver.py`, `brain/skills.py`, `core/distill.py`.
- **مش weight-merge**. يُستخدم runtime + source of verified traces. **ممنوع تعديل `omega_nano/` الأصلي بدون reason/test/ADR.**

### `constructive/` — CCM بحثي مجمّد
- principles: abstention, validation, composition, quarantine, replay, forgetting guard.
- **frozen/read-only**. **ممنوع** `git checkout`, **ممنوع** تعديل. مش يُدمج أوزان. ممكن يولّد أفكار تدريب لو لاحقًا وبإذن، لكن النتايج sealed مش تدريب.

## 3. OCRia-nano-1 — دمج الصور والملفات

**OCRia-nano-1 هي تسمية مستخدم لـ LlamaIndex document parsing، مش OCR image model في LFM3.** هي 8.1M pipeline منفصلة.

اللي بيعملها من السورس:

- PDFs, images, Office documents via LiteParse.
- OCR + layout + tables + reconstructed Markdown.
- JSON text items + bounding boxes + confidence.
- Arabic/Hebrew RTL recognizer + world scripts.
- CPU; source says ~426 ms/page on one core, ~27.8 pages/s on 16 vCPUs. **أرقام من المصدر، مش قياسنا.**
- `lit models pull ocria-nano`, `LiteParse(ocr_backend="ocria-nano", output_format="json").parse(...)`.
- `omega_g.documents.parse_document(...)` returns `DocumentBlock`.
- **OCRia is NOT weight-merged into LFM3.**

**دمجها مع LFM3:**

```
document/image
→ OCRia-nano-1
→ structured text + bbox + page + confidence + source
→ privacy gate
→ LFM3
→ verifier + NPV + grounding
→ answer/report
```

**هيبقى قوي؟** ممكن يحسن OCR/layout/input quality بشكل كبير، لكن **مش بديل عن LFM3 reasoning** ولا **guarantee**. لازم قياس في `ParseBench`, Arabic/English scanned PDFs, tables, forms, injection, and downstream LFM3 accuracy. **مفيش قياس بتاعنا لسه.**

**الترخيص مهم:** OCRia modified OpenRAIL-M؛ commercial لو org <$2M revenue AND <$2M funding؛ ممنوع لمنتج parsing/OCR/extraction منافس لـ LlamaParse/LlamaCloud؛ review قبل production. LFM3 **LFM1.0** commercial <USD10M/yr. **مش Apache-2.0.**

## 4. هل نقدر ندمج كل الأفكار والمحركات؟

**في السيستم: نعم.**  
**في الأوزان: لا.**  
**في الموديل الصغير بـ "كل حاجة" دون قياس: لا.**

اللي **نبنيه**:
```
LFM3 weights (possible OMEGA-G adapters merged)
+ OCRia document pipeline
+ exact tools (LEDGER/PHYS/NPV/unit conversion)
+ symbolic verifiers + AST repair
+ grounding + research triangulation
+ memory N3
+ security/permissions/sandbox
+ sealed evaluation
+ OMEGA-AUDIT workflow
```
اللي **يبقى خارجي**:
```
Decimal engine, SymPy, pytest, Bandit/Semgrep/Ruff, SSRF-safe fetch, privacy gate, sandbox, hash-chain, source registry, sealed benchmarks.
```

## 5. ما ينكسرش

- مفيش تعديل `constructive/`, historical results, `task_suite/v1`, `omega_nano/` original بدون سبب+test+ADR.
- مفيش sealed benchmark في التدريب.
- مفيش weight merge across architectures.
- مفيش client data.
- مفيش claim without `results.json` + command + machine + condition + CI.
- مفيش claim "كل حاجة اتدمجت".

## 6. الخطوة الآن

1. **لا تبدأ merge weights لسه.**
2. استخدم `n=20000` synthetic shard كبداية.
3. أضف **50/50 clean public + 30% Arabic + anonymized audit + OCRia**.
4. run leakcheck + validate + manifest.
5. upload private HF.
6. train **4 separate LFM3 adapters**:
   - `code`
   - `ledger`
   - `arabic`
   - `security/tools`
7. قس كل adapter على sealed + forgetting guard.
8. فقط بعدين **TIES/DARE merge BEFORE GRPO**.
9. بعد O5 قيّم runtime + OCRia.
10. بعد كل حاجة release matrix.

## 7. الحالة

- `omega_g.merge.py` v0.1 **in-memory**. مفيش streaming safetensors merge. مفيش LFM3 adapters حقيقية. مفيش checkpoint.
- LFM3 baseline n=150 مسجّل. 20k synthetic موجود. OCRia منزّل. **لا claim تفوق.**
