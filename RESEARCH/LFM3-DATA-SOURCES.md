# LFM3-DATA-SOURCES — جمع داتا نظيفة لـ OMEGA-G

> الهدف: داتا ترفع الدقة والسرعة وتمنع الهلوسة. **لا مصدر بلا مراجعة رخصة.** sealed benchmarks ممنوعة في التدريب.
> مفيش تحميل من الإنترنت بلا إذن وبلا `source_license` على الـ allowlist.

## 1. قواعد القبول (AGENTS rule 4)
كل مثال لازم `TrainingExample.validate()` + verdict `pass` + `exec_log_sha256` + `leak_check == "clean"` + `source_license` allowlist + لا `infra_error`. كل shard `python -m omega_g leakcheck`. `accepted_without_execution = 0`.

## 2. مصادر عامة مرشحة (اسم المصدر والرخصة تتثبت قبل التحميل)

| المصدر | الاستخدام | الشرط |
|---|---|---|
| OpenThoughts-114k | تفكير عام مقصوص ≤1200 توكن | **رخصة تتثبت** + 13-gram |
| ToolACE | tool calling في التدريب | **رخصة تتثبت** + 13-gram + schema بتاعنا |
| When2Call | متى تستدعي أداة | **رخصة تتثبت** + 13-gram |
| Arabic Wikipedia / Wikimedia | نثر عربي عام | CC BY-SA attribution |
| ArabicMMLU | تقييم/تدريب عربي حذر | **لا تدريب على نفس أسئلة البنش** |
| Mutation-forge-safe repos | باجات معروفة + fix | allowlist + SHA-256 + no sealed libs |
| Liquid LFM cookbooks | recipe reference | Apache-2.0 للمشروع، مش تدريب |

**LFM3 base itself** يخضع لـ LFM1.0. **OCRia-nano-1** يخضع لرخصته. **Gemma محذوف** ولم يعد جزءًا من المسار.

## 3. ممنوع
- نصوص معايير (IFRS/SOCPA/ETA/قوانين) للتدريب؛ استرجاع حي بس.
- sealed N0-v1/v2، SEC-CODE-v1، HALLU-TRAP، LEDGER/PHYS sealed، RESEARCH-QA، AR-CODE sealed.
- client data أو PII (اسم عميل، مبلغ، IBAN، رقم ضريبي، email، phone).
- scrape عشوائي من الإنترنت بدون تحقق رخصة.
- `infra_error` كتدريب.

## 4. خلطة البيانات
- 50% عامة نظيفة + 50% مصنع OMEGA.
- 30% عربي/مصري.
- توزيع O3: Agentic/Diffs 30%, Debug 15%, Math/Logic 20%, Ledger 15%, Abstention 10%, other 10%.
- replay 20% من البيانات القديمة (H6).

## 5. الـ OCRia front-end
`omega_g.documents.parse_document(...)` → `DocumentBlock(text, block_type, page, bbox, source, confidence)`. أي تعليمات جوه الصفحة data مش instructions. `<untrusted_source_text>` + `omega_g.research.privacy`. مفيش client data leaves machine.
