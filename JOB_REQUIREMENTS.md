# Job Requirements — NLP Engineer

**Role level:** 30 (deep specialist — peer to Senior ML Engineer on the ladder)
**Track:** `nlp-engineer-learning`
**Research window:** 2026-09-05 → 2026-12-04 (last 90 days)
**Today:** 2026-12-04
**Postings sampled this cycle:** 33 verified in-window (target 25 — ✓ met; second consecutive cycle at ≥ target)

## Status — live evidence, full sample (fourth quarterly cycle)

This cycle is a one-month incremental pass over the 2026-11 snapshot rather than a full fan-out. Methodology: (1) re-fetched live every 2026-11 posting still reachable to confirm continued open-status or capture closure, (2) searched for NLP-titled roles posted in the 2026-11-05 → 2026-12-04 window, (3) widened to Apple / speech-vendor pages the 2026-11 cycle flagged as under-sampled. **33 postings verified in-window — the second consecutive cycle at sample target.** 13 postings were live-verified at 2026-12-04 (10 re-fetched 2026-11 carryovers still open plus 3 newly discovered in-window postings). 20 remain carried over from the 2026-11 cycle with date_observed = 2026-11-04 or 2026-10-04 inside the 2026-09-05 → 2026-12-04 window; their 2026-11 verifications were themselves live fetches, so the observations stand even where URLs 404 or redirect-to-index today.

**Three new in-window postings this cycle:**

- **Apple Software Engineer in NLP and ML** (Seattle, posted 2026-11-04) — the first fully-fetchable frontier-adjacent lab posting across four cycles. Role powers Apple Intelligence on-device and on private compute cloud (Writing Tools, Smart Replies, keyboard transformer models). Required: Swift/C++/Obj-C/Python production software, PyTorch, NLP + GenAI. Role number 200693310-3337.
- **AssemblyAI Applied AI Engineer** (SF / London / NYC, posted 2026-11-13) — the first fully-fetchable speech-vendor NLP-adjacent posting across four cycles. Sits at the intersection of speech AI (Universal-Streaming, Slam-1), voice-agent frameworks (LiveKit, Pipecat), and customer-facing MVP engineering. Explicitly lists Claude / Cursor fluency as a required capability. US $150k-$250k OTE / London £90k-£145k OTE.
- **Cubist Systematic Strategies (Point72) NLP Engineer** (NYC, posted 2026-11-10) — successor role to the Point72 NLP Engineer at `/jobs/8018850002` that was removed 2026-11-12. Builds NLP + GenAI solutions (LLMs, RAG, agents) to extract trading signals from text data.

**Two 2026-11 postings changed state in-cycle:**

- **Point72 NLP Engineer** (`/jobs/8018850002`) — removed from the greenhouse board on 2026-11-12. The 2026-11-04 observation remains in-window evidence under the same rule applied to Hebbia / Grammarly in the 2026-11 cycle. The Cubist posting above is the successor role.
- **Thomson Reuters Senior MLE NLP/LLM** — **reposted to Brooklyn NY on 2026-12-02** at a new URL with the same role scope. This fulfils the persistent-vacancy signal flagged in the 2026-11 cycle; the stated 2027-Q1 escalation criterion has triggered one cycle early. Observed repost cadence: ~8 weeks (2026-10-02 → 2026-12-02).

Raw data — employer, title, URL, date_observed, location, verbatim required / preferred bullets, salary_range, quote, and verification_state — is in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `postings`.

## Continuity outcome — zero net additions (fourth consecutive cycle)

Under the continuity bias ("propose net-new content only when ≥ 3 distinct in-window postings cite a requirement the existing curriculum does NOT cover, AND frequency ≥ 30%, AND no existing module can be incrementally extended"), this cycle again produces **no new modules, no new exercises, no new projects**. See [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) for the empty delta and its rationale.

Every requirement theme that cleared the 30% frequency threshold (≥ 10 of 33 postings) is already either owned directly by an existing module (mod-101 through mod-113) or already surfaced-and-linked-out where a peer track owns the depth (rag-engineer, llm-application-developer, fine-tuning-engineer, model-evaluation-engineer). The three new postings reinforce existing themes without introducing new ones: Apple reinforces transformer internals + generative NLP + classical text processing + production software (mod-101, mod-102, mod-106, mod-112); AssemblyAI reinforces speech-text interface + LLM applications/agents + eval authoring (mod-109, peer track, mod-111); Cubist reinforces generative NLP + LLM applications + finance-domain survey + information extraction (mod-106, peer track, mod-113, mod-104).

**Overdue content-authoring action: mod-111 exercise-04 LLM-as-judge reframe (FOUR-cycle persistence).** The LLM-quality eval authoring signal (LLM-as-judge, automated evaluators, adversarial tests, regression suites) has now persisted at ≥ 36% for **four consecutive cycles** (2026-09: 44%, 2026-10: 50%, 2026-11: 37%, 2026-12: 36%). The reframe flagged as overdue in the 2026-11 cycle is now unambiguously overdue. The response remains a within-exercise reframe (content-authoring work, **NOT** a curriculum-plan-delta item). **Escalation criterion:** if a FIFTH cycle (2027-03) still shows ≥ 30% WITHOUT the reframe shipped, the within-exercise reframe should be re-scoped as a dedicated new exercise-05 and the plan-delta item reconsidered.

## Methodology

1. Re-fetched live every 2026-11 posting still reachable to confirm continued open-status or capture closure.
2. Fanned out WebSearch / WebFetch for NLP-titled roles posted in the 2026-11-05 → 2026-12-04 window across `job-boards.greenhouse.io`, `boards.greenhouse.io`, `jobs.lever.co`, `jobs.ashbyhq.com`, `builtin.com`, named-employer careers pages, and aggregators (startup.jobs, freehire.me, aijobs.com, remoterocketship, zapply.jobs, nlppeople.com). Retried Apple, frontier-lab, speech-vendor, and MT-vendor sources that failed in prior cycles.
3. Filtered out generic "ML Engineer" / "Data Scientist" / "Research Scientist" / "AI Engineer" titles unless the required-qualifications section named NLP explicitly. Filtered out generic "Generative AI Engineer" / "LLM Application Engineer" and Staff / Principal / Director modifiers (they inherit this packet).
4. Captured each verified posting verbatim: employer, exact title, URL, date_observed, date_posted (`estimated:2026-Q3` where the board did not publish it), location, required and preferred bullets, salary_range (`null` if unpublished), one short representative quote, and verification_state.
5. Computed requirement frequency across the 33-posting sample (30% threshold = ≥ 10 postings).
6. Applied the **ownership rule**: assign coverage to the lowest-level role that genuinely requires the skill. Signal-vs-coverage delta captured under "Signals not adopted" below.

## Requirement themes → curriculum ownership

`Freq` is a fraction of the 33 verified postings. `evidence_post_ids` on each requirement in `.aicg/job-requirements.json` names the specific postings.

| # | Theme | Freq | Owner role | Coverage |
|---|---|---|---|---|
| 1 | Tokenization theory (BPE / WordPiece / Unigram / SentencePiece, multilingual / CJK, tokenizer training, chat-template arithmetic) | 2 / 33 | `nlp-engineer` (this) | [`mod-101-tokenization-and-text-foundations`](lessons/mod-101-tokenization-and-text-foundations) |
| 2 | Transformer internals for NLP (encoder vs. encoder-decoder vs. decoder-only choice, KV cache for generation, probing, tokenizer-shape effects) | 13 / 33 | `nlp-engineer` | [`mod-101-tokenization-and-text-foundations`](lessons/mod-101-tokenization-and-text-foundations) (co-taught with tokenization) |
| 3 | Classical NLP (regex, FST, n-gram LMs, taggers, parsers, lemmatisation, Unicode-correct text processing, language identification) | 6 / 33 | `nlp-engineer` | [`mod-102-classical-nlp`](lessons/mod-102-classical-nlp) |
| 4 | Text classification end-to-end (baselines through fine-tuned encoders, multilingual, multi-label, calibration, cost-sensitive eval) | 1 / 33 | `nlp-engineer` | [`mod-103-text-classification`](lessons/mod-103-text-classification) |
| 5 | Sequence labelling and NER (BIO/BIOES/BILOU, span models, CRF heads, subword-word alignment, entity-level eval, domain NER) | 1 / 33 | `nlp-engineer` | [`mod-104-sequence-labelling-and-information-extraction`](lessons/mod-104-sequence-labelling-and-information-extraction) |
| 6 | Information extraction (relation / event extraction, slot filling, entity linking, coreference, document-level IE, structured generation) | 11 / 33 | `nlp-engineer` | [`mod-104-sequence-labelling-and-information-extraction`](lessons/mod-104-sequence-labelling-and-information-extraction) |
| 7 | Question answering and machine reading comprehension (extractive / abstractive / multi-hop / long-context, unanswerability, EM / F1) | 0 / 33 | `nlp-engineer` | [`mod-105-question-answering-and-machine-reading`](lessons/mod-105-question-answering-and-machine-reading) |
| 8 | Summarisation (extractive / abstractive, long-document, multi-document, controllable, faithfulness, ROUGE / BERTScore) | 1 / 33 | `nlp-engineer` | [`mod-106-summarisation-and-controlled-generation`](lessons/mod-106-summarisation-and-controlled-generation) |
| 9 | Generative NLP and decoding (sampling strategies, constrained / structured generation, length / faithfulness, tokenization edge cases) | 24 / 33 | `nlp-engineer` | [`mod-106-summarisation-and-controlled-generation`](lessons/mod-106-summarisation-and-controlled-generation) |
| 10 | Machine translation (encoder-decoder NMT, multilingual / low-resource MT, terminology constraints, COMET / BLEU / chrF, FLORES) | 0 / 33 | `nlp-engineer` | [`mod-107-machine-translation-and-multilingual-nlp`](lessons/mod-107-machine-translation-and-multilingual-nlp) |
| 11 | Multilingual and low-resource NLP (XLM-R, mBART, mT5, NLLB, script handling, transliteration, BCP-47-aware eval) | 1 / 33 | `nlp-engineer` | [`mod-107-machine-translation-and-multilingual-nlp`](lessons/mod-107-machine-translation-and-multilingual-nlp) |
| 12 | Embeddings and representation learning (bi/cross-encoders, contrastive learning, hard-negative mining, MTEB, multilingual embeddings) — dropped from 30% to 27% on broader denominator, within noise | 9 / 33 | `nlp-engineer` | [`mod-108-embeddings-and-representation-learning`](lessons/mod-108-embeddings-and-representation-learning) |
| 13 | Speech / text interface (ASR fundamentals, text normalisation, ITN, punctuation restoration, diarisation post-processing) — **UP from 2/30 to 3/33 with first AssemblyAI verification** | 3 / 33 | `nlp-engineer` (light touch) | [`mod-109-speech-text-interface`](lessons/mod-109-speech-text-interface) |
| 14 | NLP data engineering (corpus collection, language ID, dedup, PII scrubbing, deboilerplating, annotation workflow, weak supervision) | 12 / 33 | `nlp-engineer` | [`mod-110-nlp-data-engineering`](lessons/mod-110-nlp-data-engineering) |
| 15 | NLP-specific evaluation (BLEU / ROUGE / COMET / BERTScore / seqeval / SQuAD F1, statistical significance, contamination, slicing) — includes LLM-eval-authoring (LLM-as-judge, adversarial tests, regression suites) as a per-release engineer competency, now **four-cycle-persistent ≥ 36%** | 17 / 33 | `nlp-engineer` | [`mod-111-nlp-evaluation`](lessons/mod-111-nlp-evaluation) |
| 16 | Production NLP pipelines (spaCy Projects / HF Pipelines composition, document-level pipelines, NLP-specific drift monitoring, latency SLAs) | 23 / 33 | `nlp-engineer` | [`mod-112-production-nlp-pipelines`](lessons/mod-112-production-nlp-pipelines) |
| 17 | NLP systems design (task framing, model-family choice, build-vs-buy, evaluation gates, domain-adaptation strategy, cost/latency/quality) | 14 / 33 | `nlp-engineer` | [`mod-113-nlp-systems-design-and-responsible-release`](lessons/mod-113-nlp-systems-design-and-responsible-release) + [`project-103-nlp-capstone-production-system`](projects/project-103-nlp-capstone-production-system) |
| 18 | Domain-specialised NLP (clinical, legal, financial, scientific, government/defense, insurance) — survey-style coverage of the patterns NLP engineers meet at vertical employers | 20 / 33 | `nlp-engineer` (light touch) | [`mod-113-nlp-systems-design-and-responsible-release`](lessons/mod-113-nlp-systems-design-and-responsible-release) |
| 19 | Responsible NLP at engineer altitude (datasheets, model cards, demographic / dialect slicing, PII / toxicity / licensing) | 4 / 33 | `nlp-engineer` (light touch) | [`mod-113-nlp-systems-design-and-responsible-release`](lessons/mod-113-nlp-systems-design-and-responsible-release) |
| 20 | PyTorch / classical ML / FastAPI / Docker / MLflow / experiment tracking fundamentals | 31 / 33 (prereq) | `ml-engineer` (level 20) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught |
| 21 | Post-training stack depth (SFT / PEFT / RLHF / DPO / ORPO / KTO) | 7 / 33 (peer) | `fine-tuning-engineer` (level 30) | Touched only where NLP-task adaptation requires it; depth linked out to [`fine-tuning-engineer-learning`](../fine-tuning-engineer-learning) |
| 22 | RAG depth (chunking, vector stores, hybrid retrieval, rerankers, retrieval evaluation) | 11 / 33 (peer) | `rag-engineer` (level 25) | Surfaced at the QA (mod-105) and embeddings (mod-108) boundaries; depth linked out |
| 23 | LLM application development (prompting, agents, tool use, MCP / LangGraph / AutoGen / voice-agent frameworks, product integration) | 15 / 33 (peer) | `llm-application-developer` (level 25) | Surfaced in mod-106 (decoding) and mod-113 (systems-design build-vs-buy); depth linked out |
| 24 | Eval platform engineering (eval-as-product, statistical methodology depth, LLM-as-judge platform internals) | 2 / 33 (peer) | `model-evaluation-engineer` / `ai-eval-engineer` (level 30 / 25) | Module 111 covers the metric catalogue + per-release engineer-authored evals; platform depth linked out |
| 25 | Distributed-training PLATFORM engineering (multi-tenant schedulers, NCCL / fabric tuning) | 1 / 33 (peer) | `training-pipeline-engineer` (level 35) | Curriculum runs distributed training at operator altitude only; platform depth linked out |
| 26 | Deep ML / AI security (data poisoning, model extraction, training-data exfiltration, prompt-injection-resistance training) | 0 / 33 (higher) | `ai-infra-security-learning` (level 35) | Surfaced as awareness in mod-110 / mod-113; depth owned upstream |
| 27 | Governance / compliance / model cards / dataset licensing review / regulated-data NLP | 0 / 33 (peer) | `ai-governance-analyst` / `ai-risk-engineer` | Surfaced as awareness in mod-110 / mod-113; depth owned upstream |

## Signals not adopted (why the delta is empty)

Ten requirement themes cleared the 30% frequency bar this cycle. All are already covered by an existing module or already linked-out to a peer track.

1. **Generative NLP / LLMs — 24 / 33 (~73%).** Dominant expectation across four cycles (77% → 76% → 73% → 73% — within noise). Owned by mod-106. **No change.**
2. **Production NLP pipelines / MLOps — 23 / 33 (~70%).** Steady from 70% last cycle. Apple explicitly names 'production software,' Cubist 'end-to-end signals from data processing to performance testing.' Owned by mod-112. **No change.**
3. **Domain-specialised NLP — 20 / 33 (~61%).** Steady from 63% last cycle. Vertical breakdown: healthcare 8, finance/quant/insurance 6 (added Cubist this cycle), gov/defense/intel 3, legal 2, scientific 1, compliance 1. mod-113's light-touch survey remains the right level. **No change.**
4. **NLP-specific evaluation — 17 / 33 (~52%).** Steady from 50% last cycle. The LLM-eval-authoring sub-signal (LLM-as-judge, adversarial tests, regression suites) is at ~36% this cycle, having persisted ≥ 36% across FOUR consecutive cycles — this is the overdue mod-111 exercise-04 reframe watch item. **Action: content-authoring reframe of mod-111 exercise-04 must ship before 2027-03 to prevent escalation to plan-delta scope. NOT a plan-delta item this cycle.**
5. **LLM applications / agents — 15 / 33 (~45%).** Edged up from 40% last cycle; four-consecutive-cycle persistence (56% → 50% → 40% → 45%). All three new postings reinforce this theme. Peer-track owned (`llm-application-developer` level 25). This curriculum already links out from mod-106 (decoding) and mod-113 (build-vs-buy). **No change.**
6. **NLP systems design — 14 / 33 (~42%).** Steady from 40% last cycle. AssemblyAI 'build MVPs, debug integrations' and Cubist 'end-to-end signals' reinforce. Owned by mod-113 and reinforced by project-103. **No change.**
7. **Transformer internals — 13 / 33 (~39%).** Steady from 40% last cycle. Apple 'NLP models' added this cycle. Owned by mod-101 (co-taught with tokenization). **No change.**
8. **NLP data engineering — 12 / 33 (~36%).** Steady from 37% last cycle. Cubist 'data processing' added this cycle. Owned by mod-110. **No change.**
9. **Information extraction — 11 / 33 (~33%).** Stable from 34% last cycle after the material 2026-11 jump from 9% to 34%. Cubist 'extract trading signals from text data' added this cycle. Owned by mod-104; coverage reinforcement, not a gap. **No change.**
10. **RAG / vector databases — 11 / 33 (~33%).** Steady from 33% last cycle; peer-track owned (rag-engineer). Cubist 'LLMs, RAG, agents' added this cycle. **No change.**

Also notable:

- **Embeddings / representation — 9 / 33 (~27%).** Dropped just below the 30% threshold — one-cycle dip after a single cycle at threshold, within noise. No coverage-decision change. mod-108 retained per authoritative-reference grounding and per the embedding-heavy nature of the rag-engineer / retrieval boundary.
- **Thomson Reuters legal-NLP persistent vacancy — CONFIRMED this cycle.** The 2026-11 cycle flagged this as a signal if a third repost appeared in 2027-Q1. The 2026-12-02 Brooklyn-NY repost at a new URL with the same role scope confirms the pattern one cycle early. Observed cadence: ~8 weeks (2026-10-02 → 2026-12-02). Response: no plan-delta item (continuity bias; mod-113 already names Thomson Reuters in the legal-NLP domain-survey subsection). If a 2027-02 repost confirms the cadence, add a one-sentence mod-113 note identifying Thomson Reuters as a recurring NLP/LLM-for-legal-content employer — content-authoring work, not a plan-delta item.
- **AI-assisted engineering fluency (Claude Code / Cursor / Copilot) — 3 / 33 (~9%).** New sub-signal surfacing across the 2026-11 → 2026-12 window (Midi Health, EvolutionIQ, AssemblyAI). Below threshold and NOT NLP-specific — AI-assisted coding is a general engineering-craft expectation tracked at the ml-engineer prereq level and the llm-application-developer peer track. **Below-threshold watch item.**
- **Government / defense / intel domain NLP — 3 / 33 (~9%).** Plateaued this cycle — no new postings in the vertical. Four-cycle trajectory: 0% → 5% → 10% → 9%. Below the 30% threshold. If a FOURTH distinct employer appears in the vertical by 2027-03, add a one-paragraph mention to mod-113's domain-survey subsection. **Below-threshold watch item.**

## Posting evidence — summary

Full verbatim posting data in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `postings`. Summary of the 33 verified in-window postings:

| # | Employer | Title | Date observed | Date posted | Location | Salary | Verification |
|---|---|---|---|---|---|---|---|
| 1 | Babel Street | NLP/Linguistics Software Engineer | 2026-10-04 | est.:2026-Q3 | Somerville, MA | $100k-$120k | carryover |
| 2 | Point72 | NLP Researcher (prev. NLP / AI Engineer) | 2026-11-04 | est.:2026-Q3 | New York, NY | not published | carryover |
| 3 | Point72 | NLP Engineer | 2026-11-04 | est.:2026-Q3 | New York, NY | not published | closed 2026-11-12 (verified today) |
| 4 | Point72 | Research Engineer, Knowledge Graph Intelligence | 2026-11-04 | est.:2026-Q3 | New York, NY | $175k-$250k | carryover |
| 5 | Glean | Machine Learning Engineer, Assistant Quality | 2026-11-04 | est.:2026-Q3 | San Francisco, CA (Hybrid) | $180k-$300k | re-verified 2026-12-04 |
| 6 | Ai2 | Senior Research Engineer, Olmo + Molmo | 2026-11-04 | est.:2026-Q3 | Seattle, WA | $174k-$261k | re-verified 2026-12-04 |
| 7 | Ai2 | Young Investigator, Open Language Models for Biology | 2026-11-04 | est.:2026-Q3 | Seattle, WA | $159k | carryover |
| 8 | CoreStory | AI Engineer | 2026-10-04 | est.:2026-Q3 | Remote US | not published | carryover |
| 9 | 6sense | Sr. Machine Learning Engineer | 2026-11-04 | est.:2026-Q3 | San Francisco, CA | $200k-$261k | carryover |
| 10 | 6sense | ML Engineer III | 2026-10-04 | 2026-08-11 | Bengaluru, India | not published | carryover |
| 11 | Twilio | Machine Learning Engineer | 2026-10-04 | est.:2026-Q3 | Remote — Ireland | not published | carryover |
| 12 | Institute of Foundation Models | Research Engineer - NLP | 2026-10-04 | est.:2026-Q3 | Abu Dhabi, UAE | not published | carryover |
| 13 | Truveta | Machine Learning Engineer - LLMs & Generative AI | 2026-10-04 | est.:2026-Q3 | Seattle, WA | $155k-$175k | carryover |
| 14 | Midi Health | Senior Software Engineer, AI Engineer | 2026-11-04 | est.:2026-Q3 | SF or Palo Alto, CA (Hybrid) | $170k-$210k | re-verified 2026-12-04 |
| 15 | Get Well Network (GW RhythmX) | AI Engineer | 2026-10-04 | est.:2026-Q3 | Bangalore, India | not published | carryover |
| 16 | TeleTracking Technologies | Machine Learning Engineer III | 2026-10-04 | est.:2026-Q3 | Pittsburgh, PA | not published | carryover |
| 17 | Layer Health | Forward Deploy Data Scientist | 2026-11-04 | est.:2026-Q3 | Boston or NYC (Hybrid) | $150k-$180k | re-verified 2026-12-04 |
| 18 | Flagship Pioneering (FL105) | Machine Learning Research Engineer | 2026-10-04 | est.:2026-Q3 | Cambridge, MA | $120k-$193k | carryover |
| 19 | AvePoint | Junior AI Engineer | 2026-10-04 | 2026-09-14 | Da Nang, Vietnam | not published | carryover |
| 20 | GitLab | Senior Software Engineer, NLP | 2026-10-04 | est.:2026-Q3 | Remote (Americas/EMEA) | not published | carryover |
| 21 | GitLab | Staff Software Engineer - NLP | 2026-11-04 | est.:2026-Q3 | Bangalore, India | not published | carryover |
| 22 | Grammarly | Machine Learning Engineer, Agents | 2026-10-04 | est.:2026-Q2 | San Francisco, CA (Hybrid) | $256k-$506k | carryover (closed) |
| 23 | Behavox | Senior NLP Engineer | 2026-11-04 | 2026-10-16 | Toronto, Canada | $170k-$230k CAD | re-verified 2026-12-04 |
| 24 | BTI360 | NLP Engineer - Clearance Required | 2026-11-04 | 2026-10-15 | Herndon, VA | $125.9k-$247.9k | re-verified 2026-12-04 |
| 25 | Clera | Founding Engineer, NLP Systems & Infrastructure | 2026-11-04 | 2026-10-28 | Munich, Germany | €60k-€120k | carryover |
| 26 | Dandelion Health | NLP / LLM Data Scientist | 2026-11-04 | 2026-09-22 | NY Remote | $135k-$165k | carryover |
| 27 | Zimmer Biomet | NLP Engineer | 2026-11-04 | 2026-09-28 | Bangalore, India | 10-14 LPA | carryover |
| 28 | EvolutionIQ | Senior Machine Learning (ML) Engineer (AI Insurtech) | 2026-11-04 | 2026-08-05 | New York, NY or Remote | $190k-$225k | re-verified 2026-12-04 |
| 29 | Thomson Reuters | Senior Machine Learning Engineer – NLP / LLM | 2026-12-04 | 2026-12-02 | Brooklyn, NY (Hybrid) | $100k-$235k | **reposted — persistent-vacancy signal confirmed** |
| 30 | Hebbia AI | Applied AI Research Engineer, LLM & NLP (SF) | 2026-11-04 | 2026-07-24 | San Francisco, CA | $160k-$300k | carryover (closed) |
| 31 | Apple | Software Engineer in Natural Language Processing (NLP) and Machine Learning (ML) | 2026-12-04 | 2026-11-04 | Seattle, WA | not published | **new this cycle** |
| 32 | AssemblyAI | Applied AI Engineer | 2026-12-04 | 2026-11-13 | San Francisco or London or NYC (Hybrid 3d/wk) | US $150k-$250k OTE / UK £90k-£145k OTE | **new this cycle** |
| 33 | Cubist Systematic Strategies (Point72) | NLP Engineer | 2026-12-04 | 2026-11-10 | New York, NY | not published | **new this cycle** |

## Ownership map — quick reference

- **NLP Engineer (this track, level 30)** owns language-specific depth end-to-end: tokenization theory, classical NLP, modern transformer NLP for sequence / structured / generative language tasks (NER, classification, summarisation, MT, information extraction, semantic parsing, text generation), embeddings and representation learning, multilingual and low-resource NLP, the speech / text interface where relevant, NLP-specific data engineering and evaluation, and production NLP-pipeline / systems design.
- **ML Engineer** (level 20) owns the build-altitude practitioner workflow this curriculum assumes.
- **Senior ML Engineer** (level 30, peer ladder) is the *generalist* peer at the same level — overlaps in NLP vocabulary but does not own the depth.
- **Staff / Principal ML Engineer** (level 40+) inherit / link to this packet for NLP depth.
- **Fine-Tuning Engineer** (level 30, peer specialist) owns the post-training stack (SFT / PEFT / RLHF / DPO).
- **RAG Engineer** (level 25) owns retrieval-augmented generation depth. Surfaced at mod-105 and mod-108 boundaries only.
- **LLM Application Developer** (level 25) owns prompting, agents, tool use, product integration (including voice-agent frameworks). Surfaced in mod-106 and mod-113 only.
- **Model Evaluation / AI Eval Engineer** (level 30 / 25) own eval-as-platform depth. This curriculum owns the NLP metric catalogue and per-release engineer-authored evals (mod-111).
- **Training Pipeline Engineer** (level 35) owns distributed-training INFRASTRUCTURE.
- **AI Infrastructure Security Engineer** (level 35) owns deep ML/AI security.
- **AI Governance Analyst / AI Risk Engineer** own governance / compliance / risk depth.

## Conclusion

Under the continuity bias, this cycle produced **zero net additions** for the fourth consecutive quarter. Every requirement that cleared the frequency threshold is already either owned by an existing module (mod-101 – mod-113) or owned by a peer track that this curriculum already links out to. The empty delta is captured in [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json).

Two content-authoring actions worth attention:

1. **Overdue: LLM-quality eval authoring reframe of mod-111 exercise-04.** Now at four-cycle persistence ≥ 36% (44% → 50% → 37% → 36%). Must ship before 2027-03 to prevent escalation to plan-delta scope. The reframe adds LLM-as-judge, regression-suite authoring, and adversarial-test authoring as first-class per-release engineer competencies to the existing human-evaluation-protocol-design exercise.
2. **Confirmed: Thomson Reuters legal-NLP persistent vacancy.** Reposts observed 2026-10-02, 2026-10-27, 2026-12-02 (~8-week cadence). If a 2027-02 repost confirms the cadence, add a one-sentence mod-113 note identifying Thomson Reuters as a recurring NLP/LLM-for-legal-content employer — content-authoring work, not a plan-delta item.

Below-threshold watch items for 2027-03:

- **Government / defense / intel domain NLP** (Babel Street, BTI360, Clera): plateaued at 3 employers across four cycles. If a FOURTH distinct employer appears, add a one-paragraph mention to mod-113's domain-survey subsection.
- **AI-assisted engineering fluency** (Claude Code / Cursor / Copilot) as a required capability: new sub-signal at 9% (Midi Health, EvolutionIQ, AssemblyAI). If ≥ 15% by 2027-03 AND named NLP-specifically, reconsider.

<!-- needs-research: (1) retry remaining frontier-lab careers pages (OpenAI, Anthropic, Cohere, Mistral, xAI, AI21, Reka, Meta GenAI, Google DeepMind, Nvidia) with the rendering path that worked for Apple this cycle — Apple's success suggests the shortfall is per-vendor-template rather than structural; (2) retry remaining speech-vendor careers (Deepgram, Rev, Speechmatics) using the rendering path that worked for AssemblyAI this cycle; (3) retry MT-vendor careers (DeepL, Lilt, Smartling, ModelFront) for a fifth attempt — four cycles of zero hits is itself a signal that MT hiring has migrated out of visible aggregator channels and into employer-direct recruiting; (4) measure Thomson Reuters repost cadence — the 2026-10 and 2026-12 repostings establish a ~8-week cadence; if a third repost lands in 2027-02 that is a persistent-vacancy signal worth naming in mod-113's legal-NLP survey; (5) if the LLM-eval-authoring reframe of mod-111 exercise-04 ships before 2027-03, measure whether its uptake addresses the FOUR-cycle gap or whether a standalone exercise is warranted; if it has NOT shipped, escalate to content-authoring blocker status — a four-cycle persistence is unambiguous. Under-sampled areas worth deliberate recruitment: multilingual / MT (1/33), tokenization theory (2/33), sequence labelling / NER (1/33), QA (0/33), summarisation (1/33). The zero / near-zero counts in these foundational modeling tasks continue to reflect 'LLM' being the umbrella hiring term rather than the tasks disappearing. -->
