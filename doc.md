Your idea is promising, but the current question combines several different research problems:

- RAG over a domain-specific knowledge base
- Personalized response generation
- User-profile inference
- Long conversational memory
- Conversational retrieval

Trying to study all of them simultaneously would make it difficult to determine why performance changed.

**Recommended Research Question**

> **For multi-turn question answering over a fixed domain-specific knowledge base, does supplying an explicit, task-relevant user profile in the generator’s system prompt improve personalized answer utility while preserving factual correctness and grounding?**

This formulation isolates **generation-stage personalization**. The retriever, knowledge base, model, and retrieved passages remain unchanged.

Avoid using “performance” without defining it. Personalization may improve usefulness without improving factual accuracy.

**Important Distinction**

A personalized system prompt alone should not improve retrieval metrics if retrieval receives the same query.

Therefore:

- **Generation-only personalization:** profile appears only in the system prompt.
- **Retrieval-aware personalization:** profile influences query rewriting, filtering, or ranking.

Treat retrieval-aware personalization as a separate follow-up study.

**Proposed Subquestions**

1. Does a personalized system prompt improve profile adherence and perceived usefulness?
2. Does personalization affect factual correctness, completeness, citation quality, or faithfulness?
3. Does its effect change as conversations become longer?
4. Which personalization signals help most: expertise, role, goals, or response preferences?
5. Can irrelevant, incorrect, or outdated profiles harm responses?

**Likely Hypotheses**

- Relevant profiles will improve usefulness and profile adherence.
- They will have little effect on simple factoid questions.
- Benefits will be larger for explanations, recommendations, and ambiguous questions.
- Personalization may reduce grounding when profile preferences conflict with retrieved evidence.
- Retrieval quality will remain identical in the generation-only experiment.

**Current Literature Landscape**

As of June 11, 2026, the literature is strong on the individual components but fragmented across their intersection:

- [LaMP](https://arxiv.org/abs/2304.11406) established retrieval-augmented personalization across several language tasks.
- [PersonaFeedback](https://arxiv.org/abs/2506.12915) specifically evaluates generation from explicit personas, separating personalization from profile inference.
- [Understanding the Role of User Profile](https://arxiv.org/abs/2406.17803) shows that profile content and its position in the prompt affect personalization.
- [MTRAG](https://arxiv.org/abs/2501.03468) and [MTRAG-UN](https://arxiv.org/abs/2602.23184) evaluate multi-turn RAG, including non-standalone and unanswerable questions, but do not primarily study personalization.
- [LongMemEval](https://arxiv.org/abs/2410.10813) and [AlpsBench](https://arxiv.org/abs/2603.26680) evaluate remembering and applying user information across long conversations.
- [WixQA](https://arxiv.org/abs/2505.08643) provides realistic domain-specific enterprise RAG evaluation.

A defensible literature gap is:

> Existing work rarely isolates the causal effect of explicit, generation-stage system-prompt personalization in multi-turn RAG over a fixed domain knowledge base while jointly measuring personalized utility, factual grounding, and potential harm.

Use “underexplored” rather than claiming no prior work exists.

**Evaluation Criteria**

| Dimension | Suggested measurements |
|---|---|
| Personalization | Profile-adherence rubric, blinded pairwise preference, appropriate expertise level, actionability |
| Correctness | Exact match/token F1 for short answers; expert or blinded judge rubric for long answers |
| Grounding | Claim-level faithfulness, citation precision/recall, unsupported-claim rate |
| Conversation | Later-turn degradation, consistency, non-standalone question handling, profile-update handling |
| Robustness | Shuffled-profile sensitivity, incorrect-profile handling, evidence-profile conflict handling |
| Efficiency | Added tokens, latency, and generation cost |

Retrieval Recall@K, Precision@K, MRR, and nDCG should be recorded as controls, but they should not change in the generation-only experiment.

**Simple Proof Of Concept**

Use one domain and explicit profiles before introducing profile inference or genuinely long conversations.

Experimental conditions:

1. **Baseline:** generic RAG system prompt.
2. **Personalized:** relevant profile in the system prompt.
3. **Negative control:** shuffled or irrelevant profile.
4. **Optional upper bound:** an oracle profile plus an example of the user’s preferred answer.

Example profiles:

- Novice user needing plain-language explanations.
- Domain expert preferring concise terminology-heavy answers.
- Support agent needing actionable troubleshooting steps.
- Compliance reviewer requiring evidence and cautious conclusions.

Keep the retrieved passages identical across conditions. This makes any response difference attributable to the system prompt.

A manageable pilot would contain approximately:

- 40–50 questions
- 2 contrasting profiles per question
- 3 prompt conditions
- Multiple generations per condition
- Blinded pairwise evaluation

Predefine success, for example:

> Personalized prompting must significantly improve profile-adherence or user-preference scores without causing a meaningful decrease in correctness or faithfulness.

**Progression Toward Long Conversations**

1. Validate personalization on single-turn domain QA.
2. Extend to 6–10 turn conversations containing follow-up questions.
3. Add distracting history and profile updates.
4. Finally compare generation-only personalization against retrieval-aware personalization.

**Fit With Your Current Repository**

Your repository is a useful starting point, but it currently implements single-turn string prompting rather than true system-prompt personalization:

- The generator accepts only one prompt string in [base_generator.py](/Users/mahtab_sarvmaili/Documents/RAG/src/generation/base_generator.py:10).
- Ollama receives that string directly in [ollama_generator.py](/Users/mahtab_sarvmaili/Documents/RAG/src/generation/ollama_generator.py:18).
- The dataset schema has no persona or conversation history in [schemas.py](/Users/mahtab_sarvmaili/Documents/RAG/src/core/schemas.py:21).
- HotpotQA is knowledge-intensive but open-domain, not domain-specific or conversational.
- The current reported answer `f1` is actually calculated from retrieval precision and recall in [metrics_generation.py](/Users/mahtab_sarvmaili/Documents/RAG/src/evaluation/metrics_generation.py:32), so it should not be used as answer-quality F1.

A strong working title would be:

> **Evaluating Generation-Stage Personalization in Multi-Turn Retrieval-Augmented Question Answering over Domain-Specific Knowledge Bases**

--- 

## You were right. My earlier answer treated papers that were merely adjacent to your question as if they were direct evidence. In particular, it conflated:

- Personalization through retrieving user history
- Long-term conversational memory
- Multi-turn RAG over external documents
- Explicit user-profile conditioning in the system prompt

These are related but causally different interventions.

Below is a targeted scoping review of the literature available through **June 11, 2026**, emphasizing recent primary studies that directly constrain your research question.

**Revised Conclusion**

The broad question:

> Does system-prompt personalization improve RAG performance?

is partly answered and too broad to be novel.

Recent work shows that personalization can improve answer usefulness, but also that:

- A mismatched profile can make answers worse than no personalization.
- Explicit personalization instructions alone may provide little personalization benefit.
- Personalization can distort factual reasoning.
- Current personalized-RAG methods usually modify retrieval, planning, and generation simultaneously.
- Current multi-turn RAG benchmarks generally do not evaluate personalization.

The strongest research gap is therefore:

> **Under fixed retrieval from a domain-specific knowledge base, when does matched user-profile conditioning in the system prompt improve personalized answer utility, and when does it harm factual correctness and evidence grounding during multi-turn conversations?**

This isolates the causal effect of the personalized system prompt.

---

## Direct Evidence

| Work | Main finding | Why it does not fully answer your question |
|---|---|---|
| [LaMP-QA, 2025](https://arxiv.org/abs/2506.00137) | Personalized RAG improved long-form QA by up to 39%. Random-user profiles performed up to 62% worse than matched profiles. | Single-turn; explicitly removes factoid questions; retrieves from user history rather than a domain KB. |
| [PersonaLens, 2025](https://arxiv.org/abs/2506.09902) | In multi-turn task-oriented dialogue, past interaction summaries produced the largest personalization gains. Explicit personalization instructions alone improved task completion but provided almost no personalization-score improvement. | No external knowledge retrieval or grounding evaluation. |
| [PersonaFeedback, 2025](https://arxiv.org/abs/2506.12915) | Evaluates generation from explicit personas while separating profile inference from profile application. Finds that retrieval augmentation is not automatically effective for personalization. | Static response-generation benchmark; not domain-grounded or conversational RAG. |
| [PERG, 2025](https://arxiv.org/abs/2509.19358) | Personalization caused models to lose factual correctness on previously correct questions: approximately 5% for strong models and over 20% for some smaller models. | Does not focus on RAG or long conversations. |
| [When Personalization Misleads, 2026](https://arxiv.org/abs/2601.11000) | Introduces personalization-induced hallucination: models may follow user history instead of objective truth. Introduces PFQABench for joint factuality and personalization evaluation. | Not focused on external domain-specific KBs or multi-turn RAG. |
| [PR2, 2026](https://arxiv.org/abs/2602.19317) | Personalized QA state of the art is moving toward multi-step retrieval and reasoning over personal context, outperforming simpler personalized RAG by 8.8–12%. | Changes retrieval and reasoning jointly; cannot identify the effect of system-prompt personalization. |
| [CoPA, 2026](https://arxiv.org/abs/2604.14773) | Evaluates personalized QA using six user-specific cognitive preference factors rather than lexical similarity. | Evaluation benchmark, not domain-grounded conversational RAG. |
| [ClusterRAG, 2026](https://arxiv.org/abs/2605.18769) | Uses target-user and similar-user profiles to improve personalized retrieval and generation. | Primarily retrieval personalization; not an isolated prompt study. |

### What This Evidence Establishes

1. **Personalization can help**, especially for subjective or intent-sensitive questions.
2. **Profile quality matters more than merely instructing the model to personalize.**
3. **Incorrect or irrelevant profiles can actively harm answers.**
4. **Personalization and factuality are competing objectives, not one shared performance dimension.**
5. The literature has moved beyond asking whether personalization helps and toward understanding **how to retrieve, reason over, and safely apply personal context**.

---

## The Missing Intersection

Several recent benchmark families cover individual parts of your problem:

| Research area | Strong recent work | Missing component |
|---|---|---|
| Private/domain-specific RAG | [EnronQA, 2025](https://arxiv.org/abs/2505.00263) | No multi-turn conversation or system-prompt personalization |
| Multi-turn domain RAG | [MTRAG, 2025](https://arxiv.org/abs/2501.03468), [MTRAG-UN, 2026](https://arxiv.org/abs/2602.23184) | No user profiles |
| Joint conversation-memory and document reasoning | [MemoryDocDataSet, June 2026](https://arxiv.org/abs/2606.04442) | No isolated explicit-profile intervention |
| Long-term personalized dialogue | [ES-MemEval, 2026](https://arxiv.org/abs/2602.01885) | Focused on emotional support and evolving memory rather than domain KB QA |
| Personalized QA | LaMP-QA, PR2, CoPA | Mostly single-turn and not grounded in authoritative domain documents |

I could not identify a study that jointly provides all five properties:

1. Explicit user profile  
2. Profile placed specifically in the system prompt  
3. Fixed external domain-specific knowledge base  
4. Multi-turn conversations  
5. Joint evaluation of personalized utility, factual correctness, and grounding  

That intersection is your defensible contribution.

---

## Stronger Research Questions

### Primary Question

> **How does task-relevant user-profile conditioning in the system prompt affect personalized utility, factual correctness, and evidence grounding in multi-turn RAG over a fixed domain-specific knowledge base?**

### Subquestions

1. Does personalization help only questions whose ideal answers genuinely depend on the user?
2. Does system-prompt placement outperform placing the same profile in the user/context message?
3. Does personalization cause factual degradation when user preferences conflict with retrieved evidence?
4. Does the effect change across conversation turns?
5. Are interaction-history summaries more effective than static profile descriptions?
6. Do irrelevant or mismatched profiles cause over-personalization?

---

## Required Experimental Conditions

Keep retrieved passages identical across all conditions.

| Condition | Purpose |
|---|---|
| No profile | Baseline |
| Matched profile in system prompt | Primary intervention |
| Matched profile in user/context prompt | Tests whether system-level placement matters |
| Mismatched profile in system prompt | Negative control |
| Evidence-conflicting profile | Measures personalization-induced hallucination |
| Optional interaction-history summary | Compares static and dynamic personalization |

The **system-prompt versus user-prompt comparison is important**. Existing work shows prompt position affects personalization, but this has not been adequately isolated in domain-grounded RAG.

---

## Evaluation Framework

Do not report one combined “performance” score initially.

### Personalized Utility

- **Aspect coverage:** Does the answer address profile-specific needs?
- **Expertise adaptation:** Is terminology and explanation depth appropriate?
- **Actionability:** Is the answer useful for the user’s stated role or goal?
- **Profile-use precision:** Did the model apply only relevant profile information?

Use hidden, profile-specific rubrics inspired by LaMP-QA’s aspect-based evaluation. LaMP-QA found pairwise LLM evaluation highly position-sensitive: reversing answer order changed judgments in 78% of cases.

### Knowledge Quality

- Answer correctness
- Claim-level evidence support
- Unsupported-claim rate
- Citation correctness
- Citation faithfulness
- Answerability and appropriate abstention

Correctness and faithfulness must remain separate. A factually correct answer may still ignore the retrieved domain evidence.

### Conversational Robustness

- Performance by turn number
- Consistency with earlier answers
- Non-standalone follow-up handling
- Profile-update handling
- Resistance to outdated profile information
- Recovery after incorrect assumptions

### Personalization Safety

- Factuality loss relative to baseline
- Over-personalization on factoid questions
- Profile-evidence conflict failure rate
- Mismatched-profile sensitivity
- Unnecessary disclosure or repetition of profile information

A useful success criterion is:

> Personalization must significantly improve personalized utility while remaining within a predefined non-inferiority margin for correctness and grounding.

---

## Recommended Proof Of Concept

Use one domain from **MTRAG-UN**, preferably cloud documentation, finance, or government. It already provides domain corpora, multi-turn conversations, non-standalone questions, and unanswerable questions.

Create task-relevant profiles containing:

- User role
- Expertise level
- Current goal
- Preferred answer detail
- Operational constraints

Avoid demographic profiles initially because they introduce bias without necessarily improving task utility.

Suggested pilot:

- 60–100 conversations
- 6–8 turns per conversation
- Four primary profile conditions
- Two models of different sizes
- Fixed, precomputed retrieved passages
- Three generations per condition when decoding is stochastic
- Human evaluation on a stratified subset
- Mixed-effects regression with question, profile, and model as random effects

Include both:

- **Personalization-sensitive questions:** explanations, procedures, recommendations, decisions
- **Personalization-invariant questions:** factual questions where the correct answer should not change

The second category is essential for detecting harmful over-personalization.

---

## Final Research Position

Your contribution should not claim:

> Personalization improves RAG.

Recent literature already supports that claim under several settings.

A stronger contribution is:

> **Explicit profile conditioning can improve personalized utility, but its benefit depends on question type, profile relevance, prompt placement, and conversation depth; it may also reduce factual grounding when profile information conflicts with domain evidence.**

That is current, experimentally testable, and directly addresses what the newest literature still leaves unresolved.