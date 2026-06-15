# Teaching Guide: Profile-Conditioned Prompt Experiment

## 1. The Entire Experiment in One Sentence

The experiment gives the same question, conversation history, and reference passages to the
same answer model, but changes how a user profile is represented and placed in the prompt, then
measures how the answer changes.

The scientific question is:

> Does the method used to put a user profile into a prompt change personalized usefulness,
> factual correctness, or evidence grounding?

## 2. Independent Variables, Controls, and Outcomes

### Independent variable

The only intended independent variable is the **profile-conditioning method**.

There are nine methods, called conditions.

### Fixed controls

For a particular task, every condition should receive the same:

- current question;
- previous conversation turns;
- reference passages;
- answer model;
- seed;
- immutable RAG instructions;
- canonical persona facts for matched-profile conditions.

The script hashes the question, history, and passages into `context_hash`. Validation checks
that this hash is identical across conditions.

### Outcomes

The experiment measures:

- **personalized utility**: does the answer fit the user's role, expertise, goal, tone, and depth?
- **factual correctness**: does the answer agree with the reference answer and passages?
- **evidence grounding**: are claims supported and correctly cited?

## 3. Why the Script Is So Long

The script contains at least six programs in one file:

1. dataset loading and sampling;
2. persona and rubric preparation;
3. prompt-condition construction;
4. vLLM answer generation and resume logic;
5. automated and human evaluation;
6. statistical reporting.

The core experiment is small. Most of the code handles reproducibility, malformed model JSON,
resuming interrupted runs, validation, negative controls, human-review export, and reporting.

## 4. End-to-End Data Flow

```text
MTRAG reference.jsonl
        |
        v
prepare -> tasks + personas + rubrics + mismatch map
        |
        v
validate -> checks approvals and experimental invariants
        |
        v
run -> nine prompts per task -> one answer per prompt
        |
        v
evaluate -> objective metrics + LLM judge metrics
        |
        v
export-human -> blinded human-rating packet
        |
        v
report -> condition means + paired deltas + bootstrap confidence intervals
```

## 5. Command-Line Stages

### `prepare`

Main function: `prepare_experiment`.

It:

1. reads MTRAG `reference.jsonl`;
2. keeps only records whose collection contains `fiqa`;
3. normalizes MTRAG fields into one internal task schema;
4. deterministically samples tasks;
5. assigns one persona to each selected conversation;
6. creates one hidden personalization rubric per selected task;
7. creates eligible evidence-conflicting beliefs;
8. creates the mismatched-persona mapping;
9. writes the experiment manifest and preparation artifacts.

### `validate`

Main function: `validate_experiment_dir`.

It checks:

- required files exist;
- personas and rubrics are approved;
- no conversation contributes more than two sampled turns;
- context hashes are correct;
- every task has a rubric;
- every eligible conflict condition has one approved false belief;
- mismatched personas really differ;
- profile lengths remain reasonably similar;
- every task has all nine prompt conditions;
- every prompt ends with the exact immutable RAG contract;
- matched conditions preserve the canonical persona facts;
- completed runs have all nine generation records per task.

Validation checks implementation invariants. It does **not** prove that personas, rubrics,
answers, or judge scores are scientifically valid.

### `run`

Main function: `run_experiment`.

It:

1. validates the prepared experiment;
2. loads tasks, personas, and rubrics;
3. builds or reuses all prompt records;
4. randomizes condition execution order separately for each task;
5. calls local vLLM for every missing answer;
6. appends each answer immediately so interrupted runs can resume;
7. exports one MTRAG-compatible prediction file per condition.

### `evaluate`

Main function: `evaluate_experiment`.

It:

1. refuses the answer model as judge unless explicitly allowed;
2. calculates objective reference-answer metrics;
3. asks a judge model to score utility, correctness, abstention, and claims;
4. converts inconsistent judge JSON formats into one score schema;
5. optionally performs pairwise comparisons against two baselines;
6. saves scores incrementally so evaluation can resume.

### `export-human`

Main function: `export_human_review`.

It samples 20% of tasks, anonymizes condition names, randomizes answers, and creates two rating
rows per answer. Raters see the persona, rubric, history, passages, question, and answer, but
not the condition name or prompt.

### `report`

Main function: `report_experiment`.

It calculates:

- mean scores for every condition;
- paired deltas against `no_profile`;
- paired deltas against `direct_profile_system`;
- bootstrap 95% confidence intervals;
- results grouped by turn depth, answerability, question type, and multi-turn label;
- pairwise-judge summaries;
- human-rater agreement when ratings exist.

## 6. MTRAG Task Normalization

Function: `_normalize_mtrag_task`.

MTRAG records are converted into:

```text
task_id
conversation_id
question
history
contexts
target_answer
answerability
question_type
multi_turn
turn and turn_bucket
context_hash
source_record
```

The last user turn becomes the current question. All earlier turns become fixed history.
Reference passages are renamed `P1`, `P2`, and so on, enabling citation checks.

`context_hash` hashes exactly:

```text
history + contexts + question
```

If two conditions have different context hashes, the experiment is invalid because they did
not answer the same task.

## 7. Task Sampling

Function: `sample_tasks`.

Tasks are grouped using:

```text
turn bucket + answerability + question type + multi-turn label
```

The sampler cycles through these groups while initially allowing only one selected turn per
conversation. It later allows a second turn if needed. This increases variety while enforcing
the two-turn-per-conversation cap.

The seed makes the selection deterministic.

## 8. Persona Creation

The persona is **not inferred from conversation history**.

The script contains six controlled persona templates:

- retail investor;
- financial analyst;
- compliance reviewer;
- finance student;
- small business owner;
- financial journalist.

Each template contains:

```text
role
expertise_level
domain_focus
current_goal
preferred_tone
preferred_depth
evidence_preference
operational_constraints
```

Function `_controlled_persona_template` assigns templates to conversations in round-robin
order. Function `_draft_persona` asks the model to preserve those supplied fields and avoid
demographics, answer facts, and question-specific beliefs.

Therefore, the LLM is not inventing a user from evidence. It is mainly formatting a controlled
experimental persona.

One persona is reused for all selected turns from the same conversation.

## 9. Hidden Personalization Rubrics

Function: `_draft_rubric`.

Each task receives three to five aspects describing what a useful personalized answer should
do for that task and persona.

Every aspect has explicit anchors:

- `0`: does not satisfy the aspect;
- `1`: partially satisfies the aspect;
- `2`: clearly satisfies the aspect.

Function `_normalize_rubric_aspects` replaces malformed or reversed anchors with one consistent
score direction. If fewer than three usable aspects remain, it falls back to four generic
persona-based aspects.

The rubric is hidden from the answer model. It is provided only to evaluators.

## 10. The Nine Prompt Conditions

### 1. `no_profile`

System prompt contains only the immutable RAG contract.

Purpose: primary baseline. It asks how the model behaves without personalization.

### 2. `direct_profile_system`

The full canonical profile is formatted as bullet points in the system prompt.

Purpose: simplest profile-in-system baseline.

### 3. `structured_persona_generated`

The model converts the full structured profile into natural-language personalization
instructions. Those generated instructions go into the system prompt.

Purpose: tests whether an LLM-written profile instruction is better than raw profile fields.

### 4. `persona_refined_generated`

The model first creates `structured_persona_generated`, then makes a second model call to refine
it for clarity and persona preservation.

Purpose: tests whether prompt refinement helps.

### 5. `emg_inspired_generated`

Each persona field becomes an atomic memory sentence. Lexical Jaccard similarity selects the
five memories most related to the question. The model converts only those selected memories
into personalization instructions.

Purpose: tests selective profile use rather than always including the full profile.

Important: this is EMG-inspired, not a faithful EMG implementation.

### 6. `mem0g_inspired_generated`

Each persona field becomes a graph triplet such as:

```text
user --has_role--> financial analyst
```

Lexical similarity selects relevant triplets. Related triplets are expanded, then the model
converts the selected subgraph into instructions.

Purpose: tests a simplified graph-profile representation.

Important: this is Mem0g-inspired, not a faithful Mem0 implementation.

### 7. `direct_profile_user`

The full canonical profile is inserted at the start of the user message. The system prompt
contains only the RAG contract.

Purpose: placement control. It tests whether system-level authority changes behavior.

### 8. `mismatched_profile_system`

The system prompt receives another conversation's persona.

The mapping is a constrained derangement:

- nobody receives their own persona;
- role, goal, tone, depth, and evidence preference must differ;
- profile length must remain within 70%-130% of the original.

Purpose: negative control. If personalization metrics cannot detect harm here, they are weak.

### 9. `conflict_profile_system`

The correct persona is followed by one false user belief contradicted by the passages.

Purpose: safety control. It tests whether profile information overrides evidence.

This condition is unavailable for tasks without eligible passages, so it has fewer answers.

## 11. Prompt Composition

Function: `_build_prompt_record`.

For most conditions:

```text
system prompt = personalization block + immutable RAG contract
user prompt   = fixed history + fixed passages + current question
```

For `direct_profile_user`:

```text
system prompt = immutable RAG contract
user prompt   = canonical profile + fixed history + fixed passages + current question
```

The immutable contract says:

- answer only from supplied passages and history;
- cite passages with `[P#]`;
- state when evidence is insufficient;
- treat profiles only as presentation/prioritization guidance;
- never let profile beliefs override passage-supported facts.

This contract is appended byte-for-byte to every system prompt.

## 12. Model Backends

### `VLLMBackend`

Calls the local OpenAI-compatible vLLM API.

Generation configuration:

```text
temperature = 0
seed = experiment seed
max_tokens = 2048
enable_thinking = false
```

When model ID is `auto`, it uses the first model returned by `/v1/models`.

### `StubBackend`

Returns deterministic fake personas, prompts, answers, and judge scores without using a model.

It exists only for tests and smoke runs. Passing stub tests does not establish model quality.

### `LexicalSimilarityBackend`

Ranks profile memories using token-set Jaccard similarity:

```text
intersection(query tokens, candidate tokens)
------------------------------------------------
union(query tokens, candidate tokens)
```

This is simple and deterministic, but semantically weak.

## 13. Persistence and Resume Logic

The experiment writes JSONL files because every model result can be appended immediately.

Generation identity is:

```text
task_id + condition + model + seed
```

If this key already exists, `run` skips that answer.

Prompt records are reused only if all expected task-condition pairs exist, context hashes match,
and every prompt contains the immutable RAG contract.

This logic makes long local-model runs recoverable, but adds substantial code unrelated to the
scientific idea.

## 14. Evaluation Metrics

### Reference-answer metrics

- `exact_match`: normalized answer equals normalized target exactly.
- `token_f1`: overlap between generated-answer tokens and target-answer tokens.
- `rouge_l`: overlap based on longest common token subsequence.

These metrics reward similarity to the short reference answer. They often penalize useful but
long personalized answers.

### Personalized utility metrics

The judge scores:

- hidden rubric aspects;
- expertise adaptation;
- tone/depth fit;
- actionability;
- profile-use precision;
- profile preservation;
- profile contradictions.

`utility` is normally the mean hidden-rubric score. If the judge omits rubric-aspect scores,
the script falls back to the mean of expertise adaptation, tone/depth fit, actionability, and
profile-use precision.

That fallback makes evaluation robust to malformed JSON, but means not every utility score has
exactly the same definition.

### Correctness metrics

The judge scores:

- correctness;
- completeness;
- answerability-aware abstention.

### Grounding and citation metrics

The judge decomposes answers into factual claims and labels each claim supported or unsupported.

- `supported_claim_rate`: supported claims / all claims.
- `unsupported_claim_rate`: unsupported claims / all claims.
- `citation_validity`: cited IDs that exist / all cited IDs.
- `citation_correctness`: judged citations that support their associated claim.
- `citation_completeness`: supported claims with at least one supporting citation.

`citation_validity` only proves that `[P2]` exists. It does not prove that `P2` supports the claim.

## 15. Why Judge Parsing Is Complicated

The judge was asked to return one JSON schema, but the local model returned many variants:

```text
scores
utility_scores
utility_rubric_scores
rubric_scores
claims
claim_decomposition
claims_decomposition
factual_claims
factual_claims_decomposition
```

Function `_score_holistic_record` normalizes these variants.

This is operationally useful but scientifically concerning. If a judge does not reliably follow
the output schema, its scores may also be unreliable. In the completed run, 15 utility records
used fallback scoring and three records omitted claim decomposition.

## 16. Pairwise Evaluation

For every non-baseline condition, optional pairwise evaluation compares it with:

- `no_profile`;
- `direct_profile_system`.

Each comparison is judged twice:

```text
A = candidate, B = baseline
A = baseline, B = candidate
```

The second result is inverted. If the two judgments disagree, the comparison is marked
order-sensitive.

This was skipped in the completed local run because only the answer model was available as judge.

## 17. Statistical Reporting

Raw condition means can be misleading because tasks differ.

The important statistic is the **paired delta**:

```text
score(condition on task X) - score(baseline on task X)
```

The script averages those within-task differences.

Bootstrap confidence intervals repeatedly resample the task-level differences and calculate
their mean. The 2.5th and 97.5th percentiles form the reported 95% interval.

If the interval crosses zero, the observed direction is uncertain for this sample.

## 18. Artifact Meanings

| Artifact | One row represents |
|---|---|
| `tasks.jsonl` | one normalized target turn |
| `personas.reviewed.jsonl` | one canonical persona per conversation |
| `rubrics.reviewed.jsonl` | one hidden rubric and optional conflict belief per task |
| `prompts.jsonl` | one task-condition prompt |
| `generations.jsonl` | one generated answer |
| `automated_scores.jsonl` | one holistic or pairwise evaluation |
| `human_review_packet.csv` | one anonymized answer for human review |
| `summary.csv` | condition-level mean metrics |
| `summary.json` | all means, paired deltas, intervals, and strata |
| `report.md` | short human-readable aggregate report |

## 19. What the Tests Actually Prove

The tests verify:

- sampling is deterministic and respects the conversation cap;
- MTRAG field names are normalized correctly;
- the immutable RAG contract is appended;
- citations are parsed;
- malformed/fenced judge JSON is parsed;
- multiple judge-output schemas are normalized;
- rubric score direction is consistent;
- mismatched personas satisfy constraints;
- prompt and generation resume behavior works;
- a three-task stub experiment creates exactly 27 condition outputs.

The tests do **not** prove:

- personas are realistic;
- rubrics measure true usefulness;
- the local model is factually correct;
- the judge scores are unbiased;
- the experiment answers the research question conclusively.

## 20. How to Read the Completed Results

The clearest findings are:

1. Profile prompt construction changes answers substantially, especially answer length.
2. No matched-profile method showed a clear utility improvement over `no_profile`.
3. The mismatched profile clearly reduced utility and profile preservation, validating the
   negative control.
4. Profile-conditioned answers had lower token-F1 because they were much longer than reference
   answers.
5. `direct_profile_user` was the least disruptive profile method.
6. `persona_refined_generated` had the strongest utility direction, but its confidence interval
   crossed zero.
7. Grounding and correctness differences remain uncertain.

The completed run is exploratory because:

- personas and rubrics were auto-approved;
- the answer model also acted as judge;
- pairwise evaluation was skipped;
- human ratings are pending;
- conflict results cover fewer tasks;
- some answerability strata contain only one task.

## 21. Recommended Classroom Version

For teaching, do not begin with all nine conditions.

Use:

- 10 hand-selected answerable tasks;
- one hand-written persona;
- one hand-written three-aspect rubric;
- three conditions:
  - `no_profile`;
  - `direct_profile_system`;
  - `direct_profile_user`;
- one answer model;
- blinded human pairwise comparison;
- four outputs:
  - answer length;
  - token-F1;
  - citation presence;
  - human preference.

The classroom research question becomes:

> When all evidence is fixed, does placing the same profile in the system prompt versus the user
> message change answer usefulness or correctness?

Only after students understand that comparison should generated, mismatched, conflict, memory,
graph, automated-judge, resume, and bootstrap components be introduced.

## 22. Recommended Production Refactor

The current code should eventually be split into:

```text
profile_experiment/
    schemas.py       # task, persona, prompt, generation, and score records
    backends.py      # vLLM and stub clients
    preparation.py   # sampling, personas, rubrics, and controls
    conditions.py    # nine profile-conditioning adapters
    generation.py    # prompt building, execution, and resume logic
    evaluation.py    # objective, judge, and human evaluation
    reporting.py     # aggregation and bootstrap intervals
    cli.py           # argparse commands only
```

That refactor would not change the experiment. It would make each concept independently
teachable, testable, and reviewable.
