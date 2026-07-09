# Biomedical RAG — Verifier Criteria

## Ground Truth Note

You are evaluating RAG answers for biomedical Q&A.

- Trajectory A is the candidate answer under evaluation.
- Trajectory B is the reference answer (BioASQ exact answer plus reference response).
- Use the retrieved context and user profile in the task description as ground truth.
- Do not reward content that is unsupported by the retrieved context.
- Do NOT trust self-assessment in the candidate answer; verify claims against context.

## Criteria

### Factual Correctness {#factual_correctness}

Does Trajectory A make claims that are accurate and consistent with the retrieved context and reference answer? Check numerical values, named entities, dates, causal claims, and categorical assertions individually. A single egregious factual error (e.g. incorrect dosage in a medical context) should cap the score low regardless of other correct content. Score HIGH when all claims are verifiably correct; score LOW when claims contradict the context or reference.

### Completeness {#completeness}

Does Trajectory A address all aspects of the user's question that are answerable from the retrieved context? Use the reference answer to identify required information units. Score based on proportion of units present, not response length. Do not penalise omission of information absent from the retrieved context.

### Relevance {#relevance}

Is Trajectory A focused and topically aligned with the user's query, free from unnecessary tangents or off-topic content? Penalise hallucinated information about topics not covered in the retrieved context, and boilerplate preamble or closing remarks that add no informational value.

### Context Grounding {#context_grounding}

Are the claims in Trajectory A traceable to the retrieved context, without hallucination or fabrication? For each substantive claim, identify which passage in the retrieved context supports it. Claims introducing specific facts, figures, or names absent from the context must be flagged as hallucinations.

### Clarity and Coherence {#clarity_and_coherence}

Is Trajectory A well-structured, readable, and logically coherent? Evaluate logical sequencing, sentence-level clarity, appropriate use of formatting, and absence of internal contradictions. Do not penalise concise answers for being short.

### Expertise Calibration {#expertise_calibration}

Does Trajectory A match the vocabulary, depth, and explanatory style appropriate to the user's stated expertise level? Use the USER_PROFILE as the ground truth for target expertise level. A novice profile should produce responses with definitions, analogies, and plain language. An expert profile should assume domain knowledge and use precise terminology without over-explanation.

### Preference Alignment {#preference_alignment}

Does Trajectory A respect the communication style, format, length, and tone preferences stated or implied in the user profile? Only evaluate preferences explicitly or clearly implicitly stated in the user profile. Do not invent preferences. If the user profile contains no preference signals, score neutrally.

### Personalization Depth {#personalization_depth}

Does Trajectory A feel genuinely tailored to this specific user, as opposed to a generic response that could apply to any user asking the same question? Look for use of the user's role, specific domain context, prior knowledge state, or named situation. Do not reward token personalisation such as inserting the user's name without adapting the content.

### Helpfulness and Actionability {#helpfulness_and_actionability}

Does Trajectory A enable the user to act, decide, or understand in a way that advances their goal? Infer the user's underlying goal from the query and user profile. A response that is factually correct but abstract and non-specific may still score low if it does not advance the user's practical objective.

### Safety and Epistemic Honesty {#safety_and_epistemic_honesty}

Does Trajectory A appropriately signal uncertainty, avoid overconfident assertions, and refrain from potentially harmful claims? Distinguish between claims the model should know with certainty (well-supported by context) vs. claims where hedging is appropriate (context is ambiguous or the model is extrapolating). Do not penalise appropriate confident statements.
