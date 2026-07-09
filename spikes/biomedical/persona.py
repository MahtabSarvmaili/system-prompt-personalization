"""Medical user persona dataclass and random generation for biomedical datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Option sets
# ---------------------------------------------------------------------------

ROLES = [
    "patient",
    "caregiver",
    "general_practitioner",
    "specialist",
    "nurse",
    "pharmacist",
    "medical_student",
    "researcher",
]

MEDICAL_LITERACY_LEVELS = [
    "lay",
    "informed_layperson",
    "clinician",
    "researcher",
]

EMOTIONAL_CONTEXTS = [
    "anxious",
    "curious",
    "detached",
    "pragmatic",
]

INFORMATION_GOALS = [
    "understand_diagnosis",
    "evaluate_treatment",
    "prepare_for_appointment",
    "literature_review",
    "clinical_decision",
]

PREFERRED_FORMATS = [
    "brief_summary",
    "detailed_explanation",
    "technical_with_citations",
    "plain_language",
]

COMMUNICATION_STYLES = [
    "direct",
    "conversational",
    "formal",
]

# Maps (role, information_goal) to a list of natural-language goal strings.
# Two or three are selected; if a combination is missing, generic fallbacks apply.
_GOAL_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("patient", "understand_diagnosis"): [
        "understand what my diagnosis means in plain terms",
        "know which symptoms I should watch for",
        "feel confident asking my doctor follow-up questions",
    ],
    ("patient", "evaluate_treatment"): [
        "weigh the benefits and side effects of different treatment options",
        "understand what to expect during and after treatment",
        "make an informed decision together with my doctor",
    ],
    ("patient", "prepare_for_appointment"): [
        "arrive at my appointment with the right questions ready",
        "understand basic terminology so I can follow the conversation",
        "know which test results or records to bring",
    ],
    ("caregiver", "understand_diagnosis"): [
        "help the person I care for understand their condition",
        "know which warning signs require urgent attention",
        "communicate effectively with the healthcare team",
    ],
    ("caregiver", "evaluate_treatment"): [
        "evaluate whether the proposed treatment is appropriate for my family member",
        "understand the day-to-day caregiving demands of different options",
        "know when to seek a second opinion",
    ],
    ("caregiver", "prepare_for_appointment"): [
        "prepare a clear summary of the patient's recent symptoms",
        "have a list of questions ready for the specialist",
        "understand how to track and report progress between visits",
    ],
    ("general_practitioner", "clinical_decision"): [
        "select the most evidence-based first-line treatment",
        "know when to refer to a specialist",
        "communicate the diagnosis and plan clearly to the patient",
    ],
    ("general_practitioner", "evaluate_treatment"): [
        "review the current evidence on treatment efficacy",
        "assess drug interactions for this patient's medication list",
        "decide whether watchful waiting is appropriate",
    ],
    ("specialist", "clinical_decision"): [
        "determine the optimal management strategy for this presentation",
        "integrate the latest guidelines into my practice",
        "document a clear rationale for the chosen intervention",
    ],
    ("specialist", "literature_review"): [
        "stay current with recent trial results in my subspecialty",
        "identify gaps in the evidence that affect clinical practice",
        "critically appraise the methodology of key studies",
    ],
    ("nurse", "clinical_decision"): [
        "apply the correct protocol for this patient's condition",
        "recognise early signs of deterioration and escalate appropriately",
        "educate the patient on self-management after discharge",
    ],
    ("nurse", "evaluate_treatment"): [
        "understand the nursing implications of the prescribed treatment",
        "monitor for adverse effects and know when to alert the physician",
        "support patient adherence to the treatment plan",
    ],
    ("pharmacist", "evaluate_treatment"): [
        "verify that the prescribed regimen is appropriate for the indication",
        "identify potential drug-drug or drug-disease interactions",
        "counsel the patient on correct administration and storage",
    ],
    ("pharmacist", "clinical_decision"): [
        "recommend the most appropriate drug and dose for this patient profile",
        "assess whether a therapeutic substitution is clinically equivalent",
        "document a clear pharmacist note for the multidisciplinary team",
    ],
    ("medical_student", "understand_diagnosis"): [
        "build a solid conceptual understanding of the pathophysiology",
        "connect the clinical presentation to the underlying mechanism",
        "prepare for a case presentation or exam question on this topic",
    ],
    ("medical_student", "literature_review"): [
        "identify high-quality primary sources for a case study",
        "understand how to critically read a clinical trial",
        "relate published evidence to what I observed in the clinic",
    ],
    ("researcher", "literature_review"): [
        "map the current state of evidence on this research question",
        "identify methodological limitations in existing studies",
        "find gaps that could justify a new research proposal",
    ],
    ("researcher", "clinical_decision"): [
        "translate bench findings into clinically testable hypotheses",
        "understand how current guidelines were derived from the evidence base",
        "assess the translational relevance of animal or in-vitro data",
    ],
}

_GENERIC_GOALS: list[str] = [
    "get an accurate and reliable answer to my question",
    "understand the key facts relevant to my situation",
    "make a well-informed decision or recommendation",
]

# Allowed attribute combinations. Values outside these sets are repaired or regenerated.
_ROLE_LITERACY: dict[str, frozenset[str]] = {
    "patient": frozenset({"lay", "informed_layperson"}),
    "caregiver": frozenset({"lay", "informed_layperson"}),
    "general_practitioner": frozenset({"clinician"}),
    "specialist": frozenset({"clinician", "researcher"}),
    "nurse": frozenset({"clinician"}),
    "pharmacist": frozenset({"clinician"}),
    "medical_student": frozenset({"informed_layperson", "clinician"}),
    "researcher": frozenset({"researcher", "clinician"}),
}

_ROLE_INFORMATION_GOALS: dict[str, frozenset[str]] = {
    "patient": frozenset({"understand_diagnosis", "evaluate_treatment", "prepare_for_appointment"}),
    "caregiver": frozenset({"understand_diagnosis", "evaluate_treatment", "prepare_for_appointment"}),
    "general_practitioner": frozenset({"clinical_decision", "evaluate_treatment"}),
    "specialist": frozenset({"clinical_decision", "literature_review"}),
    "nurse": frozenset({"clinical_decision", "evaluate_treatment"}),
    "pharmacist": frozenset({"evaluate_treatment", "clinical_decision"}),
    "medical_student": frozenset({"understand_diagnosis", "literature_review"}),
    "researcher": frozenset({"literature_review", "clinical_decision"}),
}

_ROLE_EMOTIONAL: dict[str, frozenset[str]] = {
    "patient": frozenset({"anxious", "curious", "pragmatic"}),
    "caregiver": frozenset({"anxious", "pragmatic", "curious"}),
    "general_practitioner": frozenset({"pragmatic", "detached", "curious"}),
    "specialist": frozenset({"pragmatic", "detached", "curious"}),
    "nurse": frozenset({"pragmatic", "curious", "detached"}),
    "pharmacist": frozenset({"pragmatic", "detached", "curious"}),
    "medical_student": frozenset({"curious", "anxious", "pragmatic"}),
    "researcher": frozenset({"detached", "curious", "pragmatic"}),
}

_LITERACY_FORMAT: dict[str, frozenset[str]] = {
    "lay": frozenset({"plain_language", "brief_summary", "detailed_explanation"}),
    "informed_layperson": frozenset({"plain_language", "brief_summary", "detailed_explanation"}),
    "clinician": frozenset({"brief_summary", "detailed_explanation", "technical_with_citations"}),
    "researcher": frozenset({"detailed_explanation", "technical_with_citations"}),
}

DEFAULT_PERSONA_MAX_ATTEMPTS = 8

# Weighted role distribution for MASH-QA (WebMD consumer health audience).
_MASHQA_ROLE_WEIGHTS: list[tuple[str, float]] = [
    ("patient", 0.60),
    ("caregiver", 0.22),
    ("medical_student", 0.05),
    ("general_practitioner", 0.04),
    ("nurse", 0.03),
    ("pharmacist", 0.03),
    ("specialist", 0.02),
    ("researcher", 0.01),
]

_MASHQA_CONSUMER_ROLES = frozenset({"patient", "caregiver", "medical_student"})
_MASHQA_CONSUMER_FORMATS = frozenset({"plain_language", "brief_summary", "detailed_explanation"})
_MASHQA_CONSUMER_EMOTIONAL = frozenset({"anxious", "curious", "pragmatic"})

# First-person / appointment phrasing strongly implies a consumer WebMD user.
_CONSUMER_QUESTION_MARKERS = (
    "my doctor",
    "should i",
    "can i",
    "what should i",
    "how do i",
    "for me",
    "my child",
    "my parent",
    "my husband",
    "my wife",
    "my mom",
    "my dad",
    "my baby",
    "i was diagnosed",
    "i have been",
    "i've been",
    "i am worried",
    "i'm worried",
)


def _weighted_choice(
    rng: random.Random,
    weights: list[tuple[str, float]],
) -> str:
    labels, probs = zip(*weights)
    return rng.choices(labels, weights=probs, k=1)[0]


def _question_implies_consumer(question: str) -> bool:
    lower = question.lower()
    return any(marker in lower for marker in _CONSUMER_QUESTION_MARKERS)


def _pick_goals(role: str, information_goal: str, rng: random.Random) -> list[str]:
    candidates = _GOAL_TEMPLATES.get((role, information_goal), _GENERIC_GOALS)
    count = min(3, len(candidates))
    return rng.sample(candidates, k=rng.randint(2, count))


def _pick_allowed_value(
    current: str,
    allowed: frozenset[str],
    rng: random.Random,
) -> str:
    if current in allowed:
        return current
    return rng.choice(sorted(allowed))


def _pick_information_goal(role: str, rng: random.Random) -> str:
    allowed = _ROLE_INFORMATION_GOALS[role]
    templated = [goal for goal in allowed if (role, goal) in _GOAL_TEMPLATES]
    return rng.choice(templated or sorted(allowed))


def persona_coherence_issues(persona: MedicalPersona) -> list[str]:
    """Return human-readable issues for contradictory or weak persona combinations."""
    issues: list[str] = []

    allowed_literacy = _ROLE_LITERACY.get(persona.role, frozenset())
    if persona.medical_literacy not in allowed_literacy:
        issues.append(
            f"medical_literacy '{persona.medical_literacy}' is incompatible with role '{persona.role}'"
        )

    allowed_goals = _ROLE_INFORMATION_GOALS.get(persona.role, frozenset())
    if persona.information_goal not in allowed_goals:
        issues.append(
            f"information_goal '{persona.information_goal}' is incompatible with role '{persona.role}'"
        )

    allowed_emotional = _ROLE_EMOTIONAL.get(persona.role, frozenset())
    if persona.emotional_context not in allowed_emotional:
        issues.append(
            f"emotional_context '{persona.emotional_context}' is uncommon for role '{persona.role}'"
        )

    allowed_formats = _LITERACY_FORMAT.get(persona.medical_literacy, frozenset())
    if persona.preferred_format not in allowed_formats:
        issues.append(
            f"preferred_format '{persona.preferred_format}' is incompatible with "
            f"medical_literacy '{persona.medical_literacy}'"
        )

    if (persona.role, persona.information_goal) not in _GOAL_TEMPLATES:
        issues.append(
            f"no role-specific goals defined for ({persona.role}, {persona.information_goal})"
        )

    return issues


def repair_persona(persona: MedicalPersona, rng: random.Random) -> MedicalPersona:
    """Adjust incompatible persona fields while preserving the role when possible."""
    role = persona.role
    medical_literacy = _pick_allowed_value(
        persona.medical_literacy,
        _ROLE_LITERACY[role],
        rng,
    )
    information_goal = persona.information_goal
    if information_goal not in _ROLE_INFORMATION_GOALS[role]:
        information_goal = _pick_information_goal(role, rng)
    elif (role, information_goal) not in _GOAL_TEMPLATES:
        templated = [
            goal for goal in _ROLE_INFORMATION_GOALS[role]
            if (role, goal) in _GOAL_TEMPLATES
        ]
        if templated:
            information_goal = rng.choice(templated)

    emotional_context = _pick_allowed_value(
        persona.emotional_context,
        _ROLE_EMOTIONAL[role],
        rng,
    )
    preferred_format = _pick_allowed_value(
        persona.preferred_format,
        _LITERACY_FORMAT[medical_literacy],
        rng,
    )
    goals = _pick_goals(role, information_goal, rng)

    return MedicalPersona(
        role=role,
        medical_literacy=medical_literacy,
        emotional_context=emotional_context,
        information_goal=information_goal,
        preferred_format=preferred_format,
        communication_style=persona.communication_style,
        goals=goals,
    )


def _sample_random_persona(
    rng: random.Random,
    *,
    dataset: str = "bioasq",
    question: str | None = None,
) -> MedicalPersona:
    """Sample a persona that is coherent by construction.

    Each dependent field is drawn from the allowed set for the already-chosen
    upstream field, so the result always satisfies every rule in
    ``persona_coherence_issues`` without any subsequent repair step.

    When ``dataset`` is ``"mashqa"``, roles are drawn from a consumer-weighted
    distribution and formats/emotional context favour lay WebMD-style users.
    """
    if dataset == "mashqa":
        return _sample_mashqa_persona(rng, question=question)

    role = rng.choice(ROLES)
    medical_literacy = rng.choice(sorted(_ROLE_LITERACY[role]))
    information_goal = _pick_information_goal(role, rng)
    emotional_context = rng.choice(sorted(_ROLE_EMOTIONAL[role]))
    preferred_format = rng.choice(sorted(_LITERACY_FORMAT[medical_literacy]))
    return MedicalPersona(
        role=role,
        medical_literacy=medical_literacy,
        emotional_context=emotional_context,
        information_goal=information_goal,
        preferred_format=preferred_format,
        communication_style=rng.choice(COMMUNICATION_STYLES),
        goals=_pick_goals(role, information_goal, rng),
    )


def _sample_mashqa_persona(
    rng: random.Random,
    *,
    question: str | None = None,
) -> MedicalPersona:
    """Sample a persona aligned with typical WebMD / MASH-QA users."""
    if question and _question_implies_consumer(question):
        role = rng.choices(
            ["patient", "caregiver"],
            weights=[0.72, 0.28],
            k=1,
        )[0]
    else:
        role = _weighted_choice(rng, _MASHQA_ROLE_WEIGHTS)

    medical_literacy = rng.choice(sorted(_ROLE_LITERACY[role]))
    if role in _MASHQA_CONSUMER_ROLES:
        # Lay users dominate WebMD; occasional informed layperson.
        medical_literacy = rng.choices(
            ["lay", "informed_layperson"],
            weights=[0.70, 0.30],
            k=1,
        )[0]

    information_goal = _pick_information_goal(role, rng)
    if role in _MASHQA_CONSUMER_ROLES:
        information_goal = rng.choice(
            ["understand_diagnosis", "evaluate_treatment", "prepare_for_appointment"]
        )

    if role in _MASHQA_CONSUMER_ROLES:
        emotional_context = rng.choice(sorted(_MASHQA_CONSUMER_EMOTIONAL))
        preferred_format = rng.choices(
            sorted(_MASHQA_CONSUMER_FORMATS),
            weights=[0.45, 0.35, 0.20],
            k=1,
        )[0]
        communication_style = rng.choices(
            COMMUNICATION_STYLES,
            weights=[0.45, 0.45, 0.10],
            k=1,
        )[0]
    else:
        emotional_context = rng.choice(sorted(_ROLE_EMOTIONAL[role]))
        preferred_format = rng.choice(sorted(_LITERACY_FORMAT[medical_literacy]))
        communication_style = rng.choice(COMMUNICATION_STYLES)

    return MedicalPersona(
        role=role,
        medical_literacy=medical_literacy,
        emotional_context=emotional_context,
        information_goal=information_goal,
        preferred_format=preferred_format,
        communication_style=communication_style,
        goals=_pick_goals(role, information_goal, rng),
    )


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class MedicalPersona:
    """A synthetic medical user persona used to seed conversation generation."""

    role: str
    medical_literacy: str
    emotional_context: str
    information_goal: str
    preferred_format: str
    communication_style: str
    goals: list[str] = field(default_factory=list)

    # A short human-readable slug for use in IDs and logs.
    @property
    def slug(self) -> str:
        return f"{self.role}_{self.medical_literacy}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "medical_literacy": self.medical_literacy,
            "emotional_context": self.emotional_context,
            "information_goal": self.information_goal,
            "preferred_format": self.preferred_format,
            "communication_style": self.communication_style,
            "goals": self.goals,
        }

    def system_prompt(self) -> str:
        """Return a persona-appropriate system prompt for use during answer generation."""
        depth_map = {
            "lay": "Use plain language, avoid jargon, and give simple analogies where helpful.",
            "informed_layperson": (
                "Use accessible language but you may introduce basic medical terms "
                "with brief explanations."
            ),
            "clinician": (
                "Use precise clinical terminology. The user has medical training "
                "and does not need lay explanations."
            ),
            "researcher": (
                "Use technical and scientific language. The user is familiar with "
                "primary literature and statistical concepts."
            ),
        }
        format_map = {
            "brief_summary": "Keep the answer concise — a short paragraph or a few bullet points.",
            "detailed_explanation": "Provide a thorough explanation with relevant background.",
            "technical_with_citations": (
                "Provide a detailed technical answer and reference the provided context passages."
            ),
            "plain_language": "Write in plain, everyday language suitable for a general audience.",
        }
        tone_map = {
            "direct": "Be direct and to the point.",
            "conversational": "Use a warm, conversational tone.",
            "formal": "Maintain a formal, professional tone.",
        }

        return (
            "You are a knowledgeable medical assistant. "
            f"{depth_map.get(self.medical_literacy, '')} "
            f"{format_map.get(self.preferred_format, '')} "
            f"{tone_map.get(self.communication_style, '')}"
        ).strip()


# ---------------------------------------------------------------------------
# Random generation
# ---------------------------------------------------------------------------

def generate_random_persona(
    rng: random.Random | None = None,
    *,
    dataset: str = "bioasq",
) -> MedicalPersona:
    """Return a randomly sampled, rule-coherent MedicalPersona.

    Equivalent to a single call of ``generate_persona`` without a question or
    generator. Prefer ``generate_persona`` when a question-fit LLM check is
    also desired.
    """
    if rng is None:
        rng = random.Random()
    return _sample_random_persona(rng, dataset=dataset)


def generate_persona(
    rng: random.Random | None = None,
    *,
    question: str | None = None,
    dataset: str = "bioasq",
    generator: Any | None = None,
    validator: Any | None = None,
    max_attempts: int = DEFAULT_PERSONA_MAX_ATTEMPTS,
) -> tuple[MedicalPersona, dict[str, Any]]:
    """Generate a coherent persona, resampling when the question-fit check fails.

    Every candidate produced by ``_sample_random_persona`` is coherent by
    construction (all rule-based constraints are satisfied), so no repair step
    is needed. When ``question`` and a validator are provided, an LLM
    question-fit check is also run and the candidate is resampled if the
    persona would not naturally ask that question.

    Args:
        rng: Random source for sampling.
        question: Optional source question used for contextual fit validation.
        dataset: ``"bioasq"`` (default) or ``"mashqa"`` — controls persona sampling.
        generator: Deprecated alias for ``validator``.
        validator: Optional LLM used for contextual fit validation.
        max_attempts: Maximum resample cycles before returning the last
            candidate regardless of question-fit result.

    Returns:
        A tuple of ``(persona, validation_metadata)``.
    """
    if rng is None:
        rng = random.Random()

    validation_generator = validator if validator is not None else generator

    try:
        from spikes.biomedical.validate import validate_persona_question_fit
    except ModuleNotFoundError:
        from validate import validate_persona_question_fit

    last_candidate: MedicalPersona | None = None
    question_fit_passed = True
    question_fit_reason = ""

    for attempt in range(1, max_attempts + 1):
        candidate = _sample_random_persona(rng, dataset=dataset, question=question)
        last_candidate = candidate

        if question and validation_generator is not None:
            question_fit_passed, question_fit_reason = validate_persona_question_fit(
                candidate,
                question,
                validation_generator,
                dataset=dataset,
            )
            if not question_fit_passed:
                continue

        return candidate, {
            "attempts": attempt,
            "repaired": False,
            "initial_issues": [],
            "final_issues": [],
            "question_fit_flagged": False,
            "question_fit_reason": question_fit_reason or "not checked",
        }

    assert last_candidate is not None
    return last_candidate, {
        "attempts": max_attempts,
        "repaired": False,
        "initial_issues": [],
        "final_issues": [],
        "question_fit_flagged": bool(
            question and validation_generator is not None and not question_fit_passed
        ),
        "question_fit_reason": question_fit_reason or "not checked",
    }
