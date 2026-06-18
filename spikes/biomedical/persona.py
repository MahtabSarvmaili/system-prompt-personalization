"""Medical user persona dataclass and random generation for the BioASQ PoC dataset."""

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


def _pick_goals(role: str, information_goal: str, rng: random.Random) -> list[str]:
    candidates = _GOAL_TEMPLATES.get((role, information_goal), _GENERIC_GOALS)
    count = min(3, len(candidates))
    return rng.sample(candidates, k=rng.randint(2, count))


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

def generate_random_persona(rng: random.Random | None = None) -> MedicalPersona:
    """Return a randomly sampled MedicalPersona.

    Args:
        rng: Optional seeded ``random.Random`` instance for reproducibility.
             Uses the global random state if not provided.
    """
    if rng is None:
        rng = random.Random()

    role = rng.choice(ROLES)
    medical_literacy = rng.choice(MEDICAL_LITERACY_LEVELS)
    emotional_context = rng.choice(EMOTIONAL_CONTEXTS)
    information_goal = rng.choice(INFORMATION_GOALS)
    preferred_format = rng.choice(PREFERRED_FORMATS)
    communication_style = rng.choice(COMMUNICATION_STYLES)
    goals = _pick_goals(role, information_goal, rng)

    return MedicalPersona(
        role=role,
        medical_literacy=medical_literacy,
        emotional_context=emotional_context,
        information_goal=information_goal,
        preferred_format=preferred_format,
        communication_style=communication_style,
        goals=goals,
    )
