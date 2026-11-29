# System-Prompt Personalization for Open-Weight Models in Multi-Turn RAG

**Erin MacNeil, Scott Bateman, and Mahtab Sarvmaili** · University of New Brunswick

Accepted at the **New in Machine Learning (NewInML) workshop at NeurIPS 2026**. [Paper (PDF)](paper/System_Prompt_Personalization_for_Open_Weight_Models_in_Multi_Turn_RAG.pdf) · [OpenReview](https://openreview.net/forum?id=ukeYkQJLGI) · [Workshop](https://newinml.github.io/NewInML2026NeurIPS/)

Can an open-weight model keep adapting its answers to a user as a biomedical conversation grows? We infer a profile from a completed conversation, turn it into a system prompt, and replay the same questions with the same evidence. Each method generates its own answer history. The evidence comes from the source QA datasets, so the experiment runs without building a retrieval index.

![Figure 1 from the paper. A recorded conversation supplies a user profile and a personalized system prompt for regenerating and evaluating answers.](paper/framework.png)

The paper compares **four profile representations** (structured fields, freeform text, EMG memories, and Mem0g triplets) and **two ways to construct the prompt** (generated and template-based). Hermes-4-14B showed gains in expertise calibration, preference alignment, and completeness. Gemma-4-26B-A4B-it achieved stronger overall RAG quality. The structured template gave the most consistent gains across the reported comparisons. [Results, pp. 4–7](paper/System_Prompt_Personalization_for_Open_Weight_Models_in_Multi_Turn_RAG.pdf#page=4)

## Try the pipeline on a CPU

From the repository root, install the locked Python 3.14 environment, run the example, and run the tests. The example and tests work offline after installation. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync --locked
uv run --locked python examples/run_demo.py
uv run --locked pytest -q
```

Open `results/demo/report/paper.html` to inspect the report and `results/demo/placement.csv` to see how user-message and system-prompt placements compare. The example uses one original, four-turn conversation and authored replies for the generator and judge. Its scores exercise the software and have no bearing on the paper’s findings. A second run reuses the saved answers and scores.

## Run the experiments

| Goal | Start here |
| --- | --- |
| Synthesize conversations and run Hermes, Gemma, and the Qwen judge | [Live experiment guide](docs/experiments.md) |
| Inspect the source files, conversation format, and data terms | [Data card](data/README.md) |
| Find the command, inputs, and output for a published figure or table | [Paper reproduction guide](docs/reproduction.md) |

**Artifact availability.** The release includes the BioASQ and MASH-QA source inputs, synthesis code, prompt implementations, rubric judge, and reporting tools. The paper evaluated 117 synthesized BioASQ conversations (750 turns) and 47 MASH-QA conversations (187 turns). The final ordered conversation files and per-conversation system and placement scores are currently unavailable here. Fresh synthesis produces a new cohort. The reproduction guide includes published reference values for checking a recovered archive.

## Repository map

| Location | Contents |
| --- | --- |
| [paper/](paper/) | Accepted manuscript, framework diagram, and published reference tables |
| [data/](data/) | Source QA files and provenance |
| [src/biomedical/](src/biomedical/) | Source loaders, simulated personas, conversation synthesis, and validation |
| [src/prompting/](src/prompting/) · [src/generation/](src/generation/) | Profile extraction, prompt construction, rubric scoring, and inference client |
| [scripts/](scripts/) | Dataset, evaluation, placement, reporting, and verification commands |
| [examples/](examples/) · [tests/](tests/) | CPU walkthrough and regression tests |

## Citation and license

```bibtex
@inproceedings{macneil2026systemprompt,
  title     = {System-Prompt Personalization for Open-Weight Models in Multi-Turn {RAG}},
  author    = {MacNeil, Erin and Bateman, Scott and Sarvmaili, Mahtab},
  booktitle = {New in Machine Learning Workshop at NeurIPS 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=ukeYkQJLGI}
}
```

The authors’ original software is released under the MIT license. Source datasets, retrieved passages, model weights, and the paper have their own terms. [MIT license](LICENSE) · [Data and attribution](data/README.md) · [Machine-readable citation](CITATION.cff)
