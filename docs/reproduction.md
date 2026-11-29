# Rebuild and check the paper results

The accepted PDF is the reference for the published values. The repository includes source QA files and analysis code. The original ordered conversation JSONL, cohort membership, per-conversation scores for both models, and paired Hermes placement results are outstanding. The commands below describe replay once those files are available. For a working example today, run the CPU walkthrough or generate a fresh cohort. [Paper](../paper/System_Prompt_Personalization_for_Open_Weight_Models_in_Multi_Turn_RAG.pdf) · [CPU walkthrough](../README.md#try-the-pipeline-on-a-cpu) · [Fresh experiment](experiments.md)

## Paper-to-output index

Paths below are relative to the report output. `MODEL` is the model identifier after the publisher prefix, for example `Hermes-4-14B`. A paper-style report can be generated for a fresh run too. Comparing the printed values requires the historical cohorts and scores.

| Published result | Input and aggregation | Generated artifact |
| --- | --- | --- |
| Figure 1 · method | Diagram supplied in the accepted paper | [Framework image](../paper/framework.png) |
| Figures 2–3 · personalization and RAG quality | BioASQ, exactly 4, 6, and 8 evaluated turns (17, 22, and 18 conversations per model). Average over turns within a conversation, then over conversations. | `figures/paper/rq1_scores_by_length_MODEL.png`, `rq2_scores_by_length_MODEL.png` in the same directory |
| Table 1 · change with turn index | Both models, same 37 BioASQ conversations with at least eight retained turns. Use turns 1–8, static + StrucT, FreeG, MemT, and mean ± SEM. | `tables/paper/rq3_spotlight_scores_by_turn_combined.csv` and `.tex` · [Published cells](../paper/table1.csv) |
| Table 2 · user vs. system placement | Separate Hermes cohort of 26, 16, 15, and 14 conversations at 4, 6, 7, and 8 turns. Count user wins, system wins, and ties across the three featured methods. Absolute score differences below 0.001 tie. | `--compare-wins --paper-table` CSV · [Published cells](../paper/table2.csv) |
| Tables 4–8, 10 · dataset and token summaries | Join evaluation IDs to the original conversations to recover evidence text and assigned persona. Token counts use the fixed cl100k_base encoding. | `tables/paper/dataset_composition.csv`, `dataset_lengths.csv`, `dataset_personas.csv`, `dataset_method_tokens.csv`, and `mashqa_*.csv` |
| Tables 11–14 · detailed placement | Hermes paired system and user evaluations, one original length cohort per invocation. | `--compare-wins --tex-output FILE` |
| Figures 4–11 · BioASQ distributions and deltas | Both generation models, eight personalized methods and the static baseline, stratified where indicated. | `figures/paper/dimension_score_distributions_*turn_MODEL.png`, `rq2_delta_heatmap_all_methods_MODEL.png` |
| Figures 12–13 · MASH-QA | 47 conversations, both generation models, all published methods. | `figures/paper/mashqa_dimension_score_distributions_MODEL.png` |
| Tables 15–18 · per-turn appendix | Same long BioASQ cohort as Table 1 with all eight personalized methods and static. | `tables/paper/rq3_all_methods_dimension_scores_by_turn.tex` |

The Figure 2 caption, cohort table, and reporting code specify 4/6/8 turns. Section 3.1 also contains a 2/4/8 reference. Use the caption and the emitted cohort IDs for the figure. The report selects representative methods from RQ1 scores. Inspect `tables/paper/spotlight_selection.csv` when checking StrucT, FreeG, and MemT. The auxiliary `misleading_static` diagnostic is excluded from paper-method selection.

## Replay archived scores

Use the following layout, or substitute paths to equivalent files. Preserve original conversation indices and IDs. The example directory names are conventions for these commands.

```text
archive/
  conversations.jsonl           original ordered source records, including context
  system/
    evaluations/                per-conversation rubric JSON for Hermes and Gemma
  placement/
    evaluations/                paired user-placement rubric JSON for Hermes
  placement-indices.txt         comma-separated indices for the Table 2 cohort
```

For an archive with separate source files, combine their records for the report’s evidence lookup. Keep the original ordered input per run for any subsequent generation or judging. Store a SHA-256 inventory with the archive and record the experiment commit, model revisions, served names and settings, retained IDs, and trimming. Where available, include the generation caches so others can also repeat judging.

```bash
uv sync --locked
uv run --locked python scripts/biomedical_persona_eval_analysis.py \
  --results-dir archive/system/evaluations --dataset-source archive/conversations.jsonl \
  --paper-only --output-dir results/recovered

uv run --locked python scripts/biomedical_user_placement_eval.py \
  --source-run-dir archive/system --run-dir archive/placement \
  --model NousResearch/Hermes-4-14B --judge-model Qwen/Qwen3.6-35B-A3B \
  --conversation-indices "$(cat archive/placement-indices.txt)" --compare-wins \
  --paper-table results/recovered/table2.csv

uv run --locked python scripts/verify_paper_results.py \
  --report-dir results/recovered --placement-csv results/recovered/table2.csv
```

The verifier checks the BioASQ and MASH-QA conversation and turn totals, exact-length figure counts, and the Table 1 means and SEMs at the printed precision. Supplying the placement CSV also checks every Table 2 count. The two reference CSVs were transcribed from pages 6–7 of the paper and contain published aggregates. They cannot substitute for per-conversation scores. Review the report’s cohort ID inventory against the recovered run manifest to establish record identity as well as numerical agreement.
