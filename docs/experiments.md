# Run a fresh experiment

Run the Bash commands from the repository root. Python 3.14 and `uv sync --locked` install the client, analysis libraries, and test dependencies. Model inference runs on separate OpenAI-compatible chat servers. The CPU walkthrough exercises the same evaluation and reporting commands with fixture replies. [CPU walkthrough](../README.md#try-the-pipeline-on-a-cpu)

## 1. Prepare the models and source data

| Role | Served model ID used in these commands | Paper context (tokens) | Temperature |
| --- | --- | ---: | ---: |
| Synthesize questions and reference answers | `NousResearch/Hermes-4-14B` | 50,000 | 0.6 |
| Validate synthesis | `Qwen/Qwen3.5-4B` | 262,144 | 0.7 |
| Generate experimental answers | `NousResearch/Hermes-4-14B` or `google/gemma-4-26B-A4B-it` | 50,000 or 100,000 | 0 |
| Judge answers | `Qwen/Qwen3.6-35B-A3B` | 100,000 | 0 |

Appendix A reports a GeForce RTX 4090 and thinking disabled. The final model revisions, quantization, serving software versions, run times, and launch commands are unverified. The commands below illustrate vLLM serving on hardware with sufficient memory for the chosen weights and context. Server installation and model access are separate from the client lockfile. If a server rejects the thinking flag, the client retries using the server default. Configure that default to disable thinking for the paper settings. [Paper, Appendix A](../paper/System_Prompt_Personalization_for_Open_Weight_Models_in_Multi_Turn_RAG.pdf#page=13) · [vLLM serving guide](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/)

```bash
export HERMES=NousResearch/Hermes-4-14B GEMMA=google/gemma-4-26B-A4B-it
export VALIDATOR=Qwen/Qwen3.5-4B JUDGE=Qwen/Qwen3.6-35B-A3B
export GEN_URL=http://127.0.0.1:8080 VALID_URL=http://127.0.0.1:8000
export JUDGE_URL=http://127.0.0.1:8080
```

For synthesis, serve Hermes and the validator concurrently. Run each line in its own server terminal with the variables above, or point the URLs at existing endpoints. The client appends `/v1/chat/completions` to each base URL.

```bash
vllm serve "$HERMES" --host 127.0.0.1 --port 8080 --max-model-len 50000
vllm serve "$VALIDATOR" --host 127.0.0.1 --port 8000 --max-model-len 262144
```

Check the model IDs returned by `curl -fsS "$GEN_URL/v1/models"` and `curl -fsS "$VALID_URL/v1/models"`. Keep the IDs, model revisions, quantization, server version and launch arguments with your run. Obtain the weights and applicable terms from the model publishers. [Hermes](https://huggingface.co/NousResearch/Hermes-4-14B) · [Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it) · [Validator](https://huggingface.co/Qwen/Qwen3.5-4B) · [Judge](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

The repository includes the six BioASQ 10B golden files and MASH-QA test input. For BioASQ, set `NCBI_EMAIL` to your contact address for abstract retrieval. `NCBI_API_KEY` is optional. MASH-QA uses its local article text. [Input files and attribution](../data/README.md)

## 2. Synthesize conversations

Start with one MASH-QA conversation. The shell function also works for larger builds.

```bash
synthesize() {
  uv run --locked python scripts/build_dataset.py \
    --dataset "$1" --num-conversations "$2" --output "$3" --seed 42 \
    --model "$HERMES" --base-url "$GEN_URL" --temperature 0.6 \
    --validation-model "$VALIDATOR" --validation-base-url "$VALID_URL" \
    --validation-temperature 0.7
}
synthesize mashqa 1 data/generated/first.jsonl
```

Inspect `data/generated/first.summary.json` for the count and quality flags. A completed build writes one JSONL row per conversation. Repeating an interrupted build with the same arguments resumes from its checkpoint. Repeating a **completed** build at the same path starts a fresh synthesis. Use a new path for a new cohort.

## 3. Generate and judge one conversation

The evaluator extracts four profile representations, constructs eight personalized prompts, and generates a response to each turn. It also runs the generic static prompt and an auxiliary misleading-prompt control. The paper reports the static and eight personalized conditions. In the separate placement experiment, the cached personalization text is prepended to each user message under the generic system prompt.

```bash
evaluate() {
  local data_file="$1" run_dir="$2" model_id="$3"
  shift 3
  uv run --locked python scripts/biomedical_persona_eval.py \
    --input "$data_file" --run-dir "$run_dir" --model "$model_id" \
    --base-url "$GEN_URL" --judge-model "$JUDGE" --judge-base-url "$JUDGE_URL" "$@"
}
evaluate data/generated/first.jsonl results/first "$HERMES" --generate-only
```

Once answers are cached, serve the judge at `JUDGE_URL`. For the single evaluation server used here, replace the generator process with the following server, then run the scoring command in the client terminal.

```bash
vllm serve "$JUDGE" --host 127.0.0.1 --port 8080 --max-model-len 100000
```

```bash
evaluate data/generated/first.jsonl results/first "$HERMES" --evaluate-only
```

Open the JSON under `results/first/evaluations/`. Each evaluated turn has a candidate answer, per-dimension scores, and judge evidence. A typical full-method turn has ten candidates. Nine dimensions contribute to the weighted composite. A safety score below 0.5 caps the composite at that value. The judge uses the simulated persona for the personalization criteria. [Rubric and aggregation implementation](../src/prompting/rubric_judge.py)

## 4. Run both models and both datasets

These counts target the paper’s cohort sizes for a **fresh** experiment. Sampling, filtering, model revisions, and context trimming can change the selected records and scores. The seed controls Python sampling and persona selection. Record the actual number of rows and the evaluated turn counts.

```bash
# With Hermes and its validator serving again
synthesize bioasq 117 data/generated/bioasq.jsonl
synthesize mashqa 47 data/generated/mashqa.jsonl

# With Hermes on GEN_URL
for dataset in bioasq mashqa; do
  evaluate "data/generated/$dataset.jsonl" "results/$dataset" "$HERMES" \
    --all-conversations --generate-only
done
```

Serve Gemma on the generation endpoint (`vllm serve "$GEMMA" --host 127.0.0.1 --port 8080 --max-model-len 100000`). Match the Hermes conversations and their retained histories for the second model. Keep the same selection arguments when judging the Gemma cache.

```bash
for dataset in bioasq mashqa; do
  evaluate "data/generated/$dataset.jsonl" "results/$dataset" "$GEMMA" \
    --match-conversations-from "$HERMES" --generate-only
done

# With the judge on JUDGE_URL
for dataset in bioasq mashqa; do
  evaluate "data/generated/$dataset.jsonl" "results/$dataset" "$HERMES" \
    --all-conversations --evaluate-only
  evaluate "data/generated/$dataset.jsonl" "results/$dataset" "$GEMMA" \
    --match-conversations-from "$HERMES" --evaluate-only
done
```

The default selection is conversation zero. Use `--all-conversations` for the whole input, `--conversation-start I --conversation-end J` for an inclusive index range, or `--num-turns N --num-conversations K` for a length subset. A context-limit error can trim the end of a Hermes conversation. A matched run pins the source history and skips an example if it still exceeds the target model’s context. Compare the evaluated ID lists for both models.

**How to interpret a fresh run.** Appendix C describes Hermes extracting all profiles. The released evaluator uses the selected generation model for extraction, prompt writing, and answers. Matching the Hermes cohort copies the history and trim only. Profiles use the complete retained source conversation. Each RAG user message includes up to the three preceding answers generated under that condition, and a personalized system prompt can itself contain additional original history. The original logs are needed to resolve the historical extractor and replay configuration. [Profile extraction and answer generation](../scripts/biomedical_persona_eval.py)

## 5. Compare prompt placement

The placement script reads the system generation cache, moves each of the eight cached personalization prompts into the user message, and keeps the generic system prompt. Use the same ordered dataset for each stage. Here the fresh comparison covers the available scored BioASQ conversations. Table 2 in the paper has its own selected cohort.

```bash
placement() {
  uv run --locked python scripts/biomedical_user_placement_eval.py \
    --input data/generated/bioasq.jsonl --source-run-dir results/bioasq \
    --run-dir results/bioasq-user --model "$HERMES" --base-url "$GEN_URL" \
    --judge-model "$JUDGE" --judge-base-url "$JUDGE_URL" "$@"
}
# With Hermes on GEN_URL
placement --all-cached-evaluations --generate-only
# With the judge on JUDGE_URL
placement --all-cached-evaluations --evaluate-only
# From cached scores, with no model server
placement --all-cached-evaluations --compare-wins --paper-table results/bioasq-user/table2.csv
```

For a smaller check, replace `--all-cached-evaluations` with `--conversation-indices 0` in each command. The Table 2 CSV requires at least one evaluated conversation of length 4, 6, 7, or 8. Use `--compare-dimensions` to inspect other lengths.

## 6. Build the report and resume interrupted work

```bash
cat data/generated/bioasq.jsonl data/generated/mashqa.jsonl > data/generated/report-source.jsonl
uv run --locked python scripts/biomedical_persona_eval_analysis.py \
  --results-dir results/bioasq/evaluations --results-dir results/mashqa/evaluations \
  --dataset-source data/generated/report-source.jsonl --paper-only --output-dir results/report
```

Open `results/report/paper.html`. Figures and tables are under `figures/paper/` and `tables/paper/`. The report uses BioASQ for its main panels and MASH-QA for its appendix. For an exploratory report from a MASH-QA-only trial, use `--results-dir results/first/evaluations --no-paper-figures --output-dir results/first-report`. The first live report may download the `cl100k_base` vocabulary for approximate token counts. The fixed CPU example includes its exact token counts.

Use one run directory per input file. The input checksum guards against reordered or edited data. Completed generation and evaluation caches are reused on retry. Keep the same model IDs, endpoint arguments, and generation settings across stages. Use a fresh run directory when changing model weights, backend settings, or cohort protocol. Use `--force-reevaluate` to repeat judging. Legacy score files can be read directly by the reporting command. [Paper outputs and checks](reproduction.md)
