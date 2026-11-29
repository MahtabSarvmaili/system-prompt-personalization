# Biomedical conversation data

The paper evaluates personalization on English-language synthetic conversations. The checked-in inputs are source QA records. The synthesis script selects a question, samples a persona, rewrites the question, generates follow-ups, and uses a separate validator to check compatibility, intent, grounding, and answer coverage. [Synthesis and validation procedure](../docs/experiments.md)

| Source input in this checkout | Evidence and selection | Evaluated in the paper |
| --- | --- | --- |
| [BioASQ Task 10B batches 1–6](biomedical/BioASQ/) · 486 source questions | Expert biomedical questions with ideal answers, exact answers where applicable, and gold snippets and citations. The builder samples factoid and list questions by default. It fetches abstracts for cited PubMed IDs and falls back to snippets when abstracts are unavailable. | 117 conversations, 750 turns, range 2–10 |
| [MASH-QA test file](biomedical/MASH-QA/test_webmd_squad_v2_consec.json) · 521 article entries | Consumer questions paired with WebMD articles. The loader selects an answerable QA from an article. The article provides the local context. | 47 conversations, 187 turns. One had 3 turns and 46 had 4. |

The paper uses BioASQ for its main length analysis and reports MASH-QA in the appendix. The personas are sampled descriptions and the replies are synthetic. Scores measure a judge’s response to this controlled setup. The corpus does not establish clinical performance or represent observed patient interactions.

## Conversation format

Each line of a generated JSONL file contains one conversation. Keep the order when transferring an experiment because older caches use zero-based row indices. The stable identifier is `conversation_id`. A complete, original example can be opened directly. [Example JSONL](../examples/conversation.jsonl)

| Field | Use |
| --- | --- |
| `conversation_id` | Joins the source conversation, generation cache, and evaluation. The reporting code recognizes IDs beginning with `bioasq` and `mash`. |
| `contexts` | Evidence passages with text and document identifiers. The evaluator reuses these passages across prompting conditions. |
| `turns` | Ordered user and agent messages with `speaker` and `text`. An agent turn may include `exact_answer` for judging completeness. |
| `metadata` | Source and synthesis details, sampled persona, and quality flags. The evaluator infers profiles from dialogue. The judge can use the sampled persona as its reference for personalization. |

The original ordered study JSONL, cohort selections, and scored caches are outstanding. A fresh build writes its JSONL and a sibling summary containing counts and quality metrics. Preserve both alongside model settings and the input checksum when sharing a new run.

## Attribution and access

- **BioASQ.** Cite Tsatsaronis et al. (2015) and Krithara et al. (2023) when using the BioASQ resources. BioASQ distributes its data under CC BY 2.5 and identifies the US National Library of Medicine as an upstream source. Its participants area provides the challenge data and access instructions. [BioASQ data, license, and citations](https://participants-area.bioasq.org/datasets/)
- **PubMed.** The BioASQ builder retrieves article abstracts through NCBI E-utilities. Article text may carry publisher or author rights. Preserve the PMIDs and consult the source terms when redistributing passages. [NCBI policies](https://www.ncbi.nlm.nih.gov/home/about/policies/)
- **MASH-QA.** Cite Zhu et al. (2020), *Question Answering with Long Multiple-Span Answers*. The authors link the dataset separately from their Apache-2.0 software repository. The articles originate from WebMD. Consult the data source for reuse of article text. [Paper](https://aclanthology.org/2020.findings-emnlp.342/) · [MASH-QA data access](https://github.com/mingzhu0527/MASHQA) · [Upstream software license](https://github.com/mingzhu0527/MASHQA/blob/master/LICENSE)

From the repository root, run `sha256sum -c data/source.sha256` to verify the seven checked-in input files. [Source checksums](source.sha256)
