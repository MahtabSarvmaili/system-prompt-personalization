"""
TODO: @Erin I would recommend to reorganize the

rag_project/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── main.py
│
├── conf/
│   ├── config.yaml
│   │
│   ├── model/
│   │   ├── ollama.yaml
│   │   └── openai_local_compatible.yaml
│   │
│   ├── embedding/
│   │   ├── ollama.yaml
│   │   └── sentence_transformer.yaml
│   │
│   ├── dataset/
│   │   ├── hotpotqa.yaml
│   │   └── sample_reports.yaml
│   │
│   ├── vector_store/
│   │   └── faiss.yaml
│   │
│   ├── rag/
│   │   ├── base_rag.yaml
│   │   ├── meta_rag.yaml
│   │   ├── graph_rag.yaml
│   │   └── agentic_rag.yaml
│   │
│   ├── evaluation/
│   │   ├── basic_eval.yaml
│   │   ├── retrieval_eval.yaml
│   │   ├── generation_eval.yaml
│   │   └── full_eval.yaml
│   │
│   └── experiment/
│       ├── compare_all_rags.yaml
│       ├── base_vs_meta.yaml
│       ├── graph_vs_agentic.yaml
│
├── src/
│   ├── __init__.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── schemas.py
│   │   ├── registry.py
│   │   ├── logging_utils.py
│   │   └── exceptions.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base_loader.py => The base_loader is usually a generic class that defines the interface for loading data, and specific loaders like hotpotqa_loader and cbcl_loader would inherit from it and implement the loading logic for their respective datasets.
│   │   ├── hotpotqa_loader.py 
│   │   ├── document_parser.py 
│   │   ├── preprocessing.py   
│   │   └── utils.py  
│   │
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── base_chunker.py
│   │   ├── fixed_chunker.py
│   │   ├── metadata_chunker.py
│   │   ├── section_chunker.py
│   │   └── parent_child_chunker.py
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── base_embedder.py
│   │   ├── ollama_embedder.py
│   │   └── sentence_transformer_embedder.py
│   │
│   ├── vectorstores/
│   │   ├── __init__.py
│   │   ├── base_vectorstore.py
│   │   ├── faiss_store.py
│   │   └── metadata_store.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── base_retriever.py
│   │   ├── vector_retriever.py
│   │   ├── metadata_retriever.py
│   │   ├── hybrid_retriever.py
│   │   └── graph_retriever.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── base_generator.py
│   │   ├── ollama_generator.py
│   │   ├── prompt_builder.py
│   │   └── citation_formatter.py
│   │
│   ├── graphs/
│   │   ├── __init__.py
│   │   ├── graph_builder.py
│   │   ├── entity_extractor.py
│   │   ├── relation_extractor.py
│   │   ├── graph_store.py
│   │   └── graph_query.py
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── agent_state.py
│   │   ├── tools.py
│   │   ├── router.py
│   │   ├── query_decomposer.py
│   │   ├── evidence_checker.py
│   │   └── agentic_workflow.py
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── base_rag.py
│   │   ├── meta_rag.py
│   │   ├── graph_rag.py
│   │   ├── agentic_rag.py
│   │   └── rag_factory.py
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── evaluator.py
│       ├── datasets.py
│       ├── metrics_retrieval.py
│       ├── metrics_generation.py
│       ├── metrics_citation.py
│       ├── metrics_abstention.py
│       ├── error_analysis.py
│       └── report_writer.py
│
├── scripts/
│   ├── build_index.py
│   ├── build_graph.py
│   ├── run_query.py
│   ├── run_rag.py
│   ├── run_evaluation.py
│   ├── compare_rags.py
│   └── analyze_results.py
│
├── data/
│   ├── raw/
│   │   ├── hotpotqa/
│   │
│   ├── processed/
│   │   ├── chunks/
│   │   ├── metadata/
│   │   └── evaluation_sets/
│   │
│   └── samples/
│
├── indexes/
│   ├── faiss/
│   │   ├── hotpotqa/
│   │   │   ├── index.faiss
│   │   │   └── metadata.jsonl
│   │   │
│   │   └── cbcl/
│   │       ├── index.faiss
│   │       └── metadata.jsonl
│   │
│   └── graph/
│       ├── hotpotqa/
│       └── cbcl/
│
├── results/
│   ├── runs/
│   ├── evaluations/
│   ├── comparisons/
│   ├── error_analysis/
│   └── reports/
│
├── notebooks/
│   ├── 01_explore_hotpotqa.ipynb
│   ├── 02_test_base_rag.ipynb
│   ├── 03_test_meta_rag.ipynb
│   ├── 04_test_graph_rag.ipynb
│   └── 05_compare_results.ipynb
│
└── tests/
    ├── test_chunking.py
    ├── test_faiss_store.py
    ├── test_metadata_retrieval.py
    ├── test_rag_factory.py
    └── test_evaluation_metrics.py

"""