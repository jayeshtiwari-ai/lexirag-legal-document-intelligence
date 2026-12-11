# LexiRAG Retrieval Benchmark Results

Date: 2026-12-11 18:55:38 | Questions: 50

Settings: `embed=sentence-transformers/all-MiniLM-L6-v2`, `rerank=cross-encoder/ms-marco-MiniLM-L-6-v2`, `top_k=5`, `candidates=20`, `chunk_size=500`, `overlap=50`, `semantic_threshold=0.4`

## Table 1: Overall Retrieval Performance

| Method | Hit@1 | Hit@5 | MRR | Avg latency ms | Chunks | Avg chunk chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| simple | 34.0% | 62.0% | 0.4463 | 11.4 | 1706 | 499.4 |
| semantic | 60.0% | 82.0% | 0.6787 | 11.2 | 1825 | 418.9 |
| hybrid | 52.0% | 80.0% | 0.6380 | 17.5 | 1825 | 418.9 |
| rerank | 72.0% | 78.0% | 0.7467 | 443.9 | 1825 | 418.9 |

## Table 2: Hit@5 by Question Type

| Method | Direct Hit@5 | Paraphrased Hit@5 |
| --- | ---: | ---: |
| simple | 83.3% | 30.0% |
| semantic | 93.3% | 65.0% |
| hybrid | 96.7% | 55.0% |
| rerank | 100.0% | 45.0% |

## How to read this
- **Hit@1 / Hit@5**: Percentage of questions where the exact evidence appears in the top 1 or top 5 chunks.
- **MRR**: Mean Reciprocal Rank (`1 / rank` of the first hit, averaged across questions); higher means evidence ranks closer to #1.
- **Direct vs Paraphrased**: Direct questions reuse document wording (easier for keywords), while paraphrased questions test semantic understanding.
