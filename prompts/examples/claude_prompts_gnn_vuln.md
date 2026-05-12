# Clawdpaper — Claude Survey Prompts
# Topic: GNN-based Software Vulnerability Detection
#
# To use: copy prompts/examples/extract_gnn_vuln.txt to prompts/extract.txt,
# then upload all_cards.md to claude.ai and follow prompts in order.

================================================================================
PROMPT 0 — Upload & Context Setting
================================================================================
(Upload all_cards.md, then send this message)

I am writing an academic survey paper on GNN-based software vulnerability
detection. I have attached a file containing structured literature cards for
70 papers. Each card was extracted from a full paper and follows a consistent
schema covering graph construction, model architecture, datasets, and results.

Each card header contains a "Cite as" field with a LaTeX bib key, for example:
> **Cite as**: `\cite{li2022vulcnn}`

When writing any section of this paper, always use these exact bib keys for
all citations. Output should be LaTeX-ready, e.g. "...as shown in prior
work~\cite{li2022vulcnn}."

Please confirm you have received the file and tell me:
1. How many paper cards you can see
2. The year range of the papers
3. Any cards that appear incomplete or malformed

Do not begin any analysis yet.

================================================================================
PROMPT 1 — Taxonomy & Classification
================================================================================

Please analyze all 70 papers and classify them into a taxonomy.

Level 1 — by PRIMARY GRAPH TYPE:
- AST-based
- CFG-based
- PDG-based
- CPG-based (composite: AST + CFG + PDG)
- Heterogeneous graph
- Other / custom graph

Level 2 — by GNN ARCHITECTURE:
- GGNN (Gated Graph Neural Network)
- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)
- R-GCN (Relational GCN)
- HGT (Heterogeneous Graph Transformer)
- Hybrid (GNN + CNN/RNN/Transformer)
- Other

Output: a two-level grouped list with [Year] Title per entry, followed by a
short paragraph summarizing dominant trends.

================================================================================
PROMPT 2 — Comparison Table (11 columns)
================================================================================

Generate a complete comparison table covering all 70 papers with exactly
these 11 columns:

| Year | Full Title | Extraction Tool | Edge Types | Node Definition |
Granularity | Language | Loss Function | Node Feature | Architecture | Notes |

Rules:
- One row per paper, sorted by Year ascending, then alphabetically within same year
- Edge Types: list all, separated by " / " (e.g. AST / CFG / CDG / DDG)
- N/A for missing information
- Notes: symbolization, reverse edges, inter-procedural analysis, or other
  standout detail only — max 15 words
- All content in English
- Output as a valid Markdown table

================================================================================
PROMPT 3 — Section: Graph Construction
================================================================================

Based on the 70 papers, write the "Graph Construction" section of the survey.

Cover:
1. Overview of graph representation approaches (AST, CFG, PDG, CPG, custom)
2. Extraction tools used (Joern, Tree-sitter, ANTLR4, etc.) with breakdown
   of how many papers use each
3. Node granularity choices and their trade-offs
4. Edge type evolution over time — what combinations have become standard
5. Notable innovations (inter-procedural analysis, heterogeneous graphs,
   reverse edges, NCS edges, etc.)

Writing style: formal academic English, third person.
Length: approximately 600–800 words.
Use inline LaTeX citations \cite{bib_key}.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 4 — Section: GNN Architectures
================================================================================

Based on the 70 papers, write the "Deep Learning Models" section.

Cover:
1. Why GNNs were adopted for this task over CNNs/RNNs
2. GGNN-based methods: key papers, strengths, limitations
3. Attention-based methods (GAT, HGT): what attention adds
4. Heterogeneous GNN methods: motivation and representative works
5. Hybrid architectures (GNN + Transformer, GNN + CNN)
6. The shift toward pre-trained models (CodeBERT, UniXcoder) as node features

Writing style: formal academic English, third person.
Length: approximately 700–900 words.
Use inline LaTeX citations \cite{bib_key}.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 5 — Section: Datasets & Evaluation
================================================================================

Based on the 70 papers, write the "Datasets and Evaluation" section.

Cover:
1. Overview of datasets: NVD/NVD+SARD, Devign, BigVul, D2A, custom datasets
   — include approximate usage counts and dataset sizes
2. Limitations of each major dataset (label noise, language coverage, etc.)
3. Evaluation metrics (Accuracy, F1, Precision, Recall, FPR) and consistency
4. Granularity of evaluation and why it matters
5. Result comparability issues across papers

Writing style: formal academic English, third person.
Length: approximately 500–700 words.
Use inline LaTeX citations \cite{bib_key}.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 6 — Section: Discussion & Future Directions
================================================================================

Based on your full analysis of the 70 papers, write the "Discussion and
Future Directions" section.

Address:
1. Current limitations across the literature:
   - Dataset quality and scalability
   - Cross-language generalization
   - Interpretability of GNN decisions
   - Real-world deployment gap
2. Open research questions:
   - How to better leverage LLMs alongside GNNs
   - Handling inter-procedural and cross-file vulnerabilities
   - Moving beyond function-level to system-level detection
3. Promising future directions from patterns in the literature

Writing style: formal academic English, third person.
Length: approximately 500–600 words.
Use inline LaTeX citations \cite{bib_key} where relevant.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 7 — Consistency Check
================================================================================

Final consistency check across everything produced in this conversation:

1. Are all 70 papers represented in the comparison table?
2. Are there any \cite{} keys in the written sections that do NOT appear
   in the card headers? (These are hallucinations — list them.)
3. Are there factual contradictions between the table and written sections
   for the same paper?
4. List papers that appear in the table but were not discussed in any section.

Output as a structured report with one section per check.
