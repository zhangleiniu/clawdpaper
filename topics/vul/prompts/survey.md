# Clawdpaper — Claude Survey Prompts (Generic Template)
#
# This is a topic-agnostic template. Before using:
# 1. Replace [TOPIC] with your survey subject
# 2. Customize the taxonomy dimensions in PROMPT 1
# 3. Customize the comparison table columns in PROMPT 2
# 4. Replace the section prompts (3–6) with sections relevant to your topic
#
# For a worked example, see prompts/examples/claude_prompts_gnn_vuln.md
#
# Usage: upload all_cards.md to claude.ai, then copy each prompt in order.

================================================================================
PROMPT 0 — Upload & Context Setting
================================================================================
(Upload all_cards.md, then send this message)

I am writing an academic survey paper on [TOPIC]. I have attached a file
containing structured literature cards for [N] papers. Each card was extracted
from a full paper and follows a consistent schema.

Each card header contains a "Cite as" field with a LaTeX bib key, for example:
> **Cite as**: `\cite{author2022keyword}`

When writing any part of this paper, always use these exact bib keys for all
citations. Output should be LaTeX-ready, e.g. "...as demonstrated in prior
work~\cite{author2022keyword}."

Please confirm you have received the file and tell me:
1. How many paper cards you can see
2. The year range of the papers
3. Any cards that appear incomplete or malformed

Do not begin any analysis yet.

================================================================================
PROMPT 1 — Taxonomy & Classification
================================================================================

Please analyze all papers and classify them into a taxonomy relevant to [TOPIC].

Choose 2–3 meaningful classification dimensions for this domain, for example:
- By method type or technical approach
- By problem scope or granularity
- By target application or domain

For each dimension, list which papers fall into each category.
Format: grouped list with [Year] Title per entry.

After the taxonomy, write a short paragraph summarizing the dominant trends
and any notable shifts over time.

================================================================================
PROMPT 2 — Comparison Table
================================================================================

Generate a complete comparison table covering all papers.

Define the columns based on the most important technical dimensions for [TOPIC].
At minimum include: Year | Title | Method | Dataset | Metrics.
Add further columns as appropriate for this domain.

Rules:
- One row per paper, sorted by Year ascending, then alphabetically within same year
- Use N/A for missing information
- All content in English
- Output as a valid Markdown table

================================================================================
PROMPT 3 — Section: [Method Section Name]
================================================================================

Based on the papers, write the "[METHOD SECTION]" section of the survey.
(Replace this with a section appropriate to your topic, e.g.:
"Graph Construction", "Model Architectures", "Prompt Engineering Strategies", etc.)

Cover:
- [Sub-topic 1]
- [Sub-topic 2]
- [Sub-topic 3]
- Evolution and trends over time

Writing style: formal academic English, third person.
Length: approximately 600–800 words.
Use inline LaTeX citations using the bib keys from the card headers, e.g. \cite{author2022keyword}.
Write in continuous prose with paragraph breaks. Do not use bullet points.

================================================================================
PROMPT 4 — Section: Datasets & Evaluation
================================================================================

Based on the papers, write the "Datasets and Evaluation" section.

Cover:
1. Overview of datasets used across the literature — names, sources, sizes,
   and approximate usage counts
2. Notable limitations of commonly used datasets
3. Evaluation metrics used and consistency across works
4. Key observations about result comparability
   (different datasets, splits, and baselines make direct comparison difficult)

Writing style: formal academic English, third person.
Length: approximately 500–700 words.
Use inline LaTeX citations \cite{bib_key}.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 5 — Section: Discussion & Future Directions
================================================================================

Based on your full analysis of the papers, write the "Discussion and Future
Directions" section.

Address:
1. Current limitations identified across the literature
2. Open research questions
3. Promising future directions you identify from patterns in the literature

Writing style: formal academic English, third person.
Length: approximately 500–600 words.
Use inline LaTeX citations \cite{bib_key} where relevant.
Write in continuous prose. Do not use bullet points.

================================================================================
PROMPT 6 — Consistency Check
================================================================================

Please do a final consistency check across everything produced in this
conversation:

1. Are all papers represented in the comparison table?
2. Are there any \cite{} keys used in the written sections that do NOT appear
   in the card headers? (These would be hallucinations — list them.)
3. Are there factual contradictions between the table and the written sections
   for the same paper?
4. List any papers that appear in the table but were not discussed in any
   written section.

Output as a structured report with one section per check.
