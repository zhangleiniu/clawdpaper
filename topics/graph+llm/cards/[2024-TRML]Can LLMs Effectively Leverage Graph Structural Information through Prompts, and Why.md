# Can LLMs Effectively Leverage Graph Structural Information through Prompts in Text-Attributed Graphs, and Why?

### Quick Facts
- **Task**: Node classification in text-attributed graphs (predicting the category of a target node given its textual attributes and neighborhood connections).
- **Category**: Large Language Models / Graph Representation Learning.
- **Contribution Type**: Analysis / Dataset.
- **Keywords**: Large Language Models, Text-Attributed Graphs, Node Classification, Data Leakage, Homophily, Prompt Engineering.

### Research Gap
Prior studies have empirically demonstrated that Large Language Models (LLMs) can perform zero-shot node classification in text-rich graphs and that performance improves when neighboring node information is injected into the prompts, but they failed to definitively rule out whether these gains are merely artifacts of pre-2021 test data leakage. Furthermore, existing research has not established whether LLMs genuinely comprehend the described topological structures (the "graph" nature) or if they are simply exploiting the appended textual features as an unstructured bag of relevant keywords.

### Proposed Method

**High-Level Intuition**
To determine if LLMs genuinely reason over graph structures, this methodology systematically isolates data memorization from topological understanding. The core conceptual approach relies on controlled perturbations and chronological isolation. By constructing a strictly modern dataset composed entirely of data published after the training windows of target LLMs, the approach guarantees a leakage-free environment to validate baseline capabilities. Subsequently, by intentionally perturbing the structural descriptions in the prompts through adversarial graph rewiring and textual linearization, the approach exposes whether performance gains stem from genuine structural cognition or from mere semantic keyword aggregation derived from homophilous neighbors.

**Step-by-Step Pipeline**
1. **Leakage-Free Dataset Construction**: To evaluate genuine zero-shot reasoning unconfounded by memorization, the pipeline begins with the custom curation of the `arxiv-2023` dataset. The authors sample test nodes strictly from arXiv Computer Science papers published between January 1 and August 22, 2023, effectively bypassing the September 2021 and September 2022 data cut-offs of `gpt-3.5-turbo` and `LLaMA-2`, respectively. They reconstruct 1-hop and 2-hop citation networks for these papers by employing the AnyStyle parser to extract references and using Levenshtein distance matching on titles through the arXiv API to reconstruct the graph topology. 
2. **Structural Prompt Engineering**: For a given target node, ego-graph properties are encoded into natural language prompts. The authors implement multiple configurations: standard Zero-shot, Few-shot (including two training examples), and Zero-shot Chain-of-Thought (CoT) by appending "Let's think step by step". To incorporate topology, they utilize a $k$-hop neighborhood strategy ($k$-hop title, $k$-hop title+label) where up to 20 one-hop and 5 two-hop neighbors are sequentially listed in the text. 
3. **Two-Stage Attention Prompting**: To mimic the dynamic weighting of Graph Attention Networks (GATs), the authors introduce a novel prompt chaining technique termed `$k$-hop attention`. First, an *Attention Extraction* prompt tasks the LLM with returning a Python list of the top $k$ most relevant neighbors relative to the target node. Second, an *Attention Prediction* prompt is constructed utilizing solely this filtered subset of nodes to predict the target node's label, thereby programmatically forcing the LLM to attend only to structurally relevant information.
4. **Adversarial Graph Linearization and Rewiring**: To determine if the LLM actually utilizes graph topology, the pipeline strips all structural connective tissue from the prompts (e.g., removing phrases like "It is linked to paper..."). In this linearized setup, neighboring titles are simply concatenated as a raw paragraph. Furthermore, structural integrity is aggressively perturbed by randomly rewiring the ego-graph across three paradigms: *Random* (attaching 2-hop neighbors to random 1-hop neighbors), *Extreme* (collapsing all 2-hop neighbors onto a single random 1-hop neighbor), and *Path* (stringing all 1-hop neighbors into a sequential line). 
5. **Homophily and Feature Scarcity Isolation**: Finally, the pipeline systematically excises specific neighbors from the context based on their ground-truth labels. Nodes with the same label as the target (homophilous nodes) are selectively dropped at increasing percentage thresholds, as are nodes with different labels. Simultaneously, to isolate the utility of the graph context, the textual richness of the target node is toggled between a "Rich" context (containing both title and abstract) and a "Scarce" context (containing only the title), with performance continuously measured across these states.

**Mathematical Foundation**
The pipeline evaluates homophily reliance using exact dropping equations based on a threshold percentage $p$, where $x$ represents the count of homophilous neighbors and $y$ represents heterophilous neighbors:
- Number of same-label neighbors retained: $N_{same} = \max(x - (x + y)p, 0)$
- Number of different-label neighbors retained: $N_{diff} = \max(y - (x + y)p, 0)$
- Target node representation via skip-gram (MPNN baselines): $h_v = \frac{1}{|W_v|} \sum_{w \in W_v} E_w$
- Point Biserial Correlation: $r_{pb}$ is utilized to mathematically map the continuous variable of local homophily ratio against the binary variable of LLM prediction correctness.

### Model / Architecture
The study evaluates general-purpose foundational Large Language Models, specifically the closed-source `gpt-3.5-turbo-0613` via the OpenAI API and the open-weights `LLaMA-2-7B-chat` model. The inference setup utilizes a standardized Chat Completion architecture containing a System Prompt (defining the exact task, target taxonomy, and output rules) and a User Prompt (containing the target node features, structural data, and a strict instruction to "Do not give any reasoning or logic for your answer"). 

The pipeline contrasts these LLMs against canonical Message Passing Neural Networks (MPNNs)—specifically 2-to-3 layer Graph Convolutional Networks (GCN) and GraphSAGE architectures optimized via PyTorch Geometric. Textual features for the MPNN baseline models are pre-computed using a word2vec skip-gram embedding model trained on the corpus titles/abstracts, generating 128-dimensional continuous vector representations for each node prior to message passing. While no new parametric model architecture is proposed, the structural "architecture" relies entirely on prompt-based serialization of ego-graphs mapped directly into the LLMs' context windows with a fixed temperature of 0 for deterministic evaluation.

### Core Innovation
The fundamental innovation lies in the rigorous empirical disentanglement of LLM reasoning mechanisms on graphs. By introducing a chronologically isolated dataset and applying adversarial textual perturbations, the paper provides definitive proof that zero-shot LLMs do not comprehend prompt-encoded graph topology, but rather passively exploit homophilous keyword augmentation derived from neighboring nodes.

### Related Work Positioning
- **Builds upon**: Prior exploratory works on LLMs for text-attributed graphs, specifically He et al. (2023) who utilized LLMs to generate graph features, Chen et al. (2023) who benchmarked basic LLM node classification, and Guo et al. (2023) who empirically documented performance improvements using neighborhood summarization.
- **Concurrent/Competing approaches**: Zhao et al. (2023) who introduced GraphText to encode graph syntax trees, and Ye et al. (2023) who proposed InstructGLM for explicit instruction tuning on node classification.
- **Differentiation**: Unlike concurrent works striving to optimize benchmark accuracy via fine-tuning or complex syntax encoding, this paper acts strictly as a diagnostic framework to dismantle and explain the "black box" mechanisms behind *why* and *how* standard prompting techniques succeed or fail on graph modalities.

### Evaluation
- **Datasets**: 
  - `ogbn-arxiv` (169,343 nodes, 1.1M edges, citation graph, pre-2019)
  - `arxiv-2023` (33,868 nodes, 305K edges, citation graph, strictly 2023)
  - `cora` (2,708 nodes, 5,429 edges, citation graph, pre-2000)
  - `pubmed` (19,717 nodes, 44K edges, citation graph, pre-2000)
  - `ogbn-product` (2.4M nodes, 61M edges, co-purchasing graph, pre-2019).
- **Metrics**: Node Classification Accuracy, Point Biserial Correlation (measuring the statistical relationship between local homophily and prediction success).
- **Baselines**: 
  - GCN (Kipf & Welling, 2016)
  - GraphSAGE (Hamilton et al., 2017)
  - Multi-Layer Perceptron (MLP)
- **Superiority Claim**: The approach demonstrates that structural prompting only yields significant performance improvements over baseline zero-shot prompting under the precise condition where the target node's textual context is "scarce" (e.g., containing only a title) and the appended local neighborhood features possess a high degree of textual homophily.

### Pros & Cons
**Strengths**
- The construction and deployment of the `arxiv-2023` dataset elegantly and definitively eliminates the long-standing confounding variable of training data leakage, providing a highly reliable and necessary testbed for future LLM-on-graph evaluations.
- The experimental design—specifically the adversarial linearization of prompts and the graph rewiring tests—offers brilliant, multi-faceted diagnostic evidence that forces the community to re-evaluate assumptions regarding how LLMs perceive topological information.

**Limitations**
- The study exclusively investigates zero-shot and few-shot in-context learning methodologies, leaving the structural comprehension capabilities of parametrically fine-tuned LLMs or adapter-based graph-language models largely unexplored.
- The analysis is heavily restricted to citation and co-purchasing networks that inherently possess rich semantic properties; consequently, the conclusion that LLMs rely entirely on keyword matching may not accurately extrapolate to structurally complex but non-semantic graphs, such as molecular or biological networks.
- Due to strict API cost boundaries and rate limits, testing on the larger benchmarks (`pubmed`, `ogbn-arxiv`, `ogbn-product`) was capped at a random sub-sample of 1,000 nodes, which has the potential to introduce localized sampling variances into the correlation analyses.

### Future Directions
- Developing advanced integration methods (such as direct parametric fine-tuning, adapter training, or multi-modal tokenization) capable of forcing LLMs to genuinely parse and comprehend deep relational complexities and graph topologies rather than surface-level text patterns.
- Conducting further investigations into data leakage mechanisms using advanced extraction prompts, as highly sophisticated querying methods might still manage to elicit memorized graph structures from training corpora despite the failure of standard prompts to do so.
- Expanding the evaluation methodology to non-semantic graphs to benchmark whether current state-of-the-art LLMs can execute pure topological reasoning when keyword-based homophily is entirely removed from the input space.