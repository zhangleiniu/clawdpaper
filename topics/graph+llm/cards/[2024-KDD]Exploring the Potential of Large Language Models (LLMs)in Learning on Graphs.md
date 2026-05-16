# Exploring the Potential of Large Language Models (LLMs) in Learning on Graphs

### Quick Facts
- **Task**: Node Classification
- **Category**: Graph Neural Networks (Representation Learning, LLM Integration)
- **Contribution Type**: Method / Analysis
- **Keywords**: Large Language Models, Text-Attributed Graphs, Graph Neural Networks, Node Classification, Prompt Engineering

### Research Gap
Conventional pipelines for Text-Attributed Graphs (TAGs) heavily rely on non-contextualized shallow embeddings (e.g., Bag-of-Words, Word2Vec) as initial node representations, which inherently fail to capture polysemous words and severely lack profound semantic comprehension. This deficiency in general contextual knowledge restricts the representational power of Graph Neural Networks, leading to sub-optimal predictive performance on downstream graph learning tasks.

### Proposed Method

**High-Level Intuition**
Large Language Models possess massive context-aware knowledge and generalized semantic comprehension learned from extensive pre-training corpora. By strategically extracting features from LLMs to enrich textual inputs, or by translating graph topologies into structural natural language prompts for direct reasoning, this approach directly injects deep semantic meaning into the graph machine learning pipeline, effectively overcoming the strict limitations of shallow feature embeddings.

**Step-by-Step Pipeline**
The workflow involves taking raw Text-Attributed Graphs (where nodes contain textual data like abstracts or product descriptions) and routing them through one of two distinct operational pipelines:
1. **Pipeline 1: LLMs-as-Enhancers:** This pipeline pairs an LLM with a Graph Neural Network (GNN). It splits into two methodologies: feature-level and text-level enhancements.
   - *Feature-Level Enhancement:* The raw text attributes are translated into numerical embeddings. In a "Cascading Structure," an embedding-visible LLM (such as Sentence-BERT or an OpenAI Ada model) processes the text and generates dense vectors that serve as static initial node features for the GNN. In an "Iterative Structure," a smaller Pre-trained Language Model (PLM) and a GNN are trained concurrently, exchanging pseudo-labels to supervise one another's feature representations.
   - *Text-Level Enhancement:* An embedding-invisible LLM (e.g., ChatGPT) enriches the raw string. Utilizing the proposed Knowledge-Enhanced Augmentation (KEA), the LLM generates explicit definitions and technical descriptions of the entities mentioned in the original text. These generated descriptions are either appended to the original text (KEA-I) or processed in parallel (KEA-S) via deep sentence encoders before being ensembled and fed into the GNN.
2. **Pipeline 2: LLMs-as-Predictors:** The GNN is discarded entirely, and the node classification task is reframed as a text reasoning problem. 
   - *Structural Prompting:* To provide the LLM with topological awareness without violating context-window limits, the system computes an "ego-graph." It extracts up to two-hop neighborhood attributes and labels, formatting them into a structured string (e.g., a Python dictionary). 
   - *Inference and Parsing:* The LLM evaluates the target node's text alongside the ego-graph context via zero-shot or few-shot prompts (with or without Chain-of-Thought). Finally, a text parser using bracket delimiters and edit-distance calculations extracts the final categorical prediction from the free-form generative output.

**Mathematical Foundation**
- GNN Message Passing framework: $h_i^l = \text{UPD}^l \left( h_i^{l-1}, \text{AGG}_{j \in \mathcal{N}(i)} \text{MSG}^l \left( h_i^{l-1}, h_j^{l-1} \right) \right)$
- Training objective: N/A
- Similarity measure: N/A

### Model / Architecture
The core architecture explores various pairings of language processors and structural graph processors, depending on the pipeline utilized:
- **GNN Backbones:** GCN, GAT, RevGAT, GraphSAGE, SAGN, and a structure-blind MLP baseline. 
- **LLM Encoders:** The framework partitions language models into four categories based on parameter access: Pre-trained Language Models (DeBERTa-base), Deep Sentence Embedding Models (Sentence-BERT, e5-large, text-ada-embedding-002, Palm-Cortex-001), Open-source LLMs (LLaMA-7B), and Closed-source LLMs (ChatGPT/gpt-3.5-turbo).
- **Novel Components:** The primary architectural innovation is the insertion of the Knowledge-Enhanced Augmentation (KEA) block before the GNN feature encoder. Instead of forcing the LLM to guess the node's classification label (which propagates hallucination errors into the GNN), KEA explicitly queries the LLM for commonsense definitions of abstract terms in the text. This shifts the architectural burden—relying on the LLM strictly for entity expansion and semantic dictionary lookup, while allowing the downstream GNN to maintain exclusive control over topological message passing and final classification.

### Core Innovation
This paper systematically unifies the integration of Large Language Models into Text-Attributed Graphs via two distinct paradigms: LLMs-as-Enhancers and LLMs-as-Predictors. Within this taxonomy, it introduces Knowledge-Enhanced Augmentation (KEA), a novel text-level strategy that leverages the commonsense repository of LLMs to explicitly generate technical entity descriptions, thereby significantly enriching node attributes without relying on potentially erroneous pseudo-labels.

### Related Work Positioning
This work fits into the rapidly expanding domain of text-attributed graph representation learning and LLM integration.
- Builds upon GIANT (Chien et al., 2022) which introduced structure-aware PLM pre-training, GLEM (Zhao et al., 2023) which established iterative co-training, and TAPE (He et al., 2023) which explored LLM-generated explanations.
- Concurrent with works like GPT4Graph (Guo et al., 2023) and NLGraph (Wang et al., 2023), which translate structural graph problems into natural language queries.
- Differentiates itself by mapping out a comprehensive, decoupled taxonomy (evaluating both text-level enhancers and pure predictors across scale limits) and by demonstrating that commonsense enrichment (KEA) is inherently more stable than the explanation-based pseudo-labeling architectures popularized by recent benchmarks.

### Evaluation
- **Datasets**: 
  - Cora (2,708 nodes, citation network)
  - Citeseer (3,186 nodes, citation network)
  - Pubmed (19,717 nodes, biomedical citation network)
  - Ogbn-arxiv (169,343 nodes, CS paper network)
  - Ogbn-products (2,449,029 nodes, Amazon co-purchasing network)
  - GOOD-Arxiv (Out-of-Distribution evaluation benchmark)
- **Metrics**: Accuracy
- **Baselines**: 
  - TF-IDF (Non-contextualized shallow embedding)
  - Word2Vec (Mikolov et al., 2013)
  - GIANT (Chien et al., 2022)
  - GLEM (Zhao et al., 2023)
  - TAPE (He et al., 2023)
- **Superiority Claim**: The LLMs-as-Enhancers pipeline (specifically utilizing deep sentence embeddings like e5-large combined with KEA) consistently outperforms traditional shallow embeddings and fine-tuned PLMs on citation datasets under both high and low-labeling constraints. Furthermore, the LLMs-as-Predictors pipeline achieves superior state-of-the-art robustness on Out-Of-Distribution (OOD) data shifts on the GOOD benchmark compared to standard GNN models.

### Pros & Cons
**Strengths**
- Provides highly actionable scalability and efficiency analyses, clearly mapping out the hardware memory and wall-clock time bottlenecks of iterative co-training architectures versus cascading deep sentence embedding structures.
- Discovers and formally documents the "heterophily" failure mode of LLM prompt engineering, proving that LLMs guided by structural text prompts suffer from neighborhood noise similarly to standard message-passing GNNs.

**Limitations**
- High API cost and financial latency are required to query closed-source LLMs (like ChatGPT) for text-level augmentation on massive datasets like Ogbn-products, rendering the KEA strategy computationally prohibitive for industry-scale graphs.
- Handcrafted natural language prompts for conveying graph topologies (e.g., ego-graph summaries) are empirically restricted to a tiny sample size (e.g., 5 neighbors at 2 hops) due to rigid LLM context-window limits, fundamentally discarding massive amounts of macroscopic structural data.
- Relies on dataset benchmarks where the test sets (like recent Arxiv papers) may have already leaked into the pre-training corpora of closed-source LLMs, casting doubt on the true zero-shot reasoning capabilities measured in the predictor pipeline.

### Future Directions
- Extending the proposed LLM enhancement and prediction pipelines to non-text-attributed graphs, such as molecular, biological, or chemical structures, where node inputs lack natural language semantic priors.
- Developing advanced active learning or node-selection heuristics to efficiently pinpoint the most informative subset of nodes to annotate, mitigating the high API costs of querying LLMs on massive graphs.
- Replacing restrictive text-formatted structural prompts with direct modality alignment mechanisms (e.g., utilizing a linear transformation layer to map graph structural embeddings directly into the visual or token space of frozen LLMs) to bypass context-length limitations and prevent topological information loss.
- Constructing robust, contamination-free graph benchmarks and reconsidering multi-label ground truth designs to properly evaluate zero-shot LLM reasoning without the threat of testing data leakage from the LLM’s training corpora.