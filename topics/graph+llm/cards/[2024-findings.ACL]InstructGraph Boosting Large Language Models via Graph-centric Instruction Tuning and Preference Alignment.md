# InstructGraph: Boosting Large Language Models via Graph-centric Instruction Tuning and Preference Alignment

### Quick Facts
- **Task**: Graph reasoning and graph generation (including graph structure modeling, graph language modeling, and graph thought modeling)
- **Category**: Large Language Models, Graph Neural Networks, Instruction Tuning, Alignment / AI Safety
- **Contribution Type**: Method / Dataset
- **Keywords**: Large Language Models, Graph Reasoning, Instruction Tuning, Preference Alignment, Hallucination Mitigation

### Research Gap
Prior approaches for enabling Large Language Models to process graph data either rely on rigid, manual prompt engineering that struggles with complex structures, or employ external Graph Neural Networks (GNNs) for embedding fusion, which inevitably suffers from representation information loss and prohibits the model from parsing textual outputs back into valid graphs. Furthermore, existing methods fundamentally fail to address the critical phenomenon of graph hallucinations—where models confidently yield incorrect inferences due to fabricated, conflicting, or missing structural inputs—leaving a severe reliability void in graph-centric LLM reasoning that prior instruction-tuning works have largely ignored.

### Proposed Method

**High-Level Intuition**
The conceptual core of this solution lies in bypassing the traditional dichotomy of lossy external graph encoders and brittle text templates by unifying graph representations into a universal, code-like textual format that natively aligns with an LLM's pre-existing code comprehension capabilities. By treating graphs essentially as object-oriented programmatic variables, the framework can first directly teach the model to execute structural algorithms via standard instruction tuning, and subsequently penalize structural fabrications or logic errors by applying Direct Preference Optimization (DPO) on automatically generated flawed graphs, directly closing the reliability and factuality gap.

**Step-by-Step Pipeline**
The InstructGraph framework operates through a meticulously designed three-stage pipeline that transforms raw graph data into aligned, reliable language model outputs.

First, the system executes Graph Input Engineering via a Structured Format Verbalizer. Instead of using natural language descriptions or latent continuous vectors, a given graph is mapped into a literal programmatic sequence. Nodes and entities are explicitly declared as sequence variables (e.g., `node_list` or `entity_list`), and edges and relationships are declared as paired interactions (e.g., `edge_list` or `triple_list`). When the graph contains rich side information or textual properties, the verbalizer mimics object-oriented syntax (for instance, declaring a node property as `User1.review="The film is nice"`). This approach strictly standardizes all graph varieties into a universal code format that fits precisely within the LLM’s token sequence interface.

Second, the framework performs Graph Instruction Tuning over a massively constructed corpus. The authors define four overarching task clusters: Graph Structure Modeling (detecting cycles, shortest paths, bipartite matching), Graph Language Modeling (node classification, link prediction, graph captioning, recommendation), Graph Generation Modeling (knowledge graph and structural graph generation), and Graph Thought Modeling (multi-step planning tasks). The LLM processes the unified code-like graph alongside specific textual instructions and passages. The model is then optimized using standard causal language modeling across 1.6 million assembled training examples. This step produces an intermediate model variant designated as InstructGraph-INS.

Third, the framework undergoes Graph Preference Alignment to specifically neutralize graph-oriented hallucinations. Because generative models frequently hallucinate facts or fail to respect graph topology, the authors design a highly targeted negative sampling strategy. They systematically simulate four distinct hallucination circumstances for reasoning and generation tasks: "correct graph but wrong answer" (randomly sampled incorrect targets), "unfactual graph" (replacing valid semantic nodes/edges with unfaithful ones), "conflict graph" (injecting logically conflicting triples into the graph code), and "missing graph" (removing crucial nodes/edges required to solve the instruction). 

Finally, having synthesized over 100,000 paired examples containing a positive (factual, topologically sound) response and a negative (hallucinated) response, the system applies the Direct Preference Optimization (DPO) algorithm. The policy model is mathematically trained to maximize the likelihood of the positive graph logic while penalizing the synthesized topological and factual hallucinations, resulting in the final aligned model designated as InstructGraph-PRE.

**Mathematical Foundation**
- Training objective (Instruction Tuning): $\mathcal{L}(\mathcal{D}_j) = -\sum_{i=1}^{N_j} \log \pi_{\theta}(\mathcal{Y}_i = \mathcal{A}_i | \mathcal{X}_i)$
- Preference model (Bradley-Terry): $p_{\theta}(\mathcal{Y}_{i}^{+} > \mathcal{Y}_{i}^{-} | \mathcal{X}_{i}) = \frac{1}{1 + \exp\{r(\mathcal{Y}_{i}^{+}, \mathcal{Y}_{i}^{-}, \mathcal{X}_{i})\}}$
- Reward formulation: $r(\mathcal{Y}_{i}^{+}, \mathcal{Y}_{i}^{-}, \mathcal{X}_{i}) = -\beta \log \frac{\pi_{\theta}(\mathcal{Y}_{i}^{+} | \mathcal{X}_{i})}{\pi_{ref}(\mathcal{Y}_{i}^{+} | \mathcal{X}_{i})} + \beta \log \frac{\pi_{\theta}(\mathcal{Y}_{i}^{-} | \mathcal{X}_{i})}{\pi_{ref}(\mathcal{Y}_{i}^{-} | \mathcal{X}_{i})}$
- Optimization objective (DPO): $\mathcal{J}(\pi_{\theta}, \pi_{ref}) = -\mathbb{E}_{(\mathcal{X}_{i}, \mathcal{Y}_{i}^{+}, \mathcal{Y}_{i}^{-}) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(\mathcal{Y}_{i}^{+} | \mathcal{X}_{i})}{\pi_{ref}(\mathcal{Y}_{i}^{+} | \mathcal{X}_{i})} - \beta \log \frac{\pi_{\theta}(\mathcal{Y}_{i}^{-} | \mathcal{X}_{i})}{\pi_{ref}(\mathcal{Y}_{i}^{-} | \mathcal{X}_{i})} \right) \right]$

### Model / Architecture
The core model utilized in this research is LLaMA2-7B-HF, functioning as a standard decoder-only autoregressive transformer architecture. 
Crucially, there are absolutely no novel architectural components added to the transformer itself; the framework does not graft on external graph encoders, message-passing layers, or multimodal projection heads. All structural data is consumed strictly via the model's native embedding layer as tokenized code. 
To facilitate efficient training across millions of instances, the model utilizes Parameter-Efficient Learning (PEL)—specifically Low-Rank Adaptation (LoRA) with a rank of 32 and an alpha of 128—applied over the frozen pre-trained weights. Training is accelerated utilizing PyTorch Fully Sharded Data Parallel (FSDP) with CPU offloading, FlashAttention, and BFloat16 precision, demonstrating that complex topological reasoning can be unlocked purely through data representation and objective alignment rather than architectural modification.

### Core Innovation
InstructGraph is genuinely novel because it entirely abandons the paradigm of using specialized graph neural networks or rigid text heuristics to inject graph topology into LLMs, instead actively exploiting the models' inherent programmatic code-generation capacities to parse raw structural data. Furthermore, it is the first framework to formally define, synthetically generate, and explicitly penalize graph-oriented hallucinations—such as topological conflicts and missing structural edges—using Direct Preference Optimization, pioneering alignment techniques for non-textual structural logic.

### Related Work Positioning
This paper belongs to the intersecting line of research concerning LLMs applied to structured knowledge and graph reasoning.
- It directly builds upon and critiques prompt engineering works like InstructGLM (Ye et al., 2023) and representation fusion methods like GraphLLM (Chai et al., 2023) and Greaselm (Zhang et al., 2022).
- It operates concurrently with competing structured data reasoners such as StructGPT (Jiang et al., 2023) and Symbol-LLM (Xu et al., 2023).
- InstructGraph cleanly differentiates itself from all these works by formulating graphs as executable code sequences to solve the bidirectionality problem (parsing text back into graphs), and uniquely introduces a secondary preference alignment phase dedicated strictly to mitigating topological and factual graph hallucinations.

### Evaluation
- **Datasets**: The framework constructs an aggregate corpus spanning 29 datasets. Prominent subsets include NLGraph (Structure), WebNLG, GenWiki, EventNarrative (Captioning), PathQSP, GrailQA, WebQSP, WikiTQ (Graph QA), Cora, Citeseer, Pubmed, Arxiv, Products (Node Classification), Wikidata, FB15K-237, ConceptNet (Link Prediction), Amazon (Collaborative Filtering), and UIE (Graph Generation). The final sizes are 1,341,885 instruction tuning samples and 85,820 preference alignment samples.
- **Metrics**: Accuracy (ACC), BLEU, Exact Match (EM), Hits@1, F1 Score, and Perplexity (PPL) for the preference evaluation tasks.
- **Baselines**: 
  - GPT-3.5 (Ouyang et al., 2022)
  - GPT-4 (OpenAI, 2023)
  - LLaMA2-7B (Touvron et al., 2023b)
  - Vicuna-7B (Chiang et al., 2023)
- **Superiority Claim**: Under zero-shot and few-shot inference settings, the full InstructGraph framework vastly outperforms equivalently sized open-source models (LLaMA2 and Vicuna) by roughly 38% and generally surpasses the much larger proprietary GPT-4 by an average of 13% across reasoning and generation tasks. Specifically, the method claims massive superiority in graph generation, relation extraction, and strict topological path detection, though it concedes minor performance deficits compared to GPT-4 on a few heavily knowledge-intensive node classification tasks where massive internal pre-trained memory provides an insurmountable baseline advantage.

### Pros & Cons
**Strengths**
- The structured code format verbalizer ingeniously eliminates the primary bottleneck of graph-to-text parsability, seamlessly supporting not just reasoning over graphs, but the generative creation of new, syntactically valid knowledge graphs directly from textual inputs.
- The systematic taxonomy and automated negative sampling of graph hallucinations provides a highly reproducible, domain-agnostic paradigm for applying Direct Preference Optimization to structural modalities, proving that DPO is highly effective beyond standard conversational safety.

**Limitations**
- Because the structured code verbalizer transforms dense multi-dimensional graphs into flattened, sequential text strings, it inherently faces severe context-window limitations, making it prone to truncation or failure when applied to massive, complex, real-world industrial networks.
- Comprehensive architectural scaling experiments were heavily constrained by compute resources; the full optimization pipeline was strictly evaluated on 7B parameter models, while experiments on 13B models were restricted to merely 10% of the training data, leaving scaling laws partially undocumented.

### Future Directions
- Expanding the full-parameter instruction tuning and preference alignment methodology to significantly larger foundation models (well beyond the 13B parameter scale) to establish definitive scaling laws for graph instruction tuning.
- Enhancing the model's performance on both graph-centric and general broad-domain NLP tasks simultaneously, ensuring that aggressive topological preference optimization does not induce catastrophic forgetting of baseline linguistic capabilities.
- Developing context-efficient graph representations, compression algorithms, or explicit memory mechanisms to bypass the token length limitations inherent in the current code-like verbalizer when processing extremely large-scale graphs.