# Boosting with Fewer Tokens: Multi-Query Optimization for LLMs Using Node Text and Neighbor Cues

### Quick Facts
- **Task**: Node classification and link prediction on text-attributed graphs (TAGs)
- **Category**: Multi-Query Optimization (MQO) / Graph Mining / Large Language Models
- **Contribution Type**: Method
- **Keywords**: Multi-query optimization, Graph mining, Large language models, Token pruning, Query boosting

### Research Gap
Existing approaches that use Large Language Models (LLMs) as direct predictors for graph mining tasks incur prohibitive token costs by uniformly appending neighbor text to all node queries, yet current Multi-Query Optimization (MQO) strategies typically require white-box model access and fail to exploit the unique structural dependencies of graph data. 

### Proposed Method

**High-Level Intuition**
Using Partial Information Decomposition from information theory, the authors identify that query nodes fall into two categories: "saturated" nodes, where the node's own text attributes contain all necessary information for accurate classification, and "non-saturated" nodes, which genuinely require unique or synergistic information from neighboring nodes. To resolve the tension between token cost and predictive accuracy, this framework systematically prunes neighbor text from saturated nodes to save resources, while actively boosting the context of non-saturated nodes by injecting low-token, high-signal pseudo-labels generated from the successful execution of preceding neighboring queries.

**Step-by-Step Pipeline**
The proposed workflow operates as a plug-and-play framework applied sequentially to a batch of unexecuted node queries within a text-attributed graph (TAG):

1. **Surrogate Model Preprocessing**: Before interacting with the LLM, a lightweight surrogate multi-layer perceptron (MLP) classifier is trained on a small subset of labeled nodes using Bag-of-Words features derived from node text. Concurrently, a subset of nodes is queried against the LLM to statistically capture the LLM's inherent category biases (i.e., mapping which classes the LLM is historically prone to misclassify).
2. **Text-Inadequacy Scoring**: For every unlabeled query node, the surrogate classifier predicts a category probability distribution to calculate predictive entropy. This entropy is combined with the LLM category bias score using a trained linear regression model to output a singular "text-inadequacy" score for the node. 
3. **Token Pruning (Budget Allocation)**: All query nodes are ranked in ascending order based on their text-inadequacy scores. Lower scores indicate "saturated" nodes. Based on a user-defined token budget, the system identifies a threshold percentage and entirely omits the neighbor text from the prompts of the top-ranked saturated queries, preserving tokens.
4. **Candidate Selection via Query Scheduling**: For the remaining "non-saturated" queries, the system groups them into iterative execution rounds. A candidate set is selected based on the density of available neighbor pseudo-labels and the absence of conflicting labels among those neighbors. If no queries meet strict inclusion criteria, the thresholds are incrementally relaxed.
5. **Iterative Query Boosting**: The candidate queries are processed by the LLM. The predicted outputs (pseudo-labels) are formally appended to the global labeled set. 
6. **Dynamic Context Enrichment**: As the execution rounds proceed, unexecuted queries continuously refresh their neighbor text. Instead of relying purely on heavy raw neighbor text, these prompts are appended with the newly established pseudo-labels from earlier rounds, allowing the network to propagate homophilic signals across the graph layout at almost zero extra token cost.

**Mathematical Foundation**
- Single-query prediction: $\hat{y}_i = \text{LLM}(t_i, \mathcal{N}_i; prompt)$
- Multi-query optimization objective: $\pi^* = \arg\max_{\pi} \sum_{v_i \in \mathcal{V}_Q} \mathbf{1}(y_i = \hat{y}_i)$
- Token budget constraint: $\sum_{v_i \in \mathcal{V}_Q} \text{Tokens}(\pi \circ v_i) \le B$
- Information gain from neighbor text: $\mathrm{IG}^{\mathcal{N}_i} = I(t_i, \mathcal{N}_i; y_i) - I(t_i; y_i) = U(\mathcal{N}_i \setminus t_i; y_i) + S(t_i, \mathcal{N}_i; y_i)$
- Entropy of category probability distribution (surrogate): $H(\mathbf{p_i}) = H(f_{\theta_1^*}(x_i)) = H(p_{i,1}, \dots, p_{i,K})$
- Inadequacy from LLM category bias: $b_i = \mathbf{p_i} \times \mathbf{w}^{\mathrm{T}}$
- Overall text-inadequacy measure: $D(t_i) = g_{\theta_2^*}(H(\mathbf{p_i}) \parallel b_i)$

### Model / Architecture
The core architecture is not a standalone neural network, but rather a dual-strategy prompt optimization framework layered over existing black-box or white-box LLMs (e.g., GPT-3.5, GPT-4o-mini, instructGLM). 
- The framework introduces a **Token Pruning Module**, which integrates a lightweight surrogate MLP classifier and a linear regression combiner to evaluate prompt saturation without invoking the expensive LLM.
- The framework also introduces a **Query Boosting Scheduler**, an algorithmic module that dictates the temporal order of LLM API calls. 
- **Novel components**: The framework replaces static, uniform prompt generation routines with a dynamic prompt compiler. The prompt compiler specifically changes the input configuration on a per-node basis, stripping $\mathcal{N}_i$ (neighbor text) from prompts with low $D(t_i)$, and actively writing $y_j$ (pseudo-labels) into the $\mathcal{N}_i$ of delayed queries.

### Core Innovation
This paper pioneers the first graph-tailored Multi-Query Optimization (MQO) strategy for black-box LLMs, replacing naive, uniform prompt construction with an adaptive system governed by information-theoretic saturation. It introduces a mechanism to dynamically allocate token budgets across nodes by pruning redundant neighbor text, while utilizing topological graph scheduling to propagate high-signal, low-cost pseudo-labels sequentially.

### Related Work Positioning
This paper positions itself at the intersection of "LLMs as Predictors" on graphs and Multi-Query Optimization (MQO):
- It builds directly upon standard "LLMs as predictors" literature such as Chen et al. (2023) and Huang et al. (2024), which established the utility of appending neighbor texts to node queries, as well as Similarity-based Neighbor Selection (SNS) by Li et al. (2024).
- It references concurrent MQO systems for LLMs, such as PagedAttention (Kwon et al., 2023) and HydraGen (Juravsky et al., 2024), which optimize shared prefixes and memory bandwidth.
- It differentiates itself by operating entirely at the prompt engineering and scheduling level—requiring zero white-box model access to KV caches—and by explicitly leveraging the homophilic and topological properties unique to graph datasets.

### Evaluation
- **Datasets**: Cora (2,708 nodes, citation), Citeseer (3,186 nodes, citation), Pubmed (19,717 nodes, citation), Ogbn-Arxiv (169,343 nodes, citation), Ogbn-Products (2,449,029 nodes, co-purchase).
- **Metrics**: Classification Accuracy (%), Link Prediction Accuracy (%), and Potentially Reducible Tokens.
- **Baselines**: 
  - Vanilla zero-shot (Chen et al., 2023)
  - 1-hop random (Chen et al., 2023)
  - 2-hop random (Chen et al., 2023)
  - Similarity-based Neighbor Selection (SNS) (Li et al., 2024)
- **Superiority Claim**: The proposed joint framework outperforms the baseline methods in accuracy while simultaneously reducing the token cost by 20% on text-attributed node classification and link prediction tasks. It explicitly demonstrates superiority over random token pruning under strict token budget constraints across varying LLM scales (GPT-3.5 and GPT-4o-mini).

### Pros & Cons
**Strengths**
- The framework is grounded in a robust, information-theoretic foundation (Partial Information Decomposition), mathematically justifying why indiscriminate neighbor text inclusion wastes tokens and often introduces noise for saturated nodes.
- The dual token pruning and query boosting strategies are highly versatile and plug-and-play; they can be integrated into virtually any existing LLM-on-graph pipeline (including instruction-tuned methods) without requiring internal model alterations or access.

**Limitations**
- The text-inadequacy calculation relies on training a surrogate classifier, which necessitates an initial pool of labeled node data. This partially undermines the "training-free, zero-shot" appeal typically associated with the LLM-as-predictor paradigm.
- The query boosting strategy suffers in massive, sparsely interconnected sample sets (e.g., querying 1,000 random nodes out of a 2.4 million node graph), as the probabilistic rarity of immediate neighbors being queried prevents successful pseudo-label propagation.
- The current empirical text-inadequacy heuristic produces only a modest numerical disparity between structurally saturated and non-saturated nodes, suggesting the scoring mechanism is somewhat rudimentary.

### Future Directions
- Extend the token pruning and query boosting strategies to handle graph-level tasks (e.g., graph classification) by developing methods to filter out irrelevant subgraph tokens dynamically.
- Refine the text-inadequacy calculation mechanism to increase its discriminative power, potentially by leveraging direct classification output probabilities from accessible white-box LLMs rather than relying purely on an MLP surrogate.
- Investigate alternative pseudo-label propagation techniques for environments with extremely sparse query interconnectedness, where immediate topological overlaps are rare.