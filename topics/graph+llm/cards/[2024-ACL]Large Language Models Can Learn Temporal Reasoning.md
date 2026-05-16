# Large Language Models Can Learn Temporal Reasoning

### Quick Facts
- **Task**: Language-based Temporal Reasoning (Question Answering)
- **Category**: Natural Language Processing, Large Language Models, Knowledge Graphs
- **Contribution Type**: Method / Dataset
- **Keywords**: Temporal Reasoning, Temporal Graphs, Large Language Models, Chain-of-Thought, Data Augmentation

### Research Gap
Existing large language models frequently fail at complex temporal reasoning tasks because current mitigation strategies (such as prompt tuning, standard instruction tuning, or simple few-shot in-context learning) either ignore or fail to explicitly model the intrinsic nature of temporal logic. Specifically, prior work relies directly on reasoning over unstructured text contexts, missing the need for a latent, structured timeline representation (a temporal graph) that aligns entities, relations, and timestamps to ground the models' logical deductions. 

### Proposed Method

**High-Level Intuition**
To perform temporal reasoning effectively, humans typically extract events from a text and mentally align them onto a timeline to understand patterns like ordering, duration, and simultaneity. The proposed framework, TG-LLM, mimics this cognitive process by decomposing the temporal reasoning task into two distinct phases. First, the framework explicitly translates the unstructured textual context into a structured, latent representation known as a Temporal Graph (TG). Second, it guides the language model to perform deliberate logic-based reasoning over this structured graph instead of the chaotic original text, simultaneously injecting external mathematical calculations and commonsense knowledge to enforce rigorous, grounded logical steps. 

**Step-by-Step Pipeline**
The TG-LLM pipeline encompasses a comprehensive data generation, processing, and training workflow:

1. **Synthetic Dataset Generation (TGQA)**: The researchers first build a fully controllable synthetic dataset by extracting event subgraphs from the YAGO11k knowledge graph. Entities are anonymized to prevent LLM data leakage. Using GPT-3.5, the subgraphs are translated into natural language stories. Rule-based Python scripts generate specific question-answer pairs covering various temporal reasoning types (e.g., sequencing, duration, simultaneity). A semi-automatic verification process uses an LLM to flag potentially misaligned story-graph pairs for manual review.
2. **Entity, Relation, and Temporal Information Extraction**: Given an input story and a question, the framework uses rule-based parsing or GPT-3.5 to extract the relevant entities and relations. It then identifies and normalizes all valid temporal expressions present in the text, converting them into structured time points.
3. **Text-to-TG Translation**: The input text is translated into an explicit timeline where events are strictly aligned with their entities, relations, and specific start and end times. This is done by organizing events into a chronological list, which explicitly separates the start time and end time of any single ongoing event to prevent the model from ignoring event durations. 
4. **External Knowledge Injection**: Because language models struggle with arithmetic (e.g., calculating the gap between two years), external mathematical knowledge is explicitly calculated and injected into the prompt. This includes exact durations, time gaps between timestamps, and relative numerical orderings (e.g., $1918 - 1916 = 2$, $2 < 6 < 23 < 35$).
5. **Chain-of-Thought (CoT) Bootstrapping**: To generate high-quality intermediate reasoning steps for training, the pipeline tasks GPT-3.5 to generate multiple CoT reasoning paths for each training sample. Paths leading to incorrect final answers are discarded. The remaining valid paths are sampled using a weighted contrastive learning score that actively balances the likelihood of generating the correct answer (usefulness) with a plausibility growth metric (diversity).
6. **Graph Data Augmentation**: To prevent the model from merely memorizing facts and to ensure robust logical learning, the training temporal graphs are perturbed. Irrelevant edges (events not needed for the question) are randomly removed, and relation synonyms are swapped in. Additionally, global semantic shifts are applied by mapping all entity names to random alternatives and shifting all timestamps by a uniform global offset. 
7. **Two-Stage Supervised Fine-Tuning (SFT)**: The target LLM is fine-tuned sequentially. First, it is trained to reliably perform the Text-to-TG translation. Then, it is trained to take that generated Temporal Graph (plus external knowledge) and perform deliberate Chain-of-Thought reasoning to arrive at a final answer.

**Mathematical Foundation**
- Bootstrapped CoT sampling probability: $P_{sample}(c_k) = \operatorname{softmax}(score(c_k))$
- Contrastive scoring function: $score(c_k) = \log P\left(a^* \mid q^{\dagger}, c_k\right) + \gamma G\left(c_k\right)$
- Plausibility growth (diversity penalty): $G\left(c_{k}\right) = \log \frac{P\left(a^{*} \mid q^{\dagger}, c_{k}\right)}{\bar{P}_{\left\{a' \in A'\right\}}\left(a' \mid q^{\dagger}, c_{k}\right)}$
- Normalized generation probability: $\log P\left(a \mid q^{\dagger}, c_{k}\right) = \frac{1}{|a|} \sum_{l}^{|a|} \log P\left(t_{l} \mid q^{\dagger}, t_{< l}\right)$
- Disturbance by removing irrelevant edges: $F_{irr} \in \{F : P(c|g_{\backslash \{F\}}, e, q) \approx P_0\}_{F \in g}$
- Disturbance by relation synonym replacement: $F' \in \{ f_R(F) : P(c|f_R(g), e, q) \approx P_0 \}_{F \in g}$
- Disturbance by global entity and time mapping: $g' = f_T(f_E(g)), \ e' = f_T(e), \ q' = f_T(f_E(q)), \ c' = f_T(f_E(c)), \ a' = f_T(f_E(a))$

### Model / Architecture
- **Model type and variant**: The core experiments utilize the Llama-2 foundation model family (specifically Llama2-7B, Llama2-13B, and Llama2-70B). The primary proposed model is based on Llama2-13B.
- **Key components and how they interact**: The base parameters of the language model remain frozen while Low-Rank Adaptation (LoRA) is utilized to achieve parameter-efficient fine-tuning. 
- **Novel components**: The architecture modifications consist of injecting two distinct LoRA adapters equipped with selectors into the base Llama-2 model. The first adapter is strictly responsible for Text-to-TG translation, mapping natural language stories to aligned chronologies. The second adapter is strictly responsible for Temporal Graph Reasoning, generating the augmented Chain-of-Thought paths from the graph. These adapters are trained in parallel to optimize efficiency, but during inference, they are executed strictly in sequence.

### Core Innovation
The fundamental innovation is decoupling information extraction from logical derivation in language models by establishing an intermediate, explicitly readable structured representation—the Temporal Graph. Furthermore, the paper introduces a unique contrastive-learning-based Chain-of-Thought bootstrapping technique paired with specialized graph data augmentations (such as global time shifting) that force the LLM to learn underlying temporal logic rather than memorizing entity-time co-occurrences.

### Related Work Positioning
- **Directly preceding papers**: This work builds upon time-aware pre-training methods (Rosin et al., 2022; Pereira, 2022) and symbolic reasoning over temporal knowledge graphs (Yang et al., 2022; Xiong et al., 2023). It also leverages CoT distillation techniques (Wang et al., 2023).
- **Concurrent or competing approaches**: Recently introduced temporal reasoning benchmarks and instruction-tuning baselines, specifically TimeBench (Chu et al., 2023), TempReason (Tan et al., 2023a), and TimeQA (Chen et al., 2021). 
- **Differentiation**: While concurrent works attempt to teach temporal reasoning by feeding language models raw text and standard task instructions, this paper uniquely forces the model to construct a rigid, logical intermediate state (a graph timeline) and applies dynamic structural perturbations to the graph to explicitly guarantee the learning of robust logical rules. 

### Evaluation
- **Datasets**: 
  - *TGQA*: A newly proposed synthetic dataset derived from YAGO11k (400 train, 100 validation, 100 test samples).
  - *TimeQA* (Chen et al., 2021): Sourced from Wikipedia containing both Easy and Hard difficulty modes.
  - *TempReason* (Tan et al., 2023a): Sourced from Wikipedia, spanning three relation levels (Time-Time, Time-Event, Event-Event).
- **Metrics**: 
  - Token-level F1 Score
  - Exact Match (EM)
  - Perplexity-based Accuracy (Acc): A metric introduced to evaluate LLMs more fairly by selecting the candidate answer from a defined set that yields the lowest model perplexity, mitigating arbitrary free-form generation formatting issues.
- **Baselines**:
  - T5-base and T5-large (Raffel et al., 2020)
  - Temp-T5 (Tan et al., 2023a)
  - REMEMO-base and REMEMO-large (Kynoch et al., 2023)
  - GPT-3.5 (OpenAI, 2022) utilizing ICL-SP and ICL-CoT
  - GPT-4 (OpenAI, 2023) utilizing ICL-SP and ICL-CoT
  - Llama2-7B, Llama2-13B, Llama2-70B (Touvron et al., 2023b) utilizing varied setups (ICL-SP, ICL-CoT, SFT-SP, SFT-CoT)
- **Superiority Claim**: The proposed TG-LLM framework (operating on the relatively small Llama2-13B) significantly outperforms comparable open-source models and matches or heavily exceeds the zero-shot and few-shot reasoning performance of GPT-4 across both Exact Match and F1 metrics on all difficulty levels of TGQA, TimeQA, and TempReason, particularly thriving when questions demand complex event-event relational logic (e.g., hard-mode TimeQA).

### Pros & Cons
**Strengths**
- The separation of reasoning into Text-to-Graph translation and Graph-based reasoning creates a highly interpretable pipeline where researchers can easily identify whether a failure stems from poor reading comprehension (missing the event) or poor logic (failing to sequence correctly).
- The contrastive learning scoring mechanism for CoT bootstrapping successfully mitigates the homogenization of reasoning paths often seen in Best-of-N sampling, preserving critical diversity in the training data distribution.

**Limitations**
- The framework currently excels at explicit temporal relations but is poorly adapted to implicit temporal commonsense reasoning (e.g., determining that "going on a vacation" inherently takes longer than "going for a walk" when explicit start and end timestamps are totally absent).
- The semi-automatic verification pipeline used during the dataset construction and the Text-to-TG alignment heavily relies on prompting an external model (GPT-3.5) for quality control, introducing a potential bottleneck of inherited LLM hallucinations into the ground-truth annotations.

### Future Directions
- Extending the framework's graph-based deliberate reasoning paradigm beyond standard deductive question answering to tackle more complex logic tasks, such as inductive reasoning (generalizing temporal rules) and abductive reasoning (inferring missing past events from current states).
- Developing mechanisms to explicitly integrate temporal commonsense into the context to solve purely implicit temporal logic problems without timestamps.
- Simulating interactive environments where the language model can receive automated, rule-based feedback on generated temporal graphs (e.g., penalizing a generated timeline where a biological entity's lifespan arbitrarily exceeds 150 years) to enable reinforcement learning, rather than relying strictly on supervised fine-tuning.