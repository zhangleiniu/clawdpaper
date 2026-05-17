# A Lossless Hierarchical Textual Representation for Knowledge Graph Encoding

Xingyu Zha *College of Computer Science and Technology Nanjing University of Aeronautics and Astronautics* Nanjing, China zhaxingyu@nuaa.edu.cn

Lingxiang Shen *College of Computer Science and Technology Nanjing University of Aeronautics and Astronautics* Nanjing, China shenlingxiang@nuaa.edu.cn

Yang Li *Unmanned Aerial Vehicles Research Institute Nanjing University of Aeronautics and Astronautics* Nanjing, China liyangnuaa@nuaa.edu.cn

Yunlong Zhao\* *College of Computer Science and Technology Nanjing University of Aeronautics and Astronautics* Nanjing, China \*zhaoyunlong@nuaa.edu.cn

*Abstract***—The inherent heterogeneity between graphstructured Knowledge Graphs (KGs) and Large Language Models (LLMs) poses a fundamental challenge in knowledge injection. Existing approaches typically rely on linearizing graphs into linear sequences, which inevitably leads to topology loss by discarding complex structural dependencies. Alternatively, incorporating Graph Neural Networks (GNNs) with dual-encoder architectures introduce additional computational complexity. To address these issues, this paper proposes a Lossless Hierarchical Textual Representation method. Unlike traditional linearization methods, our approach utilizes a traversal-based serialization protocol that encodes graph topology into a structured, YAML-like format. This representation allows LLMs to comprehend and reason over graph structures natively, eliminating the need of external graph encoders. Experimental results on the WebQSP and ExplaGraphs datasets validate the effectiveness and the competitive performance of our proposed method.** 979-8-3315-7797-1/25/\$31.00 ©2025 IEEE 54 2025 International Conference on Machine Learning, Computational Intelligence and Pattern Recognition (MLCIPR) | 979-8-3315-7797-1/25/\$31.00 ©2025 IEEE | DOI: 10.1109/MLCIPR68329.2025.11407382

*Keywords—Large Language Model, Knowledge Graph, Hierarchical Encoding, Graph Serialization*

# I. INTRODUCTION

Integrating Knowledge Graphs (KGs) into Large Language Models (LLMs) is a promising research direction. KGs can provide LLMs with controllable external factual knowledge. thus helping LLMs to avoid model hallucination and ensuring the factual consistency of the generated text [1]. Besides, the topological structure of KGs natively supports complex multihop reasoning and enables dynamic knowledge updating.

However, data modalities have intrinsic contradictions: KGs generally represent complex connections with topological structures, whereas LLMs are built for sequences of text; since the connections in knowledge graphs are diverse, it is impossible for LLMs to process graph data directly. Researchers focus on finding technical solutions to close the above gap, namely as follows:

- *1) Knowledge Verbalization:* The core idea is using designed prompts to turn structured knowledge graph data into text sequences, fact triples become natural language using templates [2], [3], verbalized knowledge goes into the LLM as context, this guides the model to use external facts for reasoning without changing architecture, reduces need for structural modification.
- *2) Dual-Encoder Architectures.* Approach often uses a text encoder for language and a graph encoder like a Graph Neural

Network GNN for structure [4], [5], [6], [7], goal is making the model handle structured KG representations inside a unified semantic space, it does this by a joint training objective aligning both modality representations or by direct fusion, alignment improves retrieval grounding and reasoning consistency.

*3) Parameter-Efficient Fusion.* one strategy inserts a Knowledge Interaction Layer (KIL) inside the LLM layer stack to link external KG reasoning modules [8], another lets text tokens and KG entities deeply interact inside each LLM layer [9], [10], training only these injected modules gives deep knowledge integration while keeping most base parameters frozen, this boosts iteration speed and knowledge update efficiency, it cuts computational cost and lowers risk of catastrophic forgetting seen in full fine tuning.

Although the technical approaches mentioned above each have advantages, they still have clear limitations. Text verbalization loses key topology when complex graph structure becomes linear text, unified representation methods add architectural and training complexity, heterogeneous graph vectors from modules like GNNs can be hard for an LLM to interpret and may add noise to reasoning. The core challenge is encoding graph structure plus semantics with little or no loss inside the plain text view an LLM natively supports, solving this would keep structural fidelity while preserving simplicity and efficiency.

To address these limitations, we propose a Lossless Hierarchical Textual Representation method. Unlike traditional linearization, our framework uses a lightweight coding mechanism to translate the graph into a format LLMs natively understand. Specifically, we designed a traversal-based algorithm that encodes the retrieved subgraph into a structured, YAML-like text. By using indentation to represent hierarchy and special tags for non-tree edges (cycles), this method structurally lossless encodes both topology and semantics into a single view. This allows the model to perceive graph structures directly through self-attention without heavy external encoders. Experiments on two public benchmarks validate the effectiveness and competitive performance of our proposed method.

# II. METHODOLOGY

The core task of the methodology is to achieve a nearlossless conversion of the topological structure and semantic information of knowledge graphs into a text format, which is

This work was supported by the National Science and Technology Major Project 2022ZD0115403.

native for LLM to understand. Specifically, we define lossless as the preservation of all nodal connections and edge attributes present in the knowledge graph.

Overall steps can be divided into the following two stages.

Figure 1. Hierarchical textual coding example.

# *A. Graph Traversal*

To minimize topology loss during the conversion into a sequential format, we first perform a structural decomposition on the input graph .

Formally, for any graph unit = (, ) with node set and edge set centered at node , we start a Breadth First Search (BFS) traversal, this splits the edge set into two subsets:

- Spanning Tree Edges (): These are the edges used to reach new unvisited nodes during BFS, they form the hierarchical backbone of the graph.
- Non-Tree Edges (− ): These edges connect to nodes already visited, they exist in the original graph but stay outside the spanning tree, they often capture complex topology like cycles or cross level jumps.

By separating and − , we transform the complex graph topology into a tree-like structure = (, ) augmented with auxiliary links − . This decomposition serves as the foundation for our subsequent hierarchical serialization.

# *B. Hierarchical Textual Encoding*

Based on the decomposed edge sets, we systematically map the topological information into a structured, YAML-like text format. The encoding algorithm utilizes a recursive strategy to traverse the structure.

For edges in , the algorithm employs a Depth-First Search (DFS) strategy starting from the root. Whenever traversing a tree edge (, ) , the system generates a new, indented level in the text output. This level is marked with a " relation:" tag to specify the edge's attribute, followed by a

recursive call to encode the target node w. We use indentation primarily to denote the parent-child relationships, forming the main visual backbone of the graph structure.

For edges in − , we use a non-recursive, flat processing method to avoid infinite loops in the text. These edges are listed as additional attributes of the current node, grouped under a # Hidden relations: comment header. This tag uniformly handles complex connections that do not belong to the main hierarchy, including cycles (edges pointing back to ancestors), cross-branch links (pointing to different main branches), and upward or sibling links (pointing to "uncle" or sibling nodes).

Finally, we apply this verbalization process to all graph units. The individual descriptions are concatenated to form the final unified hierarchical text prompt ℎ. The formulation is defined as follows:

$$D_{graph} = \bigoplus_{g_v \in \mathcal{G}} \operatorname{Encode}(g_v) \tag{1}$$

where denotes the collection of input graphs, Encode(⋅) represents the hierarchical coding process described above, and ⨁ denotes the string concatenation operation.

A specific example of the hierarchical coding is shown in Figure 1. We use indentation to show hierarchy and parent child relationships in the graph. For instance, in the text output on the right, Node 1 and Node 2 sit one level under ROOT as sibling nodes. Subsequently, Node 1.1 is indented under Node 1 showing their parent child link, this chain builds the main backbone of the graph structure.

We also use the "# Hidden relations:" tag to mark complex connections, edges not in the main hierarchical structure all get this tag inside the source node description, the "# Hidden relations: " tag covers four common complex connection types including:

- Cycles: such as the relation Relation C, node Node 1.1 points back to its ancestor ROOT. This forms a closed loop in the graph.
- Cross-Branch Links: such as the relation Relation D, node Node 1.1 points to a node in another main branch, Node 2.1.
- Upward Links: such as the relation Relation I, a deeplevel node Node 2.1.2 points to its uncle node Node 2.2, which is the sibling of its parent node.
- Sibling Links: such as the relation Relation L, where a child node of the root Node 2.3 points to its sibling node Node 1.

By annotating all non-tree edges as additional attributes of their source nodes, our method achieves a lossless encoding of the original graph's topology while maintaining a clear, LLMfriendly text structure. Algorithm 1 presents a brief pseudocode of the core encoding logic, illustrating the specific procedure for traversing tree edges and buffering hidden relations.

# III. EXPERIMENTS

TABLE I. DATASET STATISTICS: THE AVERAGE NUMBER (#) OF GRAPHS,NODES, EDGES, AND TOKENS.

| Datasets    | #<br>Graphs | #<br>Nodes | #<br>Edges | #<br>Tokens | Evaluation<br>Metric |
|-------------|-------------|------------|------------|-------------|----------------------|
| WebQSP      | 4,700       | 1370.89    | 4252.37    | 100,627     | hit@1                |
| ExplaGraphs | 2,766       | 5.17       | 4.25       | 1,396       | Acc                  |

To verify the effectiveness of our proposed method, we test on two public datasets from the GraphQA benchmark [11]: WebQSP and ExplaGraphs. Table I shows the statistics of these datasets. Detailed descriptions of these two datasets are as follows:

- WebQSP (WebQuestionsSP) [12], [13]: WebQSP is a large-scale, multi-hop knowledge graph question answering dataset from Freebase. The hit@1 metric is used to evaluate the accuracy of the first returned answer.
- ExplaGraphs [14]: ExplaGraphs is an explanatory graph question answering dataset focused on commonsense reasoning, using accuracy as the evaluation metric.

## *A. Experimental Setup*

To evaluate our method practically, we integrated the proposed representation into a lightweight reasoning pipeline. While encoding whole Knowledge Graphs is not feasible, we use a semantic retrieval module [8] to get a compact context subgraph relevant to the user query. Furthermore, we use Low-Rank Adaptation (LoRA) [15] to efficiently adapt the LLM to our specific YAML-like structure. This injects a small set of trainable parameters into the attention mechanism, guiding the model to parse the hierarchical syntax without full fine tuning cost. For implementation, we utilized the AdamW optimizer with a learning rate of 1e-5 and a batch size of 2. The LoRA rank was set to 8 with a scaling factor of 16, and the maximum sequence length was restricted to 1024 tokens, the depth of the retrieval module was set to Top-2.

We use the Llama2-7b-hf model [16] as the base language model for our experiments. In the subgraph retrieval stage, we use the SentenceBERT [17] model to generate embedding vectors for the text and queries. We also designed three variants to isolate the contribution of each module:

- w/o Hierarchical Text: This variant flattens the subgraph into unstructured plain text. Comparing this against our full model allows us to quantify the impact of topology loss caused by traditional linearization.
- w/o LoRA Tuning: Here, we freeze the base LLM and rely solely on the prompt. This zero-shot setting verifies whether the model needs specific tuning to grasp the complex graph structure.
- w/o Retrieval: Instead of semantic retrieval, this baseline uses random sampling to extract nodes. This simulates low-quality context to validate the importance of precise subgraph extraction.

To ensure the stability and reliability of the experimental results, each experimental configuration was run independently 3 times with different random seeds, and the average value was taken.

#### *B. Experimental Results*

**Performance Comparison with Competitive Methods**. To evaluate our proposed approach, we benchmarked it against diverse baselines on the WebQSP and ExplaGraphs datasets. Detailed results are presented in Table II. For the WebQSP dataset, we report Hit@1 as the primary evaluation metric, we also calculated F1 Score and Recall to provide a comprehensive analysis. For the ExplaGraphs dataset, we report Accuracy.

As illustrated in the table, our method consistently achieves superior performance. When compared to standard RAG methods that rely on flattened text (e.g., BM25 and E5-Base), our hierarchical representation demonstrates a clear advantage . This confirms that simple linearization leads to information loss, whereas preserving topological dependencies via structured coding is critical for reasoning.

Furthermore, our approach outperforms competitive methods that utilize heavy external graph encoders. On the WebQSP dataset, we achieved a Hit@1 score of 75.70%, surpassing G-Retriever (68.08%) and GRAG (68.98%) by margins of 7.62% and 6.72%, respectively. This significant improvement indicates that LLMs can natively handle complex graph reasoning when provided with a lossless text representation, effectively eliminating the need for computationally expensive external graph modules.

Notably, our method achieves this performance using only 4.2M trainable parameters (via LoRA), whereas the GNN-based GRAG requires approximately 39.9M parameters. This means our approach effectively outperforms these baselines while incurring only 10.5% of the parameter overhead of comparable dual-view models.

TABLE II. EXPERIMENTAL RESULTS OF THE PROPOSED METHOD AND BASELINE MODELS ON THE GRAPHQA BENCHMARK. **BOLD** NUMBERS INDICATE THE BEST PERFORMANCE AMONG ALL MODELS.

|                  |             | 𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐄𝐡𝐡𝐬𝐬 |        |       |
|------------------|-------------|------------------------|--------|-------|
| Model            | F1<br>Score | Hit@1                  | Recall | Acc   |
| BM25             | 29.99       | 42.87                  | 28.79  | 60.11 |
| MiniLM-L12-v2    | 34.85       | 47.30                  | 32.89  | 60.11 |
| LaBSE            | 32.80       | 44.96                  | 31.26  | 60.11 |
| mContriever-Base | 31.72       | 44.53                  | 30.47  | 58.66 |
| E5-Base          | 34.21       | 47.05                  | 32.54  | 60.11 |
| G-Retriever      | 46.74       | 68.08                  | 45.79  | 88.25 |
| GRAG             | 48.53       | 68.98                  | 47.79  | 90.07 |
| Our Method       | 53.38       | 75.70                  | 54.65  | 90.79 |

**Ablation Study**. To validate the independent contributions of each key module, We run an ablation study on WebQSP to show each module separate impact. Results are shown in Table III, here we mainly focus on the primary metric Hit@1.

When we removed the subgraph retrieval module, the results show that Hit@1 metric dropped to 64.31%, resulting in a performance decrease of 15.05%. This highlights that accurately finding relevant knowledge from the question is a needed prerequisite for the whole framework to work effectively.

Replacing the core hierarchical coding with flattened text (w/o Hierarchical Text) drops model performance sharply, results show that the Hit@1 metric made an 18.61% decrease , falls from 75.70% to 61.61%. This shows that linearizing graph structures destroys topological information, but our hierarchical format effectively preserves these dependencies for the LLM.

After removing the LoRA tuning module (w/o LoRA Tuning), model's performance almost completely collapsed. Its Hit@1 metric reached only 16.58%. The result shows without LoRA tuning module, even provided with our hierarchical representation, it is hard for the model to understand the underlying topological logic or the usage of the knowledge graph structure.

TABLE III. ABLATION STUDY ON WEBQSP. ∆ REPRESENTS THE CHANGE IN HIT@1 PERFORMANCE.

| Setting               | Hit@1 | ∆𝑷𝑷𝑷𝑷𝑷𝑷𝑷𝑷 |  |
|-----------------------|-------|-----------|--|
| Full Model            | 75.70 | −         |  |
| w/o Retrieval         | 64.31 | ↓ 15.05%  |  |
| w/o Hierarchical Text | 61.61 | ↓ 18.61%  |  |
| w/o LoRA Tuning       | 16.58 | ↓ 78.10%  |  |

**Efficiency Analysis.** We also analyzed the computational efficiency of the proposed framework. Results show that our method requires fewer trainable parameters (4.2M) compared to the GNN-based baseline GRAG (approximately 39.9M). The encoding algorithm operates with a linear time complexity of (|| + ||), requiring only two lightweight traversals (BFS and DFS) without complex matrix multiplications.

Furthermore, regarding context length, the hierarchical YAML-like format reduces redundancy compared to flattened triples on WebQSP. This ensures that the input sequence length remains within a reasonable range, allowing the model to process subgraph information efficiently without exceeding typical context window constraints.

It is worth noting that on simple graphs like ExplaGraphs, our hierarchical representation has a small token overhead compared to the flat triple format. This is expected because explicit structural markers needed to preserve topology outweigh compression benefits when node degrees are low. However, this small increase is computationally negligible given the LLM context window. It allows the model to clearly perceive the graph structure, which is critical for reasoning accuracy. Table IV shows average token usage across different graph representations.

TABLE IV. THE AVERAGE NUMBER (#) OF TOKENS OF DIFFERENT ENCODING METHODS.

| Dataset     | #Original<br>Graph | #Flat Triples | # Hierarchical<br>(Ours) |
|-------------|--------------------|---------------|--------------------------|
| WebQSP      | 100,627            | 6,252.81      | 2577.81                  |
| ExplaGraphs | 1,396              | 21.63         | 32.43                    |

# IV. CONCLUSION

In this paper, we revisited the fundamental challenge of integrating Knowledge Graphs with Large Language Models. Rather than accepting the "topology loss" inherent in traditional linearization or resorting to the high computational cost of external graph encoders, we proposed a Lossless Hierarchical Textual Representation.

By translating both structure and semantics of knowledge graphs into a native, code-like format, we demonstrated that LLMs can perceive and reason over topological data directly. Experimental results confirm that this lightweight approach is not merely a compromise; it outperforms competitive baselines while requiring only about 10% of the trainable parameters typically needed by GNN-based methods.

This leads us to a significant conclusion: effective graph reasoning in LLMs may not require heavier architectures, but rather, better data representation. Future work will focus on optimizing the efficiency of this encoding algorithm and exploring mechanisms to dynamically adjust the generated text structure based on the complexity of user queries.

#### ACKNOWLEDGMENT

This work was supported by the National Science and Technology Major Project 2022ZD0115403.

#### REFERENCES

- [1] S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang, and X. Wu, "Unifying Large Language Models and Knowledge Graphs: A Roadmap," *IEEE Trans. on Knowl. and Data Eng.*, vol. 36, no. 7, pp. 3580–3599, July 2024, doi: 10.1109/TKDE.2024.3352100.
- [2] J. Jiang, K. Zhou, Z. Dong, K. Ye, W. X. Zhao, and J.-R. Wen, "StructGPT: A General Framework for Large Language Model to Reason over Structured Data," Oct. 23, 2023, *arXiv*: arXiv:2305.09645. doi: 10.48550/arXiv.2305.09645.
- [3] J. Sun *et al.*, "Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph," presented at the The Twelfth International Conference on Learning Representations, Oct. 2023. Accessed: July 07, 2025. [Online]. Available: https://openreview.net/forum?id=nnVO1PvbTv
- [4] X. Tan *et al.*, "Struct-X: Enhancing Large Language Models Reasoning with Structured Data," arXiv.org. Accessed: July 21, 2024. [Online]. Available: https://arxiv.org/abs/2407.12522v1
- [5] L. Yao, C. Mao, and Y. Luo, "KG-BERT: BERT for Knowledge Graph Completion," *ArXiv*, Sept. 2019, Accessed: Nov. 02, 2024. [Online]. Available: https://www.semanticscholar.org/paper/KG-BERT%3A-BERT-for-Knowledge-Graph-Completion-Yao-Mao/31184789ef4c3084af930b1e0dede3215b4a9240
- [6] P. Ke *et al.*, "JointGT: Graph-Text Joint Representation Learning for Text Generation from Knowledge Graphs," June 19, 2021, *arXiv*: arXiv:2106.10502. doi: 10.48550/arXiv.2106.10502.
- [7] H. Zhang *et al.*, "KoGNER: A Novel Framework for Knowledge Graph Distillation on Biomedical Named Entity Recognition," Mar. 19, 2025, *arXiv*: arXiv:2503.15737. doi: 10.48550/arXiv.2503.15737.
- [8] Y. Hu, Z. Lei, Z. Zhang, B. Pan, C. Ling, and L. Zhao, "GRAG: Graph Retrieval-Augmented Generation," in *Findings of the Association for Computational Linguistics: NAACL 2025*, L. Chiruzzo, A. Ritter, and L. Wang, Eds., Albuquerque, New Mexico: Association for Computational Linguistics, Apr. 2025, pp. 4145–4157. doi: 10.18653/v1/2025.findingsnaacl.232.
- [9] Z. Chai *et al.*, "GraphLLM: Boosting Graph Reasoning Ability of Large Language Model," Oct. 09, 2023, *arXiv*: arXiv:2310.05845. doi: 10.48550/arXiv.2310.05845.
- [10] T. Ao *et al.*, "LightPROF: A Lightweight Reasoning Framework for Large Language Model on Knowledge Graph," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 39, no. 22, Art. no. 22, Apr. 2025, doi: 10.1609/aaai.v39i22.34510.
- [11] X. He *et al.*, "G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering," May 27, 2024, *arXiv*: arXiv:2402.07630. doi: 10.48550/arXiv.2402.07630.
- [12] W. Yih, M. Richardson, C. Meek, M.-W. Chang, and J. Suh, "The Value of Semantic Parse Labeling for Knowledge Base Question Answering," in *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, K. Erk and N. A. Smith, Eds., Berlin, Germany: Association for Computational Linguistics, Aug. 2016, pp. 201–206. doi: 10.18653/v1/P16-2033.
- [13] L. Luo, Y.-F. Li, G. Haffari, and S. Pan, "Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning," Feb. 24, 2024, *arXiv*: arXiv:2310.01061. doi: 10.48550/arXiv.2310.01061.

- [14] S. Saha, P. Yadav, L. Bauer, and M. Bansal, "ExplaGraphs: An Explanation Graph Generation Task for Structured Commonsense Reasoning," in *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, M.-F. Moens, X. Huang, L. Specia, and S. W. Yih, Eds., Online and Punta Cana, Dominican Republic: Association for Computational Linguistics, Nov. 2021, pp. 7716–7740. doi: 10.18653/v1/2021.emnlp-main.609.
- [15]E. J. Hu *et al.*, "LoRA: Low-Rank Adaptation of Large Language Models," Oct. 16, 2021, *arXiv*: arXiv:2106.09685. doi: 10.48550/arXiv.2106.09685.
- [16] T. Wolf *et al.*, "Transformers: state-of-the-art natural language processing," in *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, Online: Association for Computational Linguistics, 2020, pp. 38–45. doi: 10.18653/v1/2020.emnlp-demos.6.
- [17] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," Aug. 27, 2019, *arXiv*: arXiv:1908.10084. doi: 10.48550/arXiv.1908.10084.