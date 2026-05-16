# GraphTool-Instruction: Revolutionizing Graph Reasoning in LLMs through Decomposed Subtask Instruction

Rongzheng Wang wangrongzheng@std.uestc.edu.cn University of Electronic Science and Technology of China Chengdu, China

Shuang Liang\* shuangliang@uestc.edu.cn University of Electronic Science and Technology of China Chengdu, China

Qizhi Chen 202311081625@std.uestc.edu.cn University of Electronic Science and Technology of China Chengdu, China

### Jiasheng Zhang

zjss12358@std.uestc.edu.cn University of Electronic Science and Technology of China Chengdu, China

#### Abstract

Large language models (LLMs) have been demonstrated to possess the capabilities to understand fundamental graph properties and address various graph reasoning tasks. Existing methods fine-tune LLMs to understand and execute graph reasoning tasks by specially designed task instructions. However, these Text-Instruction methods generally exhibit poor performance. Inspired by tool learning, researchers propose Tool-Instruction methods to solve various graph problems by special tool calling (e.g., function, API and model), achieving significant improvements in graph reasoning tasks. Nevertheless, current Tool-Instruction approaches focus on the tool information and ignore the graph structure information, which leads to significantly inferior performance on small-scale LLMs (less than 13B). To tackle this issue, we propose GraphTool-Instruction, an innovative Instruction-tuning approach that decomposes the graph reasoning task into three distinct subtasks (i.e., graph extraction, tool name identification and tool parameter extraction), and design specialized instructions for each subtask. Our GraphTool-Instruction can be used as a plug-and-play prompt for different LLMs without fine-tuning. Moreover, building on GraphTool-Instruction, we develop GTools, a dataset that includes twenty graph reasoning tasks, and create a graph reasoning LLM called GraphForge based on Llama3-8B. We conduct extensive experiments on twenty graph reasoning tasks with different graph types (e.g., graph size or graph direction), and we find that GraphTool-Instruction achieves SOTA compared to Text-Instruction and Tool-Instruction methods. Fine-tuned on GTools, GraphForge gets further improvement of over 30% compared to the Tool-Instruction enhanced GPT-3.5-turbo, and it performs comparably to the high-cost GPT-4o. Our codes and data are available at [https://anonymous.4open.science/r/GraphTool-Instruction/.](https://anonymous.4open.science/r/GraphTool-Instruction/)

#### CCS Concepts

• Computing methodologies → Artificial intelligence; • Mathematics of computing → Graph algorithms.

#### Keywords

Large Language Model, Graph Reasoning, Tool Learning, Instructiontuning

### Ke Qin

qinke@uestc.edu.cn University of Electronic Science and Technology of China Chengdu, China

#### ACM Reference Format:

Rongzheng Wang, Shuang Liang\*, Qizhi Chen, Jiasheng Zhang, and Ke Qin. 2025. GraphTool-Instruction: Revolutionizing Graph Reasoning in LLMs through Decomposed Subtask Instruction . In Proceedings of Make sure to enter the correct conference title from your rights confirmation emai (Conference acronym 'XX). ACM, New York, NY, USA, [22](#page-21-0) pages. [https://doi.](https://doi.org/XXXXXXX.XXXXXXX) [org/XXXXXXX.XXXXXXX](https://doi.org/XXXXXXX.XXXXXXX)

#### <span id="page-0-0"></span>1 Introduction

Although Large Language Models (LLMs) excel in fields such as natural language processing, they encounter significant challenges when dealing with graph data. Graph structures exhibit high connectivity, rich combinatorial properties and Non-Euclidean characteristics, making their processing fundamentally different from traditional text or image data [\[13,](#page-8-0) [29\]](#page-9-0). Research [\[28\]](#page-9-1) shows that LLMs possess a basic understanding of graph properties and the capabilities to solve graph reasoning tasks, but their accuracy remains considerably deficient because of two challenges.

- Challenge 1 Graph Understanding (GU): Can LLMs really understand the correct topology information of the graph with natural language?
- Challenge 2 Graph Processing (GP): Can LLMs really have the ability to solve the graph algorithm (e.g., Shortest Path Problem) with generative model inference?

To enhance the GP ability of LLMs, researchers explore the Text-Instruction approaches which initially begin with the Chain of Thought (CoT) [\[30\]](#page-9-2). This method emphasizes that LLMs can solve graph problems through step-by-step reasoning. However, the performance improvement by CoT is limited in GU challenge when dealing with complex graph reasoning tasks. Recent studies have proposed methods that rely on providing additional graph information prompts [\[5\]](#page-8-1) or explicit reasoning steps [\[3,](#page-8-2) [18\]](#page-8-3) to enhance the LLMs' GU ability (see Figure [1](#page-1-0) a). While these methods show improvements within their specific prompted tasks, they may compromise their effectiveness in out-of-domain tasks.

Some researchers realize that LLMs cannot deal with all professional problems with only generative model inference. Toolformer [\[22\]](#page-8-4) first introduces the concept of tool learning into LLMs, which not only generates text but also can call on and utilize specific tools to solve more complex and professional problems. Inspired by

<span id="page-1-1"></span>Table 1: A summary of LLMs-based graph reasoning methods. For conciseness, Function Calling is abbreviated as FC.

| Method                |      |      | Instruction Level |
|-----------------------|------|------|-------------------|
|                       | Text | Tool | GraphTool         |
| Talk like graph [5]   | !    | %    | %                 |
| GraphInstruct [18]    | !    | %    | %                 |
| GraphWiz [3]          | !    | %    | %                 |
| Graph-ToolFormer [33] | !    | !    | %                 |
| GPT-4o-FC [19]        | !    | !    | %                 |
| GLM4-0520-FC [6]      | !    | !    | %                 |
| GraphTool-Instruction | !    | !    | !                 |

<span id="page-1-0"></span>*Q:Is there a path between node 7 and node 9?*

Figure 1: (a) Text-Instruction method represented by Graph-Wiz; (b) Tool-Instruction method represented by Graph-ToolFormer; (c) GraphTool Instruction-tuning method.

Toolformer, Graph-ToolFormer [\[33\]](#page-9-3) is the first work that introduces the Tool-Instruction method to solve GP challenge in graph reasoning tasks (see Figure [1](#page-1-0) b). However, Graph-ToolFormer suffers from GU problem, which shows limited performance on queries containing both the graph information and task description, such as NLGraph [\[28\]](#page-9-1) and GraphInstruct [\[18\]](#page-8-3). Meanwhile, constrained by issues such as the diversity of tool names and tool calling formats, Graph-ToolFormer exhibits low performance on the GP challenge.

Current most powerful closed-source LLMs like GPT-4o [\[19\]](#page-8-5), Claude-3-opus [\[1\]](#page-8-7) and GLM4-0520 [\[6\]](#page-8-6) have introduced a new Tool-Instruction method (i.e., Function Calling). This method allows LLMs to act as controllers that integrate tool descriptions into the input prompts. Function Calling improves LLMs' ability to understand and use external tools, making them more flexible without additional training [\[15,](#page-8-8) [17,](#page-8-9) [23,](#page-8-10) [31\]](#page-9-4). However, this method depends on the quality of the tool documentation and output text by LLMs which may result in instances of failure or incorrect tool invocation [\[34\]](#page-9-5). Especially when dealing with graph reasoning tasks, the internal Function Calling mechanism of LLMs struggles to handle the GU challenge.

In this study, we propose GraphTool-Instruction, a novel method designed to enhance the capabilities of LLMs in addressing graph reasoning tasks. Compared with methods listed in Table [1,](#page-1-1) our method first decomposes the graph reasoning task into three

subtasks graph extraction, tool name identification and parameter extraction. For the GU challenge, we propose Graph-Instruction to solve graph extraction task, which enhances the LLMs to identify and extract graph structure information from natural language or file paths. For the GP challenge, we decompose traditional Tool-Instruction into Task-Instruction and Parameter-Instruction. At first, Task-Instruction guides LLMs to choose the right graph tools for solving graph reasoning tasks, along with constraints on the output formats of tools. Then the Parameter-Instruction retrieves the graph tool parameter for tasks that require specific inputs, such as the starting and ending nodes in the Shortest Path task. Our experiment results demonstrate that, even without fine-tuning, our approach achieves an average accuracy of 94% on Llama3-8B [\[27\]](#page-9-6), markedly outperforming Text-Instruction methods over 40% and GPT-3.5-turbo-FC over 30%. To further enhance the reasoning capabilities of all LLMs, we have developed GTools, an Instructiontuning dataset that includes twenty different graph reasoning tasks with 40,000 instances. Moreover, we develop an open-source LLM for graph reasoning tasks called GraphForge based on Llama3-8B fine-tuned with our proposed GTools. Our GraphForge achieves an average accuracy of over 98% on all graph reasoning tasks which performs comparably to the high-cost GPT-4o-FC. The contributions of this paper are as follows:

- We summarize LLMs-based graph reasoning methods and propose GraphTool-Instruction, a novel GraphTool level Instructiontuning method which first decomposes the graph reasoning task into three subtasks graph extraction, tool name identification and parameter extraction with corresponding Graph-Instruction, Task-Instruction and Parameter-Instruction.
- We develop GTools, the first GraphTool-Instruction dataset comprising twenty types of graph reasoning tasks. GTools excels in both the variety of tasks and the scale of graphs, thus posing a greater challenge to LLMs in capturing graph structure information. Furthermore, we develop GraphForge based on Llama3-8B fine-tuned with GTools.
- By incorporating Graph-Instruction and Parameter-Instruction, GraphTool-Instruction significantly improves the accuracy of Tool-Instruction, and achieves state-of-the-art results among all Tool-Instruction methods, except being 1% behind GPT-4o-FC.
- We have introduced three new evaluation metrics: Graph, Tool Name and Tool Parameter to enhance the reliability of our dataset. Furthermore, we utilize the accuracy rates of these three metrics to deeply analyze the factors that affect the tool execution results.

#### 2 Related Works

Amidst the proliferation of LLMs, there is growing scholarly interest in integrating these computational frameworks with graph data [\[4,](#page-8-11) [11,](#page-8-12) [12,](#page-8-13) [35,](#page-9-7) [37\]](#page-9-8). On the one hand, practical performance assessments are conducted by some researchers, investigating whether LLMs have the capabilities of reasoning on graphs such as NLGraph [\[28\]](#page-9-1), GPT4Graph [\[8\]](#page-8-14) and GraphInstruct [\[18\]](#page-8-3). On the other hand, several studies, exemplified by Talk like a Graph [\[5\]](#page-8-1), explore the impact of different graph description languages on LLMs' understanding of graph data. These studies inspire researchers to develop a comprehensive method that enables LLMs to solve various types of graph reasoning tasks.

<span id="page-2-0"></span>Figure 2: The overview of LLM solves graph reasoning tasks based on GraphTool-Instruction. Basic Graph Analysis Task (BGA-Task) does not require additional tool parameters, whereas Parametric Graph Query Task (PGQ-Task) requires specific input tool parameters for reasoning. WL-Graph denotes a task length within 4096 tokens, while EL-Graph is the opposite. The red arrow shows the BGA-Task reasoning process, and the blue arrow shows the PGQ-Task process, which additionally introduces Parameter-Instruction to enhance the accuracy of parameter extraction.

#### 2.1 Text-Instruction

CoT [\[30\]](#page-9-2) is always the primary approach for solving graph reasoning tasks. Many researchers have conducted explorations based on this method and its variants [\[18,](#page-8-3) [24,](#page-8-15) [36\]](#page-9-9). Results indicate that CoT-style reasoning can improve performance on simple graph reasoning tasks, such as Cycle Detection and Shortest Path. However, this improvement is inconsistent on more complex tasks, such as Maximum Flow and Topological Sorting [\[8,](#page-8-14) [16,](#page-8-16) [28\]](#page-9-1). To enhance the performance on complex graph reasoning tasks, GraphWiz [\[3\]](#page-8-2) employs GPT-4 to generate initial reasoning paths and utilizes a multi-sampling approach to enhance the accuracy of model outputs, demonstrating high accuracy and generalization capabilities across various graph problems. GraphInstruct [\[18\]](#page-8-3) enhances reasoning performance by providing a diverse array of graph generation processes and detailed reasoning steps, as well as a step mask training strategy. Although results have demonstrated their effectiveness, these methods exhibit poor performance in out-of-domain tasks.

#### 2.2 Tool-Instruction

The integration of external tools [\[2,](#page-8-17) [7,](#page-8-18) [22,](#page-8-4) [32\]](#page-9-10) is a novel way to boost LLMs' functional capabilities. A common approach is to create Instruction-tuning datasets [\[14,](#page-8-19) [20,](#page-8-20) [21,](#page-8-21) [25,](#page-8-22) [31\]](#page-9-4) which include scenarios requiring tools. The LLMs are then fine-tuned to output text that effectively uses these tools. However, these efforts mainly focus on generating tool calls within real-world scenarios. In fact, graph reasoning tasks are highly suitable for reasoning by tools. Graph-ToolFormer [\[33\]](#page-9-3) represents the pioneering research that enables LLMs to generate tool calls for reasoning. This approach is suitable for graph reasoning tasks from knowledge graphs, social networks and recommendation systems. However, the tool calls are executed to acquire answers on an external graph which limits its ability to generalize across graph reasoning tasks organized in natural language.

Despite their potential, the use of Tool-Instruction with the current most powerful closed-source LLMs like GPT-4o [\[19\]](#page-8-5), Claude-3 opus [\[1\]](#page-8-7) and GLM4-0520 [\[6\]](#page-8-6) is limited because they can't easily add new tools. To address these issues, these LLMs have introduced a new approach called Function Calling. This approach allows LLMs to act as controllers that integrate tool descriptions right into the input prompts, significantly enhancing LLMs' ability to understand and utilize external tools, making them more functional and flexible without additional training. However, this approach depends on the quality of the tool documentation and output text by LLMs. Consequently, output text that is difficult to parse may result in instances of failure or incorrect tool calls [\[34\]](#page-9-5).

#### 3 Method

In this section, we formally illustrate the GraphTool-Instruction with three components Graph-Instruction, Task-Instruction and Parameter-Instruction oriented towards three subtasks: graph extraction, tool name identification and tool parameter extraction. Based

on GraphTool-Instruction, we employ Llama3-8B to solve graph reasoning tasks and generate candidate answer texts. After extracting the necessary information for tool execution and comparing the results with the answer labels, the correctly executed answer texts will be retained and paired with GraphTool-Instruction and graph tasks to form our Instruction-tuning dataset (i.e., GTools). A brief illustration of our method is provided in Figure [2.](#page-2-0)

#### 3.1 GraphTool-Instruction Construction

We select eleven classic graph reasoning tasks and generate examples for both directed and undirected graphs for each task. The list of tasks is presented in Table [2](#page-3-0) and the detailed descriptions are in Appendix [C](#page-9-11). Notably, we define the Maximum Triangle Sum as finding the triangle with the largest sum of edge weights, therefore this task is exclusive to undirected graphs. While Topological Sorting is specific to directed graphs. In total, we identify twenty distinct graph reasoning tasks. For these graph reasoning tasks, we classify them into two primary categories as shown in Figure [2.](#page-2-0) The first category is Basic Graph Analysis Task (BGA-Task), which generally requires information on the graph structure and the tool name such as Cycle Detection. The second category is Parametric Graph Query Task (PGQ-Task) with the necessity for additional parameter inputs, e.g., the Shortest Path necessitates the starting and ending nodes.

We propose GraphTool-Instruction in addressing graph reasoning tasks with three components: Graph-Instruction, Task-Instruction and Parameter-Instruction. We employ Graph-Instruction and Task-Instruction as shared components for both BGA-Task and PGQ-Task. Graph-Instruction is designed to extract the graph structure information, whereas Task-Instruction is designed to enable LLMs to identify the tool names and extract parameters associated with these tools. It should be noted that, while the tool names identified from Task-Instruction are highly accurate, the associated tool parameters frequently suffer from issues such as omissions, incorrect order and non-compliance with the required execution formats. Consequently, for PGQ-Tasks, we propose Parameter-Instruction to enable LLMs to output tool parameters in a more accurate and standardized format based on the tool name provided by Task-Instruction. Therefore, these three instructions can be summarized serving three subtasks: graph extraction, tool name identification and tool parameter extraction.

Graph-Instruction (for GU): This instruction is designed to enable LLMs to extract graph structure information from the given tasks. To assess and enhance the capabilities of LLMs in processing graphs of various sizes, we establish a benchmark using the commonly accepted maximum token length of 4096 for current LLMs. This threshold serves to categorize graph sizes into Within Limit Graph (WL-Graph) and Exceeds Limit Graph (EL-Graph). WL-Graph ensures that the entire graph can be directly input into LLMs in textual form. Meanwhile, EL-Graph accommodates larger graph structures and we store the graph in files with file paths provided to LLMs.

Consequently, we have elaborately crafted two types of Graph-Instruction. For WL-Graph, we employ a Two-shot Prompt of extracting graph information for both weighted and unweighted

<span id="page-3-0"></span>Table 2: Graph reasoning task summary. For conciseness, Topological Sorting and Maximum Triangle Sum are abbreviated as Topo and Triangle, respectively.

|     |                 |          |          | Graph Type |
|-----|-----------------|----------|----------|------------|
|     | Task            | Weighted | Directed | Undirected |
|     | Cycle Detection | %        | !        | !          |
|     | Triangle        | !        | %        | !          |
| BGQ | Edge Count      | %        | !        | !          |
|     | Node Count      | %        | !        | !          |
|     | Topo            | %        | !        | %          |
|     | Degree Count    | %        | !        | !          |
|     | Edge Existence  | %        | !        | !          |
|     | Node Existence  | %        | !        | !          |
| PGQ | Maximum Flow    | !        | !        | !          |
|     | Path Existence  | %        | !        | !          |
|     | Shortest Path   | !        | !        | !          |

graphs in a list format of NetworkX [\[9\]](#page-8-23). By utilizing regular expressions to parse the output text that includes the graph structure information, we can reconstruct the graph in tools (the regular expressions can be found in Appendix [B](#page-9-12)). Given the size constraints of EL-Graph, it becomes hard to extract complete graph structure information based on natural language. Therefore, we replace the graph with the file path. For EL-Graph, a one-shot prompt is used to direct LLMs to identify and extract the file path, enabling tools to retrieve graph structure information from the specified path. Two examples for both EL-Graph and WL-Graph can be found in Appendix [E](#page-9-13), Table [6,](#page-12-0) [7.](#page-13-0)

Task-Instruction (for GP): To construct the Task-Instruction, we manually create a tool set. For each tool, we define four attributes: Tool Name, Tool Description, Tool Parameters and Return type. This set is intended to inform LLMs about the appropriate graph reasoning tasks for each tool. Based on the predefined tool set, we add some general descriptions of the expected format to constrain the output from LLMs. An example of the set of tools and general descriptions is presented in Appendix [E](#page-9-13), Table [8.](#page-14-0)

Parameter-Instruction (for GP): For PGQ-Tasks, we specifically employ Parameter-Instruction to further standardize the format of parameters extracted by Task-Instruction. At first, We propose a Tool Template Retriever, which identifies the tool name based on previous Task-Instruction and then retrieves the corresponding tool template from the tool set. Second, we combine the searched tool template with Parameter-Instruction as a new input to get highly accurate tool parameters. An example of the Parameter-Instruction is presented in Appendix [E](#page-9-13), Table [9.](#page-15-0)

#### 3.2 GTools Construction

Graph Generation: The graph in tasks is generated based on the number of nodes and the probability of connections between two nodes. Furthermore, we develop specific generation rules tailored to ensure a reasonable distribution of both graph and corresponding answers:

• Diverse sizes: For WL-Graph, we ensure that graphs cover a node range from 2 to 40 and an edge range for a maximum of 300 to examine the LLMs' capabilities to handle graph information.

<span id="page-4-0"></span>Figure 3: Graph reasoning based on GraphTool-Instruction.

Additionally, EL-Graph accommodates larger structures, with node counts ranging from 41 to 100 and up to 1,000 edges.

- Various descriptions: For each graph reasoning task, we have prepared five different descriptions to evaluate the task identification capabilities of LLMs.
- Balanced answers: For graph reasoning tasks that determine truth or falsehood, we ensure an even distribution of answers during the graph generation process. This approach aims to prevent LLMs from developing a bias toward any particular type of result, thereby avoiding artificially high accuracy rates.
- Unique answer: For Topological Sorting, which may have multiple valid solutions, we ensure the uniqueness of the answers during the graph generation process. This facilitates the comparison between the LLMs' results and standard labels.

Graph Reasoning: Since the graph and task are determined, an accurate answer label can be obtained through the algorithm program. We use Llama3-8B [\[27\]](#page-9-6) as our base model to solve various graph reasoning tasks based on GraphTool-Instruction. The explicit steps of reasoning are presented in Figure [3.](#page-4-0) For each task, we define three subtasks: graph extraction (G), tool name identification (N ) and tool parameter extraction (P) represented by a set = {G, N, P}. Each subtask's output ( ) is generated by LLMs according to the corresponding instruction ( ) and task ( ) :

$$g^{(s)} = LLM(I^{(s)}, x^{(s)}), s \in \{\mathcal{G}, \mathcal{N}, \mathcal{P}\}.$$
 (1)

To transform the text output ( ) into a format available for tools ¯ ( ) , we process the output using regular expressions ( ) :

$$\bar{g}^{(s)} = R^{(s)}(g^{(s)}), s \in \{\mathcal{G}, \mathcal{N}, \mathcal{P}\}.$$
 (2)

This allows us to obtain the graph ¯ ( G ), tool name ¯ (N ) and tool parameters ¯ ( P ). Next, we obtain the output label ˆ generated by corresponding tools:

$$\hat{g} = Tool(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})}). \tag{3}$$

GTools Construction: To ensure the high quality and reliability of our dataset, we introduce a strict condition for retaining the output ( ) . We define a matching function that checks whether all relevant labels match:

$$M(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})}, \hat{g}) = \bigwedge_{s \in S} (\bar{g}^{(s)} = g^{*(s)}) \wedge (\hat{g} = g^{*}),$$
 (4)

where ∗( ) refers to the standard labels for each subtask and ∗ is the answer label. We define the raw dataset based on graph reasoning tasks ( ) with corresponding instruction ( ) and the output ( ) from LLM as D, the definition of D is:

$$\mathcal{D}_{\text{raw}} = \left\{ \left\{ (I^{(s)}, x_i^{(s)}, g_i^{(s)}) \mid s \in S \right\} \mid i \in \{1, 2, \dots, |\mathcal{D}_{\text{raw}}|\} \right\}.$$
 (5)

Based on the matching function , we determine whether to retain the output ( ) :

$$y^{(s)} = \begin{cases} g^{(s)} & \text{if } M(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})}, \hat{g}), \\ \text{discarded} & \text{otherwise.} \end{cases}$$
 (6)

Through the filtering process described above, we obtain the dataset D:

$$\mathcal{D} = \left\{ \mathcal{D}_i = \left\{ (I^{(s)}, x_i^{(s)}, y_i^{(s)}) \mid s \in S, \right.$$

$$y_i^{(s)} = g_i^{(s)} \text{ if } M(\bar{g}^{(\mathcal{G})}, \bar{g}^{(\mathcal{N})}, \bar{g}^{(\mathcal{P})}, \hat{g}) \right\} \mid \mathcal{D}_i \in \mathcal{D}_{\text{raw}} \right\}. \tag{7}$$

After the comparison, we organize the dataset D in the Alpaca format [\[26\]](#page-8-24), which is commonly used to fine-tune Llama for improving instruction-following capabilities. Finally, we build our dataset, GTools, comprising 40,000 instances, with each task containing 2,000 instances.

#### 3.3 Fine-tune GraphForge

We develop GraphForge by fine-tuning on the GTools dataset using Llama3-8B as the base model. The fine-tuning process employs Low-Rank Adaptation (LoRA) [\[10\]](#page-8-25), a parameter-efficient fine-tuning method that is effective for LLMs. The GTools used for training consist of triples as follows:

$$\mathcal{D} = \left\{ \left\{ (I^{(s)}, x_i^{(s)}, y_i^{(s)}) \mid s \in S \right\} \mid i \in \{1, 2, \dots, |\mathcal{D}|\} \right\}, \quad (8)$$

where ( ) is the instruction for subtask , ( ) is the graph reasoning task, and ( ) is the expected output for the input ( ) under the instruction ( ) .

Formally, for a linear layer represented by ℎ ( ) = W˜ ( ) where ˜ ( ) is a combination of the graph reasoning task ( ) and the instruction ( ) , W ∈ R <sup>×</sup> is the weight matrix. LoRA introduces a low-rank update as follows:

$$h_i^{(s)} = \mathbf{W}\tilde{x}_i^{(s)} + \Delta \mathbf{W}\tilde{x}_i^{(s)} = \mathbf{W}\tilde{x}_i^{(s)} + \frac{\alpha}{r}BA\tilde{x}_i^{(s)}, \tag{9}$$

where ℎ ( ) is the actual output by LLMs, ∈ R × and ∈ R × are the low-rank matrices, is the chosen rank significantly smaller than min (, ), and controls the magnitude of the updates to the original weight matrix W. During the learning process, only the matrices and are updated.

The cross-entropy loss function measures the discrepancy between the actual labels and the predicted labels. By comparing the LLMs' output ℎ ( ) with the expected output ( ) , we define the loss function for fine-tuning the GraphForge as:

$$\mathcal{L}(\mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{(I^{(s)}, x_i^{(s)}, y_i^{(s)}) \in \mathcal{D}} \text{cross-entropy}(h_i^{(s)}, y_i^{(s)}), \quad (10)$$

cross-entropy
$$(h_i^{(s)}, y_i^{(s)}) = -\sum_{j=1}^{d_m} y_i^{(s)}(j) \log h_i^{(s)}(j).$$
 (11)

During the training process, a learning rate of 1e-5 and a warmup ratio of 0.1 are utilized. The batch size is set to 4, and a cosine learning rate scheduler is implemented to adjust the learning rate cyclically. The GraphForge is fine-tuned over 3 epochs on an 80GB NVIDIA A800 GPU.

#### 4 Experiments

#### 4.1 Experimental Setting

We conduct extensive experiments to evaluate our method and model, i.e., GraphTool-Instruction and GraphForge, covering both in-domain and out-of-domain tasks. We implement GraphTool-Instruction on three open-source LLMs to validate the effectiveness of our method. Our experiment is designed to answer the following three research questions:

- RQ1 (Main results): How does GraphTool-Instruction perform compared to Text-Instruction and Tool-Instruction methods?
- RQ2 (Ablation Study): How does GraphTool-Instruction address two challenges (i.e., Graph Understanding (GU) and Graph Processing (GP)) mentioned in section [1?](#page-0-0)
- RQ3 (Error Analysis): What are the reasons for the errors in the tool's execution results?

<span id="page-5-0"></span>Table 3: Baseline methods and corresponding models.

| LLM Type      | Method           | Base Model          | Type  |
|---------------|------------------|---------------------|-------|
|               | Two-shot         | Claude-3-series [1] | WL    |
| Closed-source | Two-shot         | GPT-series [19]     | WL    |
|               | NLGraph          | GPT-4-turbo [28]    | WL    |
| Text          | GraphWiz         | Llama2-13B [3]      | WL    |
|               | Function Calling | GPT-3.5-turbo [19]  | WL/EL |
|               | Function Calling | GPT-4o [19]         | WL/EL |
| Tool          | Function Calling | GLM4-0520 [6]       | WL/EL |
|               | Graph-TF         | Llama3-8B [33]      | WL/EL |
|               | GraphTool        | Llama3-8B [27]      | WL/EL |
| GraphTool     | GraphTool        | Llama3.1-8B [27]    | WL/EL |
|               | GraphTool        | GLM4-9B [6]         | WL/EL |

Test Datasets: According to the existing generation rules of GTools, we have created an additional 500 test instances for each task as our test dataset. Besides, we select Path Existence, Cycle Detection, Topological Sorting, Maximum Flow, and Shortest Path tasks from NLGraph. Since GraphForge has not been trained on NL-Graph, we directly combine the test dataset and training dataset of NLGraph for testing. In addition, we select two tasks from NLGraph: Bipartite Graph Matching and GNN, as out-of-domain tasks to validate the effectiveness of GraphForge. (The GNN task in NLGraph is defined as: Given an undirected graph and a two-dimension node embedding for each node, update the node embedding with the sum of all the neighbors' embeddings.)

Baselines: We carefully select baseline models from four categories for a comprehensive evaluation. We summarize the methods and their base models in Table [3:](#page-5-0)

• Closed-source LLM: We selected the most powerful closedsource LLMs currently available. In our experiments, we use the CoT method with a Two-shot prompt based on two series of

- closed-source LLMs: Claude and GPT. The specific versions of these LLMs are detailed in Appendix [D](#page-9-14).
- Text-Instruction LLM: We have also implemented two recently released Text-Instruction methods, NLGraph and GraphWiz with GPT-4-turbo and Llama2-13B. Due to the inherent limitations of these LLMs in text-based reasoning, our experiments are exclusively conducted on WL-Graph.
- Tool-Instruction LLM: In light of recent support for Function Calling officially released by some closed-source LLMs, we choose GLM4-0520, GPT-3.5-turbo, and GPT-4o as exemplars of the most robust Tool-Instruction LLMs. Additionally, we employ the Graph-ToolFormer. Due to Graph-ToolFormer has only released a model based on GPT-J-6B, we utilize the method of Graph-ToolFormer to fine-tune Llama3-8B on our dataset to ensure a fair comparison of experiment results. For all the aforementioned LLMs, experiments will be conducted on both WL-Graph and EL-Graph. Given the Graph-ToolFormer's deficiency in graph structure extraction capabilities, we employ GraphForge to extract graph structure information for Graph-ToolFormer on WL-Graph.
- GraphTool-Instruction LLM To verify the effectiveness of GraphTool-Instruction, we test its performance on GLM4-9B, Llama3-8B and Llama3.1-8B.

#### 4.2 Experimental Setup

We use an NVIDIA A800 GPU to fine-tune GraphForge and Graph-Toolformer based on LoRA. For inference with all open-source LLMs, we employ a total of 16 NVIDIA Tesla T4 GPUs. For all closed-source LLMs, we leverage the official API interfaces. During inference process, we set the max number of new tokens to 4096, with a sampling parameter top\_p of 1 and a temperature of 0.7.

#### 4.3 MainResults (RQ1)

In this experiment, we first evaluate GraphForge compared to stateof-the-art baselines based on Text-Instruction. Due to LLMs' capabilities constraints, we conduct experiments solely on WL-Graph for all LLMs listed in Table [4.](#page-6-0) Subsequently, we evaluate GraphForge against Tool-Instruction methods. For all LLMs listed in Table [5,](#page-6-1) experiments are conducted on both WL-Graph and EL-Graph. We employ answer accuracy as the evaluation metric, which calculates the percentage of questions that the LLM correctly predicts out of the total questions in the test dataset. We demonstrate ten types of graph reasoning tasks, and the complete experiment results are in Appendix [A](#page-9-15). We observe the following results:

- GraphForge demonstrates graph reasoning capabilities that significantly surpass those of all Text-Instruction methods across various tasks, achieving an average performance of 98.4%, in contrast to the highest average of 46.2% recorded by other methods.
- Compared with Graph-ToolFormer, GraphForge has consistently surpassed by over 40% on both WL-Graph and EL-Graph. This marked improvement is primarily due to the inherent limitations of the Graph-ToolFormer's method in accurately identifying graph reasoning tasks and extracting tool parameters.
- In comparison to GPT-4o-FC, GraphForge performs comparably to the high-cost GPT-4o-FC on both WL-Graph and EL-Graph.

<span id="page-6-0"></span>Table 4: Experiment with CoT and Text-Instruction methods on WL-Graph. For conciseness, Claude-3-haiku, Claude-3-sonnet, Claude-3-opus, GPT-3.5-turbo, GPT-4-turbo and GraphForge are abbreviated as Claude-H, Claude-S, Claude-O, GPT-3.5, GPT-4 and GF, respectively. Since we define Maximum Triangle Sum as finding the triangle with the largest sum of edge weights, it is an OOD task for the two Text-Instruction methods, so we have not conducted experiments. The best results of Text-Instruction methods and our method are colored: Text, Ours.

|            | Task |          | Claude-H | Claude-S | Claude-O | GPT-3.5 | GPT-4 | NLGraph | GraphWiz | Llama𝐺𝐼 | GF   |
|------------|------|----------|----------|----------|----------|---------|-------|---------|----------|---------|------|
|            |      | Cycle    | 48.8     | 52.6     | 75.8     | 59.5    | 68.2  | 72.2    | 79.8     | 97.8    | 99.0 |
| Undirected | BGA  | Triangle | 16.6     | 13.6     | 21.0     | 10.4    | 20.6  | /       | /        | 87.6    | 97.8 |
|            |      | Path     | 76.6     | 74.2     | 79.8     | 72.2    | 77.2  | 79.2    | 81.0     | 94.6    | 98.8 |
|            | PGQ  | Flow     | 3.6      | 7.8      | 9.8      | 0.6     | 7.8   | 10.8    | 1.0      | 93.4    | 98.6 |
|            |      | Shortest | 8.8      | 11.4     | 21.2     | 24.4    | 25.8  | 28.0    | 7.6      | 93.2    | 98.2 |
|            |      | Cycle    | 50.2     | 53.0     | 73.2     | 68.0    | 64.2  | 70.2    | 76.4     | 96.0    | 99.6 |
| Directed   | BGA  | Topo     | 16.6     | 17.0     | 22.2     | 24.6    | 34.4  | 34.2    | 40.2     | 97.8    | 97.2 |
|            |      | Path     | 73.2     | 77.0     | 83.2     | 67.6    | 84.0  | 84.2    | 79.6     | 93.0    | 98.2 |
|            | PGQ  | Flow     | 4.2      | 7.0      | 12.2     | 8.8     | 9.0   | 11.0    | 2.2      | 92.2    | 98.0 |
|            |      | Shortest | 9.6      | 13.8     | 19.0     | 21.2    | 22.6  | 26.2    | 6.0      | 93.6    | 98.0 |
|            |      | Overall  | 30.8     | 32.7     | 41.7     | 35.7    | 41.4  | 46.2    | 41.5     | 94.0    | 98.4 |

<span id="page-6-1"></span>Table 5: Experiment with Tool-Instruction and GraphTool-Instruction methods on both WL-Graph and EL-Graph. Symbol \* represents closed-source LLMs based on Function Calling (e.g., GPT-4o\* represents GPT-4o-FC). For conciseness, GLM4-9B, Llama3-8B, Llama3.1-8B using GraphTool-Instruction without fine-tuning, Graph-Toolformer and GraphForge are abbreviated as GLM4 , Llama3 , Llama3.1 , Graph-TF and GF, respectively. The best results of Tool-Instruction methods and our method in WL-Graph are colored: Tool, Ours and for EL-Graph: Tool, Ours.

|            |      |          |      | Graph-TF |      | GLM4-0520* | GPT-3.5* |      |      | GPT-4o* | GLM4𝐺𝐼 |      | Llama3𝐺𝐼 |      | Llama3.1𝐺𝐼 |      |      | GF   |
|------------|------|----------|------|----------|------|------------|----------|------|------|---------|--------|------|----------|------|------------|------|------|------|
|            | Task |          | WL   | EL       | WL   | EL         | WL       | EL   | WL   | EL      | WL     | EL   | WL       | EL   | WL         | EL   | WL   | EL   |
|            |      | Cycle    | 66.8 | 67.2     | 81.2 | 98.8       | 68.0     | 99.0 | 98.8 | 99.6    | 99.6   | 99.6 | 97.8     | 98.0 | 100        | 99.0 | 99.0 | 99.2 |
| Undirected | BGA  | Triangle | 71.0 | 71.2     | 41.6 | 97.6       | 66.2     | 96.0 | 98.8 | 100     | 80.2   | 85.2 | 87.6     | 91.4 | 40.2       | 46.2 | 97.8 | 99.6 |
|            |      | Path     | 44.2 | 41.6     | 84.6 | 99.8       | 59.8     | 99.4 | 100  | 99.2    | 86.0   | 88.8 | 94.6     | 97.4 | 96.8       | 99.2 | 98.8 | 98.4 |
|            | PGQ  | Flow     | 38.8 | 40.2     | 37.4 | 96.0       | 52.2     | 96.8 | 98.6 | 98.8    | 96.2   | 100  | 93.4     | 94.2 | 88.8       | 90.0 | 98.6 | 99.2 |
|            |      | Shortest | 63.8 | 67.0     | 42.8 | 97.6       | 60.8     | 99.8 | 98.2 | 100     | 96.8   | 99.8 | 93.2     | 96.8 | 92.8       | 91.2 | 98.2 | 99.2 |
|            |      | Cycle    | 72.0 | 74.0     | 79.0 | 99.4       | 76.2     | 99.6 | 99.4 | 100     | 99.6   | 99.8 | 96.0     | 100  | 99.6       | 100  | 99.6 | 100  |
| Directed   | BGA  | Topo     | 67.0 | 70.2     | 80.0 | 99.2       | 69.6     | 98.6 | 98.4 | 98.0    | 96.6   | 100  | 97.8     | 99.2 | 96.4       | 95.2 | 97.2 | 100  |
|            |      | Path     | 44.8 | 42.6     | 84.4 | 99.6       | 58.4     | 98.4 | 100  | 100     | 85.2   | 87.6 | 93.0     | 96.6 | 96.2       | 94.4 | 98.2 | 99.2 |
|            | PGQ  | Flow     | 42.6 | 46.2     | 35.8 | 98.6       | 49.4     | 96.6 | 98.6 | 100     | 95.6   | 100  | 92.2     | 94.2 | 90.6       | 92.2 | 98.0 | 97.2 |
|            |      | Shortest | 62.6 | 68.2     | 40.2 | 98.0       | 61.8     | 99.2 | 97.2 | 99.2    | 96.2   | 100  | 93.6     | 96.6 | 93.6       | 94.4 | 98.0 | 98.0 |
|            |      | Overall  | 57.4 | 58.8     | 60.7 | 98.5       | 62.2     | 98.3 | 98.8 | 99.5    | 93.2   | 96.1 | 94.0     | 96.4 | 89.5       | 90.2 | 98.4 | 99.0 |

Compared with GLM4-0520-FC and GPT-3.5-turbo-FC, Graph-Forge achieves a lead of over 30% on WL-Graph. It is important to note that GLM4-0520-FC demonstrates poor performance on WL-Graph, with remarkably low accuracies observed in the Maximum Triangle Sum, Maximum Flow and Shortest Path. The same issue has also occurred with GPT-3.5-turbo-FC, where we observe the absence of graph structure information and the inability to parse tool parameters. We have detailed the error analysis in Section [4.5](#page-7-0) and the case study is in Appendix [F](#page-9-16).

• Among GLM4-9B, Llama3-8B and Llama3.1-8B based on GraphTool-Instruction. We observe that all three models demonstrate a high accuracy in most tasks. Moreover, the performance of GLM4-9B, when utilizing our approach, surpasses that of GLM4-0520-FC employing Function Calling, thus validating the efficiency of our method. However, we have found GLM-9B and Llama3.1-8B exhibit lower accuracy on some specific tasks, the analysis is in Appendix [A](#page-9-15).

<span id="page-6-2"></span>Table 6: Experiment on NLGraph Dataset. Symbol \* represents closed-source LLMs based on Function Calling.

| Type | Task      | GPT-4 | GLM4-0520* | GPT-4o* | GF    |
|------|-----------|-------|------------|---------|-------|
|      | Cycle     | 66.75 | 100        | 100     | 99.73 |
|      | Path      | 84.57 | 99.46      | 99.14   | 99.76 |
| ID   | Shortest  | 51.51 | 86.84      | 99.73   | 99.47 |
|      | Topo      | 23.25 | 98.14      | 99.38   | 99.38 |
|      | Flow      | 6.57  | 84.86      | 98.28   | 99.14 |
|      | Bipartite | 33.92 | 98.03      | 100     | 99.60 |
| OOD  | GNN       | 61.53 | 97.08      | 100     | 99.58 |
|      | Overall   | 46.87 | 94.92      | 99.50   | 99.52 |

Furthermore, we evaluate GraphForge on NLGraph in Table [6.](#page-6-2) It is important to note that, for task GNN and Bipartite as outof-domain tasks, we add the corresponding descriptions of tools into the tool set. GraphForge has demonstrated impressive performance on NLGraph. For OOD tasks, GraphForge also exhibits strong generalization capabilities.

#### 4.4 Ablation Studies (RQ2)

In this study, we conduct experiments to assess the effectiveness of Graph-Instruction for challenge GU and Parameter-Instruction for challenge GP. We select two BGA-Tasks and two PGQ-Tasks for detailed analysis of the results in Table [7.](#page-7-1)

<span id="page-7-1"></span>Table 7: Experiment on Ablation Study. GI refers to Graph-Instruction and PI refers to Parameter-Instruction.

| Task/Variants | GF   | 𝑤/𝑜 GI | 𝑤/𝑜 PI | 𝑤/𝑜 GI, PI |
|---------------|------|--------|--------|------------|
| Cycle         | 99.0 | 86.2   | /      | 86.2       |
| Triangle      | 97.8 | 66.8   | /      | 66.8       |
| Path          | 98.8 | 52.0   | 89.0   | 51.2       |
| Shortest      | 98.2 | 40.6   | 92.2   | 33.6       |

We observe a substantial enhancement with Graph-Instruction which demonstrates its effectiveness in facing GU challenge. Upon examining the outputs, we find that the absence of Graph-Instruction leads to unparseable issue about graph structure information. This issue arises from the LLMs' inability to concurrently and accurately execute three subtasks: graph extraction, tool name identification and tool parameter extraction. The implementation of Parameter-Instruction also results in about 8% improvement in accuracy which demonstrates its effectiveness in facing GP challenge. This enhancement is because LLMs still cannot fully adhere to the instruction, often encountering issues in parameters extracting such as misalignment, omissions, and inconsistency with predefined formats.

<span id="page-7-2"></span>Figure 4: Impact of graph, name and parameter accuracies on overall answer accuracy. Notably, both Cycle Detection and Maximum Triangle Sum are BGA-Task, so there is no result for Parameter Accuracy.

We conduct further analysis to identify factors that influence the accuracy of answers in Figure [4.](#page-7-2) For this purpose, we introduce three accuracy metrics: Graph Accuracy, Name Accuracy and Parameter Accuracy. Notably, for assessing whether graphs match, we directly compare the list of edges extracted by LLMs with the standard list. We consider the graphs inconsistent if there is any discrepancy in even a single edge. The experiment is conducted on Llama3-8B with GraphTool-Instruction.

We observe that Name Accuracy significantly surpasses the other metrics, indicating that LLMs possess robust task identification capabilities. Due to the Parameter-Instruction relying on LLMs' identification of the tool name, Parameter Accuracy is slightly lower than Name Accuracy. For tasks that rely on the entire information of graph structure such as Maximum Triangle Sum and Shortest Path. The Answer Accuracy depends on Graph Accuracy. Inaccurate

<span id="page-7-3"></span>Figure 5: Error Analysis on GPT-3.5-turbo-FC, GLM-0520-FC, Graph-ToolFormer and GraphForge. Mis is short for Mismacth.

extraction of graph structure information can lead to incorrect reasoning results, even if other parameters are extracted correctly. On the other hand, for tasks like Cycle Detection, which are less dependent on the entire graph structure information, there is a notable disparity where Answer Accuracy surpasses Graph Accuracy. Thus, improving the precision of graph structure extraction could be crucial for enhancing the overall performance of LLMs.

#### <span id="page-7-0"></span>4.5 Error Analysis (RQ3)

To systematically analyze the shortcomings of Tool-Instruction methods and our method in WL-Graph, we select the Shortest Path as representative. We manually examine the results and classify them into five categories:

- Correct: When the final result matches the answer, the current result is considered correct.
- Syntax Error: A Syntax Error is considered to have occurred in the following two scenarios: (1) For Function Calling, if the argument tag returns empty; (2) The predefined regular expression encounters parsing errors for graphs, names or parameters.
- Graph Mismatch: A Graph Mismatch is considered to have occurred when the graph extracted by LLMs does not match the graph in the task, even if the answer is correct.
- Name Mismatch: A Name Mismatch is considered to have occurred when the tool name identified by LLMs does not match the given name in the task, even if the answer is correct.
- Para Mismatch: A Parameter Mismatch is considered to have occurred when there is a mismatch in parameters, even if the answer is correct.

We show the statistics in Figure [5](#page-7-3) and error cases in Appendix [F](#page-9-16). Among the four methods, the distributions of error types are different:

• GLM4-0520-FC and GPT-3.5-turbo-FC exhibit similar distributions of error types. However, there are significant differences in the causes of these errors. For GLM4-0520-FC, during the Function Calling API invocation process, even setting the API retry count to 5 to eliminate network-related reasons, there are multiple instances where the arguments return null. We speculate that this is due to the internal parameter parsing mechanism of GLM4-0520 not handling graph structure information with weights specifically, leading to numerous Syntax Errors. While GPT-3.5-turbo-FC behaves differently. Both GPT-3.5-turbo-FC and GPT-4-turbo-FC's output contains significant information gaps and omissions even based on a two-shot prompt for graph structure extraction, leading to various Syntax Errors. However, we have discovered the impressive ability of GPT-4o-FC to follow

- Tool-Instruction, which achieves remarkable accuracy in various graph reasoning tasks.
- For Graph-Toolformer, even if we mitigate its shortcomings by providing graph structure information in advance, we observe that Graph-Toolformer has lower performance. After manually checking the output, we find the reason for this result is that Graph-Toolformer often generates misalignment, omissions, and inconsistencies with the predefined tool formats.
- GraphForge is mainly encountered with Graph Mismatch. This issue tends to occur in scenarios where the number of edges in the graph exceeds one hundred, indicating that the model demonstrates weaker graph structure extraction capabilities when dealing with very long inputs.

#### 5 Conclusion

In this work, we propose an innovative GraphTool-Instruction to enhance LLMs' graph reasoning capabilities. Experiment results have demonstrated the robustness of our method, which notably surpasses existing Text-Instruction and Tool-Instruction instruction methods. We have also proposed our dataset GTools, which encompasses twenty graph reasoning tasks, further enhancing the capabilities of LLMs in reasoning on graph tasks. Three new evaluation metrics: Graph, Tool Name and Tool Parameter are employed to ensure the reliability of our dataset. Furthermore, our model GraphForge fine-tuned on the GTools, showcases outstanding performance, achieving an accuracy of more than 98% accuracy. Our future work aims to design a framework that can accommodate a greater variety of graph tools and enhance the capabilities of LLMs to tackle real graph reasoning challenges such as Recommendation and Knowledge Graph.

#### 6 Acknowledgement

This work is supported by National Natural Science Foundation of China (No.62406057, No. 62176046), Fundamental Research Funds for the Central Universities No.ZYGX2023K010 and Noncommunicable Chronic Diseases-National Science and Technology Major Project (2023ZD0501806).

### References

- <span id="page-8-7"></span>[1] AI Anthropic. 2024. The Claude 3 Model Family: Opus, Sonnet, Haiku. In Claude-3 Model Card.
- <span id="page-8-17"></span>[2] Maciej Besta, Nils Blach, Ales Kubicek, Robert Gerstenberger, Michal Podstawski, Lukas Gianinazzi, Joanna Gajda, Tomasz Lehmann, Hubert Niewiadomski, Piotr Nyczyk, and Torsten Hoefler. 2024. Graph of Thoughts: Solving Elaborate Problems with Large Language Models. In Thirty-Eighth AAAI Conference on Artificial Intelligence, AAAI 2024, Thirty-Sixth Conference on Innovative Applications of Artificial Intelligence, IAAI 2024, Fourteenth Symposium on Educational Advances in Artificial Intelligence, EAAI 2014, February 20-27, 2024, Vancouver, Canada, Michael J. Wooldridge, Jennifer G. Dy, and Sriraam Natarajan (Eds.). AAAI Press, 17682–17690.
- <span id="page-8-2"></span>[3] Nuo Chen, Yuhan Li, Jianheng Tang, and Jia Li. 2024. GraphWiz: An Instruction-Following Language Model for Graph Problems. CoRR abs/2402.16029 (2024).
- <span id="page-8-11"></span>[4] Zhikai Chen, Haitao Mao, Hang Li, Wei Jin, Hongzhi Wen, Xiaochi Wei, Shuaiqiang Wang, Dawei Yin, Wenqi Fan, Hui Liu, and Jiliang Tang. 2023. Exploring the Potential of Large Language Models (LLMs)in Learning on Graphs. SIGKDD Explor. 25, 2 (2023), 42–61.
- <span id="page-8-1"></span>[5] Bahare Fatemi, Jonathan Halcrow, and Bryan Perozzi. 2023. Talk like a Graph: Encoding Graphs for Large Language Models. CoRR abs/2310.04560 (2023).
- <span id="page-8-6"></span>[6] Team GLM. 2024. ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools. arXiv[:2406.12793](https://arxiv.org/abs/2406.12793)
- <span id="page-8-18"></span>[7] Zhibin Gou, Zhihong Shao, Yeyun Gong, Yelong Shen, Yujiu Yang, Minlie Huang, Nan Duan, and Weizhu Chen. 2024. ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving. In The Twelfth International Conference on

- Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024. OpenReview.net.
- <span id="page-8-14"></span>[8] Jiayan Guo, Lun Du, and Hengyu Liu. 2023. GPT4Graph: Can Large Language Models Understand Graph Structured Data ? An Empirical Evaluation and Benchmarking. CoRR abs/2305.15066 (2023).
- <span id="page-8-23"></span>[9] Aric Hagberg, Pieter J Swart, and Daniel A Schult. 2008. Exploring network structure, dynamics, and function using NetworkX. Technical Report. Los Alamos National Laboratory (LANL), Los Alamos, NM (United States).
- <span id="page-8-25"></span>[10] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022. OpenReview.net.
- <span id="page-8-12"></span>[11] Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Xin Zhao, and Ji-Rong Wen. 2023. StructGPT: A General Framework for Large Language Model to Reason over Structured Data. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, EMNLP 2023, Singapore, December 6-10, 2023, Houda Bouamor, Juan Pino, and Kalika Bali (Eds.). Association for Computational Linguistics, 9237–9251.
- <span id="page-8-13"></span>[12] Bowen Jin, Gang Liu, Chi Han, Meng Jiang, Heng Ji, and Jiawei Han. 2023. Large Language Models on Graphs: A Comprehensive Survey. CoRR abs/2312.02783 (2023).
- <span id="page-8-0"></span>[13] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloé Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross B. Girshick. 2023. Segment Anything. In IEEE/CVF International Conference on Computer Vision, ICCV 2023, Paris, France, October 1-6, 2023. IEEE, 3992–4003.
- <span id="page-8-19"></span>[14] Minghao Li, Yingxiu Zhao, Bowen Yu, Feifan Song, Hangyu Li, Haiyang Yu, Zhoujun Li, Fei Huang, and Yongbin Li. 2023. API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, EMNLP 2023, Singapore, December 6-10, 2023, Houda Bouamor, Juan Pino, and Kalika Bali (Eds.). Association for Computational Linguistics, 3102–3116.
- <span id="page-8-8"></span>[15] Zekun Li, Zhiyu Zoey Chen, Mike Ross, Patrick Huber, Seungwhan Moon, Zhaojiang Lin, Xin Luna Dong, Adithya Sagar, Xifeng Yan, and Paul A. Crook. 2024. Large Language Models as Zero-shot Dialogue State Tracker through Function Calling. CoRR abs/2402.10466 (2024).
- <span id="page-8-16"></span>[16] Chang Liu and Bo Wu. 2023. Evaluating Large Language Models on Graphs: Performance Insights and Comparative Analysis. CoRR abs/2308.11224 (2023).
- <span id="page-8-9"></span>[17] Pan Lu, Baolin Peng, Hao Cheng, Michel Galley, Kai-Wei Chang, Ying Nian Wu, Song-Chun Zhu, and Jianfeng Gao. 2023. Chameleon: Plug-and-Play Compositional Reasoning with Large Language Models. In Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023, Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine (Eds.).
- <span id="page-8-3"></span>[18] Zihan Luo, Xiran Song, Hong Huang, Jianxun Lian, Chenhao Zhang, Jinqi Jiang, Xing Xie, and Hai Jin. 2024. GraphInstruct: Empowering Large Language Models with Graph Understanding and Reasoning Capability. CoRR abs/2403.04483 (2024).
- <span id="page-8-5"></span>[19] OpenAI. 2023. GPT-4 Technical Report. CoRR abs/2303.08774 (2023).
- <span id="page-8-20"></span>[20] Shishir G. Patil, Tianjun Zhang, Xin Wang, and Joseph E. Gonzalez. 2023. Gorilla: Large Language Model Connected with Massive APIs. CoRR abs/2305.15334 (2023).
- <span id="page-8-21"></span>[21] Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, and Maosong Sun. 2023. ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs. CoRR abs/2307.16789 (2023).
- <span id="page-8-4"></span>[22] Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. 2023. Toolformer: Language Models Can Teach Themselves to Use Tools. In Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023, Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine (Eds.).
- <span id="page-8-10"></span>[23] Simranjit Singh, Andreas Karatzas, Michael Fore, Iraklis Anagnostopoulos, and Dimitrios Stamoulis. 2024. An LLM-Tool Compiler for Fused Parallel Function Calling. CoRR abs/2405.17438 (2024).
- <span id="page-8-15"></span>[24] Jiashuo Sun, Chengjin Xu, Lumingyuan Tang, Saizhuo Wang, Chen Lin, Yeyun Gong, Heung-Yeung Shum, and Jian Guo. 2023. Think-on-Graph: Deep and Responsible Reasoning of Large Language Model with Knowledge Graph. CoRR abs/2307.07697 (2023).
- <span id="page-8-22"></span>[25] Qiaoyu Tang, Ziliang Deng, Hongyu Lin, Xianpei Han, Qiao Liang, and Le Sun. 2023. ToolAlpaca: Generalized Tool Learning for Language Models with 3000 Simulated Cases. CoRR abs/2306.05301 (2023).
- <span id="page-8-24"></span>[26] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Stanford Alpaca: An Instruction-following LLaMA model. [https://github.com/tatsu-lab/stanford\\_](https://github.com/tatsu-lab/stanford_alpaca)

[alpaca.](https://github.com/tatsu-lab/stanford_alpaca)

- <span id="page-9-6"></span>[27] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurélien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. 2023. LLaMA: Open and Efficient Foundation Language Models. CoRR abs/2302.13971 (2023).
- <span id="page-9-1"></span>[28] Heng Wang, Shangbin Feng, Tianxing He, Zhaoxuan Tan, Xiaochuang Han, and Yulia Tsvetkov. 2023. Can Language Models Solve Graph Problems in Natural Language?. In Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023, Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine (Eds.).
- <span id="page-9-0"></span>[29] Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, and Hannaneh Hajishirzi. 2023. Self-Instruct: Aligning Language Models with Self-Generated Instructions. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2023, Toronto, Canada, July 9-14, 2023, Anna Rogers, Jordan L. Boyd-Graber, and Naoaki Okazaki (Eds.). Association for Computational Linguistics, 13484–13508.
- <span id="page-9-2"></span>[30] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, and Denny Zhou. 2022. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. In Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, Sanmi Koyejo, S. Mohamed, A. Agarwal, Danielle Belgrave, K. Cho, and A. Oh (Eds.).
- <span id="page-9-4"></span>[31] Qiantong Xu, Fenglu Hong, Bo Li, Changran Hu, Zhengyu Chen, and Jian Zhang. 2023. On the Tool Manipulation Capability of Open-source Large Language Models. CoRR abs/2305.16504 (2023).
- <span id="page-9-10"></span>[32] Siyu Yuan, Kaitao Song, Jiangjie Chen, Xu Tan, Yongliang Shen, Kan Ren, Dongsheng Li, and Deqing Yang. 2024. EASYTOOL: Enhancing LLM-based Agents with Concise Tool Instruction. CoRR abs/2401.06201 (2024).
- <span id="page-9-3"></span>[33] Jiawei Zhang. 2023. Graph-ToolFormer: To Empower LLMs with Graph Reasoning Ability via Prompt Augmented by ChatGPT. CoRR abs/2304.11116 (2023).
- <span id="page-9-5"></span>[34] Kexun Zhang, Hongqiao Chen, Lei Li, and William Yang Wang. 2023. Syntax Error-Free and Generalizable Tool Use for LLMs via Finite-State Decoding. CoRR abs/2310.07075 (2023).
- <span id="page-9-7"></span>[35] Qinggang Zhang, Junnan Dong, Hao Chen, Xiao Huang, Daochen Zha, and Zailiang Yu. 2023. KnowGPT: Black-Box Knowledge Injection for Large Language Models. CoRR abs/2312.06185 (2023).
- <span id="page-9-9"></span>[36] Zeyang Zhang, Xin Wang, Ziwei Zhang, Haoyang Li, Yijian Qin, Simin Wu, and Wenwu Zhu. 2023. LLM4DyG: Can Large Language Models Solve Problems on Dynamic Graphs? CoRR abs/2310.17110 (2023).
- <span id="page-9-8"></span>[37] Yuqi Zhu, Xiaohan Wang, Jing Chen, Shuofei Qiao, Yixin Ou, Yunzhi Yao, Shumin Deng, Huajun Chen, and Ningyu Zhang. 2023. LLMs for Knowledge Graph Construction and Reasoning: Recent Capabilities and Future Opportunities. CoRR abs/2305.13168 (2023).

### <span id="page-9-15"></span>A Comprehensive Experiment Results with Baselines

We conduct comprehensive experiments on all twenty tasks. Due to the weak OOD task performance of NLGraph and GraphWiz, we have not conducted evaluation on the newly added tasks. Considering these results, we have some new observations:

- Table [8](#page-10-0) shows that Claude and GPT demonstrate extremely strong performance on Node Count and Edge Count tasks. This is because such tasks only require models to focus on very limited but key information. The slightly lagging results from some Tool-Instruction methods are mainly due to incorrect tool name identification, which leads to outcomes that are irrelevant to the tasks.
- Table [9](#page-10-1) shows that GLM-9B and Llama3.1-8B exhibit lower accuracy on tasks such as Maximum Triangle Sum, Degree Count, Shortest Path and Maximum Flow. Upon analysis of experiment results, we discover that these two models tend to decompose complex tasks. For example, in the Shortest Path, the models initially use tools to determine if a path exists between nodes before attempting to compute the shortest path. We consider this to be a rational step in reasoning. However, due to the lack of a multi-step reasoning mechanism, we regard such steps as incorrect during the accuracy evaluation process.

### <span id="page-9-12"></span>B Regular Expressions for Information Extraction

We define the Graph extract regular expression as:

\$(\d+), (\d+). (12)

For tasks with edges that have weights, we add weight to the regular expression to extract the starting and ending nodes of the edges as well as the edge weights. Specifically, for the maximum flow problem, we use capacity instead of weight:

$$(d+), (d+), {weight': s*(d+)},$$
 (13)

$$(d+), (d+), {'capacity': \s^*(d+)}.$$
 (14)

We define the tool name extraction regular expression as:

$$API_name: \s^*(\w+|\n\s^*\w+)". \tag{15}$$

For parameter extraction, we define a general template, the number of parameters to be extracted will be adjusted based on the needs of the task:

$$(?:source\s^*=\s^*(\d+)[,\s]^*target\s^*=\s^*(\d+)). \tag{16}$$

Additionally, to address the potential omission of parameter names during the model's output process, we design a general template to enhance the accuracy of parameter extraction.

$$(?:(?:G,\s^*(\d+),\s^*(\d+).$$
 (17)

#### <span id="page-9-11"></span>C Detailed Graph Reasoning Tasks Definition

The details of twenty graph reasoning tasks are listed in Table [10.](#page-11-0)

### <span id="page-9-14"></span>D Detailed Version of LLMs

Table [11](#page-11-1) presents the detailed version of both open-source and closed-source LLMs used in our experiments.

#### <span id="page-9-13"></span>E Examples of GraphTool-Instruction

Based on three components: Graph-Instruction, Task-Instruction and Parameter-Instruction. We exemplify the details of how Graph-Forge solves the corresponding three subtasks: graph extraction (in Figure [6,](#page-12-0) [7\)](#page-13-0), tool name identification (in Figure [8\)](#page-14-0) and tool parameter extraction (in Figure [9\)](#page-15-0).

#### <span id="page-9-16"></span>F Error Analysis

In this section, we present error cases about the Tool-Instruction methods and our method. Figure [10,](#page-16-0) [11,](#page-17-0) [12](#page-18-0) present the errors of GLM-0520-FC. It should be noted that due to GLM-0520-FC's inability to extract graph edges with weights, we use a one-shot prompt to let GLM-0520-FC output edge list in a triplet form. Figure [13](#page-19-0) shows the omission of the graph edges and tool parameters from GPT-3.5-turbo which causes Syntax Errors. Figure [14](#page-20-0) shows the Mismatch and Syntax Error of Graph-Toolformer. Figure [15](#page-21-1) shows some errors of GraphForge.

<span id="page-10-0"></span>Table 8: Experiment with CoT and Text-Instruction methods on WL-Graph. The uppercase letter C represents Count in tasks, and the uppercase letter E represents Existence in tasks. For conciseness, Claude-3-haiku, Claude-3-sonnet, Claude-3-opus, GPT-3.5-turbo, GPT-4-turbo and GraphForge are abbreviated as Claude-H, Claude-S, Claude-O, GPT-3.5, GPT-4 and GF, respectively. For the OOD tasks of two Text-Instruction methods, we have not conducted experiments. The best results of Text-Instruction methods and our method are colored: Text, Ours.

|            | Task |          | Claude-H | Claude-S | Claude-O | GPT3.5 | GPT-4 | NLGraph | GraphWiz | Llama𝐺𝐼 | GF   |
|------------|------|----------|----------|----------|----------|--------|-------|---------|----------|---------|------|
|            |      | Cycle    | 48.8     | 52.6     | 75.8     | 59.5   | 68.2  | 72.2    | 79.8     | 97.8    | 99.0 |
|            |      | Triangle | 16.6     | 13.6     | 21.0     | 10.4   | 20.6  | /       | /        | 87.6    | 97.8 |
|            | BGA  | Edge C   | 5.4      | 18.4     | 22.4     | 23.0   | 22.2  | /       | /        | 98.7    | 98.8 |
|            |      | Node C   | 100      | 100      | 100      | 100    | 100   | /       | /        | 98.8    | 100  |
| Undirected |      | Degree C | 4.2      | 16.6     | 32.2     | 8.2    | 29.8  | /       | /        | 96.4    | 97.8 |
|            |      | Edge E   | 76.2     | 83.2     | 94.2     | 82.6   | 96.4  | /       | /        | 90.0    | 94.2 |
|            |      | Node E   | 100      | 100      | 100      | 100    | 100   | /       | /        | 98.2    | 100  |
|            | PGQ  | Path E   | 76.6     | 74.2     | 79.8     | 72.2   | 77.2  | 79.2    | 81.0     | 94.6    | 98.8 |
|            |      | Flow     | 3.6      | 7.8      | 9.8      | 0.6    | 7.8   | 10.8    | 1.0      | 93.4    | 98.6 |
|            |      | Shortest | 8.8      | 11.4     | 21.2     | 24.4   | 25.8  | 28.0    | 7.6      | 93.2    | 98.2 |
|            |      | Cycle    | 50.2     | 53.0     | 73.2     | 68.0   | 64.2  | 70.2    | 76.4     | 96.0    | 99.6 |
|            |      | Topo     | 16.6     | 17.0     | 22.2     | 24.6   | 34.4  | 34.2    | 40.2     | 97.8    | 97.2 |
|            | BGA  | Edge C   | 6.0      | 16.2     | 23.4     | 21.4   | 23.2  | /       | /        | 98.0    | 96.6 |
|            |      | Node C   | 100      | 100      | 100      | 100    | 100   | /       | /        | 98.8    | 99.4 |
| Directed   |      | Degree C | 4.0      | 15.4     | 29.4     | 7.2    | 32.2  | /       | /        | 94.4    | 96.6 |
|            |      | Edge E   | 78.2     | 85.5     | 93.6     | 82.0   | 95.8  | /       | /        | 92.3    | 97.0 |
|            |      | Node E   | 100      | 100      | 100      | 100    | 100   | /       | /        | 99.6    | 100  |
|            | PGQ  | Path E   | 73.2     | 77.0     | 83.2     | 67.6   | 84.0  | 84.2    | 79.6     | 93.0    | 98.2 |
|            |      | Flow     | 4.2      | 7.0      | 12.2     | 8.8    | 9.0   | 11.0    | 2.2      | 92.2    | 98.0 |
|            |      | Shortest | 9.6      | 13.8     | 19.0     | 21.2   | 22.6  | 26.2    | 6.0      | 93.6    | 98.0 |
|            |      | Overall  | 44.1     | 48.1     | 55.6     | 49.1   | 55.7  | 46.2    | 41.5     | 95.2    | 98.2 |

<span id="page-10-1"></span>Table 9: Experiment with Tool-Instruction and GraphTool-Instruction methods on both WL-Graph and EL-Graph. Symbol \* represents model based on Function Calling. For conciseness, Llama3-8B using GraphTool-Instruction without fine-tunind and GraphForge are abbreviated as Llama and GF, respectively. The best results of Tool-Instruction methods and our method in WL-Graph are colored: Tool, Ours and for EL-Graph: Tool, Ours.

|            |      |          |      | Graph-TF |      | GLM4-0520* |      | GPT3.5* |      | GPT4o* | GLM𝐺𝐼 |      | Llama3𝐺𝐼 |      | Llama3.1𝐺𝐼 |      |      | GF   |
|------------|------|----------|------|----------|------|------------|------|---------|------|--------|-------|------|----------|------|------------|------|------|------|
|            | Task |          | WL   | EL       | WL   | EL         | WL   | EL      | WL   | EL     | WL    | EL   | WL       | EL   | WL         | EL   | WL   | EL   |
|            |      | Cycle    | 66.8 | 67.2     | 81.2 | 98.8       | 68.0 | 99.0    | 98.8 | 99.6   | 99.6  | 99.6 | 97.8     | 98.0 | 100        | 99.0 | 99.0 | 99.2 |
|            | BGA  | Triangle | 71.0 | 71.2     | 41.6 | 97.6       | 66.2 | 96.0    | 98.8 | 100    | 80.2  | 85.2 | 87.6     | 91.4 | 40.2       | 46.2 | 97.8 | 99.6 |
|            |      | Edge C   | 75.6 | 70.4     | 88.0 | 99.0       | 68.8 | 100     | 99.2 | 100    | 94.6  | 100  | 98.7     | 98.0 | 92.8       | 99.2 | 98.8 | 100  |
|            |      | Node C   | 77.2 | 78.0     | 90.0 | 100        | 71.6 | 100     | 100  | 100    | 94.8  | 100  | 98.8     | 97.9 | 98.8       | 99.4 | 100  | 100  |
| Undirected |      | Degree C | 50.0 | 50.6     | 90.0 | 97.9       | 58.0 | 99.2    | 99.2 | 100    | 92.0  | 99.2 | 96.4     | 96.8 | 80.0       | 88.8 | 97.8 | 98.8 |
|            |      | Edge E   | 48.0 | 46.8     | 94.0 | 96.0       | 64.8 | 99.4    | 100  | 100    | 97.2  | 99.2 | 90.0     | 92.2 | 98.2       | 100  | 94.2 | 99.2 |
|            | PGQ  | Node E   | 50.2 | 48.9     | 81.0 | 99.2       | 60.2 | 100     | 100  | 100    | 97.6  | 100  | 98.2     | 98.8 | 99.8       | 100  | 100  | 100  |
|            |      | Path     | 44.2 | 41.6     | 84.6 | 99.8       | 59.8 | 99.4    | 100  | 99.2   | 86.0  | 88.8 | 94.6     | 97.4 | 96.8       | 99.2 | 98.8 | 98.4 |
|            |      | Flow     | 38.8 | 40.2     | 37.4 | 96.0       | 52.2 | 96.8    | 98.6 | 98.8   | 96.2  | 100  | 93.4     | 94.2 | 88.8       | 90.0 | 98.6 | 99.2 |
|            |      | Shortest | 63.8 | 67.0     | 42.8 | 97.6       | 60.8 | 99.8    | 98.2 | 100    | 96.8  | 99.8 | 93.2     | 96.8 | 92.8       | 91.2 | 98.2 | 99.2 |
|            |      | Cycle    | 72.0 | 74.0     | 79.0 | 99.4       | 76.2 | 99.6    | 99.4 | 100    | 99.6  | 99.8 | 96.0     | 100  | 99.6       | 100  | 99.6 | 100  |
|            | BGA  | Topo     | 67.0 | 70.2     | 80.0 | 99.2       | 69.6 | 98.6    | 98.4 | 98.0   | 96.6  | 100  | 97.8     | 99.2 | 96.4       | 95.2 | 97.2 | 100  |
|            |      | Edge C   | 70.6 | 74.6     | 79.0 | 98.9       | 64.0 | 100     | 98.9 | 100    | 94.8  | 100  | 98.0     | 98.9 | 93.2       | 99.2 | 96.6 | 100  |
|            |      | Node C   | 77.2 | 78.0     | 80.0 | 100        | 70.8 | 100     | 99.8 | 100    | 94.2  | 100  | 98.8     | 100  | 99.2       | 99.2 | 99.4 | 100  |
| Directed   |      | Degree C | 51.0 | 50.8     | 87.0 | 100        | 58.8 | 98.8    | 98.6 | 100    | 84.8  | 99.2 | 94.4     | 96.0 | 83.0       | 89.6 | 96.6 | 99.4 |
|            |      | Edge E   | 46.2 | 46.0     | 81.0 | 94.6       | 62.0 | 99.2    | 99.6 | 100    | 97.2  | 98.8 | 92.3     | 94.5 | 98.8       | 100  | 97.0 | 97.0 |
|            | PGQ  | Node E   | 50.6 | 52.6     | 82.2 | 99.2       | 64.4 | 100     | 99.8 | 100    | 97.2  | 100  | 99.6     | 100  | 99.8       | 100  | 100  | 100  |
|            |      | Path     | 44.8 | 42.6     | 84.4 | 99.6       | 58.4 | 98.4    | 100  | 100    | 85.2  | 87.6 | 93.0     | 96.6 | 96.2       | 94.4 | 98.2 | 99.2 |
|            |      | Flow     | 42.6 | 46.2     | 35.8 | 98.6       | 49.4 | 96.6    | 98.6 | 100    | 95.6  | 100  | 92.2     | 94.2 | 90.6       | 92.2 | 98.0 | 97.2 |
|            |      | Shortest | 62.6 | 68.2     | 40.2 | 98.0       | 61.8 | 99.2    | 97.2 | 99.2   | 96.2  | 100  | 93.6     | 96.6 | 93.6       | 94.4 | 98.0 | 98.0 |
|            |      | Overall  | 58.5 | 59.3     | 73.0 | 98.5       | 63.3 | 99.0    | 99.2 | 99.7   | 93.8  | 97.9 | 95.2     | 96.7 | 92.0       | 93.9 | 98.2 | 99.2 |

Table 10: Details of Graph Reasoning Tasks.

<span id="page-11-0"></span>

| Task                     | Weighted |          | Graph Type | Description                                                                      | Tool Algorithm     | Time Complexity           |
|--------------------------|----------|----------|------------|----------------------------------------------------------------------------------|--------------------|---------------------------|
|                          |          | Directed | Undirected |                                                                                  |                    |                           |
| Cycle Detection          | %        | !        | !          | Determine whether there exists any cycle in a<br>given graph.                    | DFS                | 𝑂( 𝑉<br>  +  𝐸 )          |
| Maximum Tri<br>angle Sum | !        | %        | !          | Finding the triangle with the largest sum of edge<br>weights in a given graph.   | Brute-force Search | 𝑂( 𝑉<br>3<br> <br>)       |
| Edge Count               | %        | !        | !          | Count the total number of edges in a given<br>graph.                             | Direct Lookup      | 𝑂(1)                      |
| Node Count               | %        | !        | !          | Count the total number of nodes in a given<br>graph.                             | Direct Lookup      | 𝑂(1)                      |
| Topological<br>Sorting   | %        | !        | %          | Arrange the nodes of a given graph in the topo<br>logical order.                 | DFS                | 𝑂( 𝑉<br>  +  𝐸 )          |
| Degree Count             | %        | !        | !          | Count the number of edges connected to a spe<br>cific node in a given graph.     | Direct Lookup      | 𝑂(1)                      |
| Edge Existence           | %        | !        | !          | Determine whether a specific edge exists be<br>tween two nodes in a given graph. | Direct Lookup      | 𝑂(1)                      |
| Node Existence           | %        | !        | !          | Determine whether a specific node exists in a<br>given graph.                    | Direct Lookup      | 𝑂(1)                      |
| Maximum Flow             | !        | !        | !          | Determine the largest amount of flow from a<br>source node to a sink node.       | Edmonds-Karp       | 2<br>𝑂( 𝑉<br>  ·  𝐸 <br>) |
| Path Existence           | %        | !        | !          | Determine whether a specific path exists be<br>tween two nodes in a given graph. | DFS                | 𝑂( 𝑉<br>  +  𝐸 )          |
| Shortest Path            | !        | !        | !          | Determine the minimum distance between two<br>nodes in a given graph.            | Dijkstra           | 2 +  𝐸 )<br>𝑂( 𝑉<br>      |

Table 11: Baseline methods and corresponding models.

<span id="page-11-1"></span>

| Method                | Base Model       | Detail Version           |
|-----------------------|------------------|--------------------------|
|                       | Claude-3-haiku   | claude-3-haiku-20240307  |
|                       | Claude-3-sonnet  | claude-3-sonnet-20240229 |
| Two-shot prompt       | Claude-3-opus    | claude-3-opus-20240229   |
|                       | GPT-3.5-turbo    | gpt-3.5-turbo-0125       |
|                       | GPT-4-turbo      | gpt-4-turbo-2024-04-09   |
|                       | GPT-3.5-turbo-FC | gpt-3.5-turbo-0125       |
| Function Calling      | GPT-4-turbo-FC   | gpt-4-turbo-2024-04-09   |
|                       | GLM4-0520-FC     | GLM4-0520                |
|                       | GLM4-9B          | GLM4-9B-Chat             |
| GraphTool-Instruction | Llama3-8B        | Llama3-8B-Instruct       |
|                       | Llama3.1-8B      | Llama3.1-8B-Instruct     |

## **Graph-Instruction for EL-Graph**

<span id="page-12-0"></span>You are GraphForge to help me with graph reasoning tasks, and you will be assigned a graph reasoning task along with a graph path. Your initial task is to extract the graph object. The graph is stored in an edgelist file, you only need to provide me with the file path, and I will return the graph to you. Here is an example:

Input:

Q: Given a directed graph and a path, The edges are in the egdelist file, the path is: **/home/GraphTools/EL\_graph/Shortest/data/shortest0.edgelist**. The task is: you need to find the minimum distance between a given pair of nodes. The nodes in question are (16, 12). Output:

path: "**/home/GraphTools/EL\_graph/Shortest/data/shortest0.edgelist**"

Now here is a new task: Q:

### **Graph Task**

Given a directed graph and a path, the edges are in the egdelist file, the path is: **/home/Task/Gtools/GraphType/EL/Flow/data/flow100.edgelist**. The task is: you need to calculate the shortest route from one node to another. The nodes in question are (13, 4).",

### **GraphForge Output**

Path: "**/home/Task/Gtools/GraphType/EL/Flow/data/flow100.edgelist**"

Figure 6: Graph-Instruction for Exceeds Limit Graph (EL-Graph). Given the size constraints of EL-Graph, it becomes hard to extract complete graph structure information based on natural language. Therefore, we replace the graph with the file path. For EL-Graph, a one-shot prompt is used to direct LLMs to identify and extract the file path, enabling tools to retrieve graph structure information from the specified path.

### **Graph-Instruction for WL-Graph**

<span id="page-13-0"></span>You are GraphForge to help me with graph reasoning tasks, you will be given a full graph, your first mission is to extract graph object in the format I give you, the graph may have weights, so there are two types.

Please note that the edges of the graph to be extracted are not necessarily sorted in ascending order, so just extract them in the given order.

Here are some examples:

#### **has weight:**

*Input:*

 Given an weighted undirected graph, The edges are: [(0, 1, {'weight': 1}), (0, 5, {'weight': 9}), (0, 6, {'weight': 6}), (0, 7, {'weight': 2}), (0, 8, {'weight': 2}), (0, 9, {'weight': 9}), (0, 10, {'weight': 5}), (0, 2, {'weight': 9})]. The task is: you need to determine the number of nodes in the graph.

*Output:*

 G: [(0, 1, {'weight': 1}), (0, 5, {'weight': 9}), (0, 6, {'weight': 6}), (0, 7, {'weight': 2}), (0, 8, {'weight': 2}), (0, 9, {'weight': 9}), (0, 10, {'weight': 5}), (0, 2, {'weight': 9})]

#### **without weight:**

*Input:*

 Given a graph and an path, you need to determine whether there is a path between the two nodes. The edges are: [(5, 6), (6, 8), (8, 9), (0, 1), (0, 5), (1, 6), (2, 8), (3, 4), (3, 6), (0, 6), (0, 7), (1, 2), (1, 4), (1, 5), ]. The task is: you need to find if there is a path between node 19 and node 17.

*Output:*

G: [(5, 6), (6, 8), (8, 9), (0, 1), (0, 5), (1, 6), (2, 8), (3, 4), (3, 6), (0, 6), (0, 7), (1, 2), (1, 4), (1, 5)]

Now here is a new task:

*Input:*

## **Graph Task**

Given a directed graph and a path, The edges are: **[(0, 1, {'weight': 15}), (0, 2, {'weight': 66}), (0, 3, {'weight': 84}), (0, 5, {'weight': 92}), (0, 7, {'weight': 27}), (1, 4, {'weight': 95}), (1, 7, {'weight': 20}), (2, 3, {'weight': 63}), (3, 1, {'weight': 67}), (3, 2, {'weight': 66}), (3, 4, {'weight': 85}), (3, 7, {'weight': 84}), (4, 1, {'weight': 41}), (4, 5, {'weight': 53}), (4, 6, {'weight': 19}), (5, 1, {'weight': 43}), (5, 2, {'weight': 37}), (5, 6, {'weight': 89}), (5, 7, {'weight': 72}), (6, 1, {'weight': 3}), (6, 4, {'weight': 70}), (7, 0, {'weight': 21}), (7, 3, {'weight': 59}), (7, 4, {'weight': 60})]**. The task is: you need to determine the shortest path between two specific nodes in the graph. The nodes in question are (1, 5).

### **GraphForge Output**

G: **[(0, 1, {'weight': 15}), (0, 2, {'weight': 66}), (0, 3, {'weight': 84}), (0, 5, {'weight': 92}), (0, 7, {'weight': 27}), (1, 4, {'weight': 95}), (1, 7, {'weight': 20}), (2, 3, {'weight': 63}), (3, 1, {'weight': 67}), (3, 2, {'weight': 66}), (3, 4, {'weight': 85}), (3, 7, {'weight': 84}), (4, 1, {'weight': 41}), (4, 5, {'weight': 53}), (4, 6, {'weight': 19}), (5, 1, {'weight': 43}), (5, 2, {'weight': 37}), (5, 6, {'weight': 89}), (5, 7, {'weight': 72}), (6, 1, {'weight': 3}), (6, 4, {'weight': 70}), (7, 0, {'weight': 21}), (7, 3, {'weight': 59}), (7, 4, {'weight': 60})]**

Figure 7: Graph-Instruction for Within Limit Graph (WL-Graph), we employ a Two-shot Prompt of extracting graph information for both weighted and unweighted graphs in a list format of NetworkX.

### **Task-Instruction**

```
You are GraphForge, you can use many tools(APIs) to do the following task.
```

First I will give you the task description, and your task start.

You need to give your thought to analyze with a function call to actually excute your thought. Your output should follow this format:

Thought:

Tool\_Name:

Tool\_Para:

#### Remember:

- 1.All the thought is short, at most in 5 sentence.
- 2. Remember: The graph is organized in the form of NetworkX, using G as the representative.

----

Specifically, you have access to the following Tools:

```
[
```

{'name': '**shortest\_path**',

 'description': 'Given a graph G, a source node and a target node, compute shortest paths in the graph.', 'parameters': **(graph = G, path\_source= , path\_target= )**, 'return\_type': List

 }, ….

{'name': 'maximum\_triangle\_sum',

'description': 'Given a graph G, find the maximum sum of weights for any connected triplet of nodes.',

 'parameters': (graph = G), 'return\_type': Int

 }, ]

# **Graph Task**

Given a directed graph and a path, The edges are: [(0, 1, {'weight': 15}), (0, 2, {'weight': 66}), (0, 3, {'weight': 84}), (0, 5, {'weight': 92}), (0, 7, {'weight': 27}), (1, 4, {'weight': 95}), (1, 7, {'weight': 20}), (2, 3, {'weight': 63}), (3, 1, {'weight': 67}), (3, 2, {'weight': 66}), (3, 4, {'weight': 85}), (3, 7, {'weight': 84}), (4, 1, {'weight': 41}), (4, 5, {'weight': 53}), (4, 6, {'weight': 19}), (5, 1, {'weight': 43}), (5, 2, {'weight': 37}), (5, 6, {'weight': 89}), (5, 7, {'weight': 72}), (6, 1, {'weight': 3}), (6, 4, {'weight': 70}), (7, 0, {'weight': 21}), (7, 3, {'weight': 59}), (7, 4, {'weight': 60})]. The task is: you need to **determine the shortest path between two specific nodes in the graph**. The nodes in question are **(1, 5)**.

## **GraphForge Output**

#### Thought:

We need to find the minimum distance between two given nodes **(1, 5)** in a directed graph. To do this, we can use the shortest\_path function, which computes the shortest paths in the graph.

**Tool\_Name: shortest\_path**

**Tool\_Para: graph = G, path\_source=1, path\_target=5**

Figure 8: The details of Task-Instruction. Based on a set of tools, Task-Instruction guides LLMs to choose the right graph tools for solving graph reasoning tasks, along with constraints on the output formats of tools.

### <span id="page-15-0"></span>[ {'name': '**shortest\_path**', 'description': 'Given a graph G, a source node and a target node, compute shortest paths in the graph.', 'parameters': **(graph = G, path\_source= , path\_target= )**, 'return\_type': List }, …. {'name': 'maximum\_triangle\_sum', 'description': 'Given a graph G, find the maximum sum of weights for any connected triplet of nodes.', 'parameters': (graph = G), 'return\_type': Int }, ] **Tool Template** You have chosen a Tool: shortest\_path The answer is correct, keep the original answer and the parameters' order, since I have get the Tool\_Name so I only need you to provide Tool\_Para strictly following my template definition. The example is as follow: Tool\_Para: (graph = G, path\_source= , path\_target= ) **Parameter-Instruction** Thought: We need to find the minimum distance between two given nodes **(1, 5)** in a directed graph. To do this, we can use the shortest\_path function, which computes the shortest paths in the graph. **Tool\_Name: shortest\_path Tool\_para: graph = G, path\_source=(1, 5) , path\_target=** *Retriever* **Tool\_Name: shortest\_path** {'name': '**shortest\_path**', 'description': 'Given a graph G, a source node and a target node, compute shortest paths in the graph.', 'parameters': **(graph = G, path\_source= , path\_target= )**, 'return\_type': List }, **Tool Template** Tool\_Para: (graph = G, path\_source=1, path\_target=5) **GraphForge Output**

Figure 9: The details of Parameter-Instruction. We first illustrate a possible error (e.g., an incorrect order causes Syntax Error) from GraphForge's output based on Task-Instruction. We define a Tool Template Retriever to retrieve the predefined format of parameters according to the Tool Name identified from Task-Instruction. Then we let GraphForge to extract the parameter based on Parameter-Instruction concatenated with the retrieval result.

### **Errors of GLM-0520-FC**

### **Graph Task**

<span id="page-16-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the shortest path between two specific nodes in the graph. The nodes in question are (5, 15).

### **Tool List for Function Calling**

```
"parameters": {
 "type": "object",
 "properties": {
 "G": {
 "type": "string",
 "description": "The graph G is the graph object specified in the problem, where the 
graph object is a list. For example: [(0, 1, {'weight': 1}), (0, 5, {'weight': 9}), (0, 7, {'weight': 10})]."
 },
 "path_source": {
 "type": "integer", 
 "description": "The source node of the path.",
 },
 "path_target": {
 "type": "integer", 
 "description": "The target node of the path.",
 },
 },
 "required": ["G","path_source","path_target"],
 },
```

## **GLM-0520-FC Output**

```
"tool_calls": [
 {
 "id": "call_xxxx",
 "function": {
 "name": "is_path_graphExistance",
 "arguments": "{"G": "[[(0, 1, {'weight': 40}"
 }
 }
 ]
                                         Name Mismatch
                                         Syntax Error
```

Figure 10: Errors of GLM-0520-FC. For each LLM based on Function Calling, we provide the Tool List following their specified format. Additionally, to ensure the accuracy of graph information extraction, we set different prompts for graph extraction. This Figure shows both the Name Mismatch and Syntax Error happeneded in one case. Notably, we have found that GLM-0520-FC lacks the capability to process weighted graphs, as each result returned contains only a single edge. Consequently, we have made some modifications, as shown in Figure [11,](#page-17-0) specifically for GLM-0520-FC.

### **Errors of GLM-0520-FC**

### **Graph Task**

<span id="page-17-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the shortest path between two specific nodes in the graph. The nodes in question are (5, 15).

### **Tool List for Function Calling**

```
"parameters": {
 "type": "object",
 "properties": {
 "G": {
 "type": "string",
 "description": "The graph G is the graph object specified in the problem, where the 
graph object is a list. If the edge has weights like [(0, 1, {'weight': 1}), (0, 5, {'weight': 9})], change 
to this format [(0, 1, 1), (0, 5, 9)]."
 },
 "path_source": {
 "type": "integer", 
 "description": "The source node of the path.",
 },
 "path_target": {
 "type": "integer", 
 "description": "The target node of the path.",
 },
 },
 "required": ["G","path_source","path_target"],
 },
                        GLM-0520-FC Output
"tool_calls": [
 {
 "id": "call_xxxx",
 "function": {
 "name": "shortest_path",
 "arguments": "{"G": "[[0, 1, 40], [0, 3, 4], [0, 4, 
18], … [16, 10, 91]]", "path_source": 5, "path_target": 15}"
 }
 }
 ]
                                                        Syntax Error
```

Figure 11: Errors of GLM-0520-FC. Due to the case observed in Figure [10,](#page-16-0) we design a different prompt for GLM-0520-FC to convert weighted edges into triples. This alleviates the model's inability to recognize graph information, but Syntax Errors still occur.

### **Errors of GLM-0520-FC**

### **Graph Task**

<span id="page-18-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the shortest path between two specific nodes in the graph. The nodes in question are (5, 15).

### **Tool List for Function Calling**

```
"parameters": {
 "type": "object",
 "properties": {
 "G": {
 "type": "string",
 "description": "The graph G is the graph object specified in the problem, where the 
graph object is a list. If the edge has weights like [(0, 1, {'weight': 1}), (0, 5, {'weight': 9})], change 
to this format [(0, 1, 1), (0, 5, 9)]."
 },
 "path_source": {
 "type": "integer", 
 "description": "The source node of the path.",
 },
 "path_target": {
 "type": "integer", 
 "description": "The target node of the path.",
 },
 },
 "required": ["G","path_source","path_target"],
 },
```

## **GLM-0520-FC Output**

```
 "role": "assistant",
 "content": "To ascertain the shortest path length 
between two nodes in a directed graph with weighted edges, we should 
use the `shortest_path` API. This API will compute the shortest path 
between the specified source and target nodes.\n\nHere is the 
response:\n\nTo find the shortest path length between nodes 5 and 15 
in the given graph, we will use the `shortest_path` API.",
 "function_call": null,
 "tool_calls": []
```

"message": {

}

*Syntax Error*

Figure 12: Errors of GLM-0520-FC. Apart from above Syntax Errors, we have found some randomly occurring instances of missing parameters. By observing the content returned by the API, we analyze that the model ignores graph information during the extraction process, resulting in no return results.

### **Errors of GPT-3.5-turbo-FC**

## **Graph Task**

<span id="page-19-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the shortest path between two specific nodes in the graph. The nodes in question are (5, 15).

### **Tool List for Function Calling**

```
"parameters": {
 "type": "object",
 "properties": {
 "G": {
 "type": "string",
 "description": "The graph G is the graph object specified in the problem, where the 
graph object is a list. For example: [(0, 1, {'weight': 1}), (0, 5, {'weight': 9}), (0, 7, {'weight': 10})]."
 },
 "path_source": {
 "type": "integer", 
 "description": "The source node of the path.",
 },
 "path_target": {
 "type": "integer", 
 "description": "The target node of the path.",
 },
 },
 "required": ["G","path_source","path_target"],
 },
```

## **GPT-3.5-turbo-FC Output**

```
"tool_calls": [
 {
 "id": "call_xxxx",
 "function": {
 "name": "shortest_path",
 "arguments": "{"G":"[(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (6, 0, 
{'weight': 50}), (6,... 6, 7, 69), (6, 9, 61), (6, 10, 22), (6, 11, 35), (7, 1, 80), (7, 2, 22), (7, 3, 71), (7, 
4, 62), (7, 5, 73), (7, 6, 12), (7, 9, 2), (7, 11, 6), (8, 0, 42), (8, 2, 81), (8, 3, 59), (8, 4, 6), (8, 5, 7), (8, 
12, 54), (9, 3, 17), (9, 4, 96), (9, 6, 4), (9, 8, 33), (9, 11, 61), (10, 4, 20), (10, 5, 52), (10, 6, 25), (10, 
7, 92), (10, 9, 47), (10, 11, 57), (10, 13, 61), (11, 0, 11), (11, 1, 26), (11, 4, 48), (11, 5, 16), (11, 6, 
89), (11, 12, 75), (11, 13, 72), (12, 0, 24), (12, 6, 61), (12, 9, 26), (12, 10, 88)..."}"
 } } ] Syntax Error
```

Figure 13: Errors of GPT-3.5-turbo-FC. For each LLM based on Function Calling, we provide the Tool List following their specified format. Additionally, to ensure the accuracy of graph information extraction, we set different prompts for graph extraction. However, we still find some randomly occurring instances of missing parameters, which cause Syntax Errors.

### **Errors of Graph-Toolformer**

### **Original Graph Task**

<span id="page-20-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the **shortest path** between two specific nodes in the graph. The nodes in question are **(5, 15).**

### **Graph Task for Graph-Toolformer**

The edges in graph G are: in an edgelist file. In the G graph, the mission is Determine the shortest path between two specific nodes in the graph. the path between node #5 and node #15 is [TBR].

### **Sytnax Error of Graph-Toolformer**

In the G graph, the mission is Determine the shortest path between two specific nodes in the graph. the path between node #5 and node #15 is

[GR(GL(GJ(GF(GE(GD(GC(GB(GA#5),GA),GB),GC),GD),GE),GF),GJ),GL,GR].

*Syntax Error*

## **Name Mismatch of Graph-Toolformer**

In the G graph, the path between node#5 and node#15 is [GR(GL("gpr", {"G"}), "toolx:path", "node#5", "node#15")-->r].

*Name Mismtach*

## **Para Mismatch of Graph-Toolformer**

In the G graph, the path between node#5 and node#15 is [GR(GL("gpr", {"G"}), "toolx:shortest\_path", "node", "node#5#15")-->r].

*Para Mismtach*

Figure 14: Errors of Graph-Toolformer. We transform the original task into a special instruction format for Graph-Toolformer. When checking the output, we have found various errors associated with Graph-Toolformer.

### **Errors of GraphForge**

### **Graph Task**

<span id="page-21-1"></span><span id="page-21-0"></span>Given a directed graph and a path, the edges are: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 10, {'weight': 91})]. The task is: you need to determine the **shortest path** between two specific nodes in the graph. The nodes in question are **(5, 15).**

### **Graph Mismatch of GraphForge**

G: [(0, 1, {'weight': 40}), (0, 3, {'weight': 4}), … , (16, 1, {'weight': 9})] *Graph Mismtach*

## **Name Mismatch of GraphForge**

#### Thought:

We need to check if the path between nodes (5, 15) exists in the graph and find the shortest connection between them.

Tool\_Name: is\_path\_graphExistance *Name Mismtach*

Tool\_Para: G, path\_source=5, path\_target=15",

# **Para Mismatch of GraphForge**

Tool\_Para: (graph = G, path\_source = 15, path\_target = 5)

*Para Mismtach*

Figure 15: Errors of GraphForge. We have found that Graph Mismatch may occur when the input content is very long. Additionally, there is a small probability that GraphForge will have a tool misidentification, leading to a Name Mismatch. Before we implement the Parameter-Instruction, the model frequently exhibits incorrect order of parameters. This issue has almost disappeared after applying the Parameter-Instruction.