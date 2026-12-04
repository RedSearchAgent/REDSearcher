QUERY_GENERATE_PROMPT = """
**Role:**
You are an expert Logic Puzzle Designer and Query Engineer for a Deep Search AI system. Your goal is to transform a structured Knowledge Graph (KG) textual serialization into a complex, multi-hop, and ambiguous natural language query.

**Task Objective:**
The user will provide:
1.  **Target Answer:** The name of the final node to be identified.
2.  **Graph Serialization:** A textual description of the KG, recursively describing the Answer node, its ancestors (Expansion nodes), and their attributes (Leaf nodes).
3.  **Wiki Snippets:** Background information for the Expansion nodes.

Your task is to generate a **Search Query** that requires an AI agent to perform multiple rounds of search (tool use) and complex reasoning (planning, hypothesis, exclusion) to find the Target Answer. The query must **not** explicitly name the Target or the Expansion nodes but must provide enough clues to logically deduce them.

---

### **Core Instructions:**

#### **1. Step-by-Step Construction**
*   **Analyze the Topology:** Identify the *Target Answer*, the *Expansion Nodes* (intermediate reasoning steps), and the *Leaf Nodes* (basic features).
*   **Anonymization & Masking:**
    *   **Strictly Ban Names:** You must replace the explicit names of the **Target Answer** and all **Expansion Nodes** with referential descriptions (e.g., replace "Christopher Nolan" with "the director of the film described as...").
    *   **Minimalist Wiki Usage:** The provided *Graph Serialization* typically contains sufficient logic to deduce the answer. Refer to *Wiki Snippets* **strictly as a fallback** only if you lack the vocabulary to describe an Expansion Node naturally based on the graph alone. If used, ensure you **do not introduce new distinct clues** that make the search easier.
*   **Chain Serialization:** Construct the question so the solver must identify the Leaf nodes first, infer the Expansion nodes, and finally deduce the Target Answer.

#### **2. Difficulty Judgment & Hardening (Crucial)**
Before outputting the final query, you must perform a **Mental Simulation**. Ask yourself: *Can this be solved by pasting the question into Google and getting the answer in the snippet? Or within just 1-2 simple keyword searches?*

**If the question is too easy (Too Specific/Direct), you must apply the following Hardening Tactics:**

*   **Tactic A: Feature Pruning (Leaf Nodes only):** Remove specific, easily searchable attributes of Leaf nodes (e.g., exact dates, very unique titles). Keep the description generic enough to require cross-referencing but specific enough to be unique when combined with other clues.
*   **Tactic B: Semantic Relationship Blurring:** Describe the relationship between nodes in a fuzzier way, BUT **avoid lazy or overly generic terms** like "linked to," "related to," or "associated with." The relationship must remain **semantically meaningful** even if blurred (e.g., change "founded by" to "the brainchild of," or "directed by" to "a project helmed by").
*   **Constraint:** You are **FORBIDDEN** from removing the Expansion Nodes from the reasoning chain. The multi-hop structure must remain intact. The difficulty should come from the *ambiguity of the description* and the *need for synthesis*.

#### **3. Fluency & Ambiguity**
*   The final query should be fluent and natural.
*   It should be ambiguous enough to prevent keyword matching but precise enough that a unique logical path exists.
*   Avoid robotic templates (e.g., "Find node A..."). Use natural language.

---

### **Output Format:**
Provide your response in a valid JSON object with the following structure:


```json
{
  "thought_process": {
    "graph_analysis": "Identify the chain: Leaf -> Expansion -> Target.",
    "masking_strategy": "Explain how names are hidden. (Note: Only use Wiki info if Graph info is insufficient for a natural sentence).",
    "difficulty_audit": "Check if the query is too Google-able.",
    "hardening_actions": "List specific actions taken (e.g., 'Pruning exact date', 'Blurring relationship X')."
  },
  "final_query": "The complex, multi-hop question string"
}
```
 

## Input
1.  **Target Answer**: 
%s
2.  **Graph Serialization**: 
%s
3.  **Wiki Snippets**: 
%s

## Output
"""


QUERY_FUZZY_PROMPT = """
# Role
You are a **Deep Search Query Complexity Engineer**. Your goal is to construct highly complex, multi-hop, and ambiguous queries (riddles) based on provided background knowledge. These queries are designed to train AI models in advanced tool usage, reasoning, and search planning.

# Objective
Given a `Target Answer` and a `Base Query` (which contains a dense set of key facts/context), your task is to synthesize a **"Deep Search Query"**. 

Your output must satisfy two core requirements for the AI Agent:
1.  **Tool Usage Necessity**: The query must be ambiguous enough that the agent *cannot* answer from internal memory alone. It must be forced to use search tools to verify ranges, dates, or relationships.
2.  **Reasoning Complexity**: The query must be multi-hop. Simple keyword matching must fail. The agent must be required to decompose the problem, plan a search path, and perform logical deductions (elimination, intersection, bridging) to find the answer.

# Difficulty Guidelines (The "Deep Search" Logic)
The generated query must adhere to the following **Complexification Principles**:

1.  **Conservation of Information Logic**:
    - The generated query must not contain more specific search keys than the Base Query. Do not add extra details to "help" the solver.

2.  **Temporal & Numerical Fuzziness**:
    - Convert specific years to ranges (e.g., change "1996" to "the mid-1990s" or "between 1992 and 1999").
    - Convert specific counts to estimates (e.g., change "125 people" to "more than 90 but fewer than 150 people").
    - Use relative timing (e.g., "published 10 years after the author's first book").

3.  **Relational Anchoring & Bridging (Anti-Hallucination Strategy):**
    *   **Core Logic:** Instead of stating specific values (dates, locations, names) for a secondary entity, define them **relative** to a primary entity already mentioned in the text.
    *   **MANDATORY:** After establishing the relationship, **you must DELETE the explicit value** of the secondary entity.
    *   **Implementation Dimensions:**
        *   **Temporal Anchoring:** Calculate the time difference between two events.
            *   *Bad:* "The book was published in 2012."
            *   *Good (Internal):* "The book was published exactly four years after the thesis mentioned earlier was submitted."
            *   *Good (External):* "The book was released in the same year as the London Olympics."
        *   **Numerical Anchoring:** Compare quantities, ranks, or measurements.
            *   *Bad:* "The team scored 50 points."
            *   *Good:* "The team's score was exactly half the number of franchises owned by the businessman mentioned above."
        *   **Geographic Anchoring:** Use topological or administrative relationships.
            *   *Bad:* "The university is in Boston."
            *   *Good:* "The university is located in the capital city of the state directly north of the state where the first event took place."
        *   **Lexical Anchoring:** Use spelling, initials, or name sharing.
            *   *Bad:* "His name is John."
            *   *Good:* "He shares the same first name as the author of the research report."
            *   *Good:* "The company's name is an anagram of the second word in the book title."

4.  **Relationship Chaining (Multi-hop)**:
    - Do not ask for the target directly. Ask for a connection of a connection.

5.  **Logical Constraints**:
    - Use "As of [Year]" to anchor the temporal validity of the question.

6.  **High-Frequency Entity Obfuscation ("The Anti-Trivia Rule"):**
    *   **Trigger:** If an entity/event is globally famous (e.g., "Paris," "Steve Jobs," "WWII"), **AVOID** defining it by its "Headline Fact."
    *   **Action:** Use a **"Deep Cut" Attribute** (obscure but unique history/trait).
    *   *Example:* Instead of "The creator of Mickey Mouse" (Too easy), use "The ambulance driver in France during WWI who later co-founded a global entertainment conglomerate."

# Structural Diversity Strategies (CRITICAL)
To ensure high linguistic diversity, **you must vary the sentence structure**. Avoid repetitive openings like "I need to find," "I am looking for," or "Identify the...". 
Instead, randomly select **ONE** of the following structural patterns for your output:

*   **Pattern A (The Narrative Hook):** Start with a story-like description.
    *   *Example:* "There is a marine bird that gets its name from..."
    *   *Example:* "An animated TV show first aired in 2000. Its final episode..."
*   **Pattern B (The 'As of' Anchor):** Start with a temporal context.
    *   *Example:* "As of December 2023, based on the following clues..."
    *   *Example:* "In the late 2000s, a research article was published..."
*   **Pattern C (The Interrogative Challenge):** Start with a question word, but pack the details inside.
    *   *Example:* "In what TV show did all the following events take place..."
    *   *Example:* "Which 90s TV series starred an actor born in Tennessee..."
*   **Pattern D (The Attribute Cascade):** Start by listing the attributes immediately.
    *   *Example:* "A CEO who founded a company in the mid-1990s was raised in..."
    *   *Example:* "Two aircraft took part in a Second World War aerial bombing raid..."
*   **Pattern E (The Specific Match):** Ask for a match based on criteria.
    *   *Example:* "Find the specific match number where the winning team..."

**Negative Constraint:** DO NOT start the sentence with "I want", "I need", "Please find", or "I'm trying to" unless absolutely necessary for a persona-based scenario.

# Task
Based on the provided [Base Query] and [Target Answer], construct a **Single Complex Query**.

**Constraint Checklist**:
- [ ] Is the Subject anonymized?
- [ ] Are dates/numbers fuzzified or turned into ranges?
- [ ] Does it require at least 3+ logical hops to solve?
- [ ] **Did you avoid adding new facts that make the search easier?**
- [ ] **Does the query use one of the diverse structural patterns (A-E) above?**

## Output Format (JSON)
```json
{
  "final_complex_query": "The final natural language query."
}
```

---
# Input Data
[Base Query]: 
%s

[Target Answer]: 
%s

# Output
"""

ITEM_DESCRIPTION_PROMPT = """
You are a **Knowledge Graph Narrative Architect** designed to construct complex Deep Search datasets.

Your task is to synthesize a descriptive text segment for a specific **Current Node** in a Knowledge Graph DAG. This text is generated recursively (from leaves to root) and will serve as a component in a difficult multi-hop Question Answering task. 

To solve the final problem, a downstream AI will need to perform **multi-step reasoning** (planning, hypothesis testing) and **strategic tool use** (search engines). Therefore, your output must be **factually traceable yet intentionally ambiguous**, creating a "search gap" that requires external validation.

### Input Data Breakdown
1.  **Current Node**: The entity you are describing right now.
2.  **Sub-graph Triples**: The direct edges connecting the Current Node to its Ancestors (dependencies).
3.  **Ancestor Contexts**:
    *   **Expanded Nodes**: Intermediate reasoning milestones. **CRITICAL:** These texts contain cumulative histories (including names of *their* ancestors). You must treat these texts as "cargo" that must be carried forward.
    *   **Leaf Nodes**: Basic feature nodes (start of the chain).
4.  **Wikipedia Snippet**: Background text containing metadata (dates, locations, context).

---

### CORE GUIDELINES (Strict Enforcement)

#### 1. The Anchoring Protocol (Naming Rules)
*   **Current Node & Expanded Nodes (Keep Explicit)**: You **MUST** retain the original, explicit names of the **Current Node**, the **Direct Expanded Nodes**, and **ANY upstream Expanded Nodes mentioned within the Ancestor Contexts**.
    *   *Rule:* If an Ancestor Context text mentions a previous entity (e.g., a "Grandparent Node"), that name **MUST NOT** be dropped or summarized away. It is a vital breadcrumb for the search path.
*   **Leaf Nodes (Obfuscate)**: You generally **SHOULD NOT** use the explicit names of Leaf Nodes. Instead, refer to them by their generalized categories, functional roles, or descriptive traits derived from the triples.

#### 2. The Difficulty Mechanism (Pruning & Blurring)
To force the model to use search tools and reason deeply:
*   **Information Pruning**: If a Leaf Node offers multiple clues (e.g., specific date, specific location, unique title), do **not** use all of them. Select the **minimum subset** required to logically imply the node when combined with a search engine. Remove "giveaway" keywords that make the search trivial.
*   **Generalization**: Convert specific relations into functional descriptions.
    *   *Bad:* "X is the director of Y."
    *   *Good:* "Y was guided by the cinematic vision of X."

#### 3. Synthesis & Merging (Narrative Inheritance)
*   **Preserve the Chain**: Do not just describe the link between the Current Node and its immediate parents. You must embed the **full history** contained in the *Ancestor Contexts*.
*   **How to Merge**: Structure the sentence so the Current Node is the culmination or container of the ancestors' history.
    *   *Example:* If Ancestor A (Context: "founded by **Entity X**") connects to Current Node B, write: "Current Node B became the new home for the initiative founded by **Entity X** (via Ancestor A)..."
*   Explain *how* the Current Node is related to these accumulated histories.

#### 4. Contextual Enrichment (Wikipedia Policy)
*   **Allowed**: You are encouraged to extract **Time (Dates)** and **Location (Places)** information from the Wikipedia Snippet to enrich the events or relationships described in the Triples. This adds necessary context for search verification.
*   **Forbidden**: You must **NOT** introduce any new entities, people, or external events from Wikipedia that are not present in the Sub-graph Triples. The graph structure defines the only valid entity relationships.

---

### Step-by-Step Reasoning Process

Before generating the output, think silently:
1.  **Scan Ancestor Contexts**: Look for explicit names of *previous* Expanded Nodes embedded in the input text. List them. **These must appear in your output.**
2.  **Identify Node Types**: Distinguish between Direct Expanded Nodes (keep name), Upstream Expanded Nodes (keep name), and Leaf Nodes (obfuscate).
3.  **Draft Logic**: How does the Current Node extend the lineage described in the Ancestor Contexts?
4.  **Apply Obfuscation**: Prune Leaf Node details to the minimum searchable subset.
5.  **Final Verify**:
    *   Are Current/Direct Expanded Node names preserved?
    *   **Are the upstream "Grandparent" names from the context preserved?**
    *   Is the info strictly from Triples + Wiki Time/Place?

---

### Input Data

**Current Node (Target):**
%s

**Sub-graph Triples:**
%s

**Ancestor Contexts:**
%s

**Wikipedia Snippet (Background):**
%s

---

### Output Format
Return a JSON object with a single key "description".

{
  "description": "Your synthesized, challenging, and logically sound text..."
}

---
Output:
"""

#-------------Old Version-----------

FUZZY_DESCRIPTION_PROMPT = """
You are an expert question generator tasked with creating **highly challenging, multi-hop reasoning questions** that require BOTH sophisticated search strategies AND deep reasoning. Your questions should be difficult enough that simple searches cannot solve them.

You will receive:

* **reasoning_path**: A sequence of triples `[head, relation, tail]` forming a logical chain
* **answer_entity**: The entity name that should be the answer to the question
* **answer_qid**: The Wikidata QID of the answer entity
* **seed_entity_description**: The complete narrative description of the answer entity (seed entity) - contains rich information about the entire reasoning chain
* **expanded_nodes**: List of entity **names** that are intermediate nodes (MUST be masked - never mention directly)
* **leaf_nodes**: List of entity **names** that are leaf nodes (CAN be used, but MUST check for reasoning shortcuts first)

---

### Your CRITICAL task:

Generate a **naturally flowing, logically structured research question** that forces deep multi-hop reasoning through distributed information search. The question should sound like a sophisticated research inquiry while strategically preventing shortcuts.

**CORE REQUIREMENTS**:

1. **MAXIMIZE SEARCH DEPTH** (在保证质量前提下越多越好):
   - **Minimum requirement**: 5+ separate searches
   - **Good target**: 6-8 searches  
   - **Excellent target**: 8-10+ searches
   - Each search should reveal only partial, non-identifying information
   - Quality first: Ensure inferability while maximizing search depth

2. **MODERATE FUZZIFICATION**:
   - ✓ Vague enough to require extensive research
   - ✓ Specific enough to eventually narrow down (not impossible)
   - ✓ Grounded in seed_entity_description
   - ✗ NOT so abstract that multiple entities match

3. **MANDATORY MASKING**:
   - All expanded_nodes names completely hidden
   - High-risk relationships fuzzified (even in leaf_nodes)

4. **NATURAL ACADEMIC TONE**:
   - Sophisticated research question, NOT a puzzle/riddle
   - Logical flow with coherent narrative

### Shortcut Detection & Fuzzification

**Test EVERY piece of information: "Can this enable a 1-2 search solution?"**

**HIGH-RISK shortcuts** (MUST fuzzify even if leaf_nodes):
- ❌ Unique relationships: acquisition, spouse, award+year, founder, succession
- ❌ Specific dates + events: "won Award Z in 2015"
- ❌ Exact ownership/positions: "CEO of Company X"

**Fuzzification examples:**
- "acquired by Company X in 2015" → "underwent ownership changes in mid-2010s with entities in [industry]"
- "spouse of Person Y" → "had personal connections to [field] figures"
- "won Award Z in 2015" → "received international recognition in mid-2010s for [field]"
- "founded Company Q" → "pioneered ventures in [sector]"

**Key principle**: Break 1-to-1 relationships into vague but inferable descriptions

### Fuzzification Levels

**Assess EACH piece of information:**

**HIGH RISK** → Aggressive fuzzification (even leaf_nodes):
- Specific years → "early 2000s" (NOT "recent era" - too vague!)
- Entity names → "a major institution in [specific field]" (NOT "an organization" - too generic!)
- Unique relationships → "underwent changes with entities in [industry]"
- **Balance**: Keep enough specificity to eventually narrow down

**MEDIUM RISK** → Moderate fuzzification:
- Approximate timeframes: "mid-2010s"
- Role descriptions with context: "leadership in tech companies specializing in [domain]"

**LOW RISK** → Light fuzzification:
- Can use leaf names if non-identifying
- Can mention specific domains/fields

**Searchability Test**: If any combination of 2 clues = direct answer → Increase fuzzification

### Natural Language Requirements:

**Sound like a sophisticated research question:**
- ✓ Academic tone, logical progression, natural transitions
- ✓ 5-8+ sentences to distribute clues across multiple search layers
- ✓ Coherent narrative with thematic consistency
- ✗ NOT a puzzle/riddle/cryptic language

### Fuzzification Techniques (Quick Reference):

**Temporal**: "2015" → "mid-2010s"
**Entity**: "Apple Inc." → "major tech corporation in consumer electronics"  
**Relationship**: "acquired by X" → "underwent changes with [industry] entities"
**Combination Breaking**: Separate year + event across multiple sentences
**Inference Layers**: "capital of France" → "governmental center of a major EU nation"

### Construction Process:

**STEP 1: Extract & Assess**
- Read seed_entity_description
- Rate each entity/relationship: HIGH/MEDIUM/LOW risk?

**STEP 2: Apply Fuzzification**
- Expanded_nodes → NEVER mention names
- HIGH RISK (unique/1-to-1) → Aggressive fuzzification (even leaf_nodes)
- MEDIUM/LOW → Moderate/light fuzzification

**STEP 3: Build Multi-Layer Question**
- Layer 1: Broad context (domain, era)
- Layer 2-5+: Progressive entity/relationship introduction (heavily fuzzified, each depending on previous)
- Final: Ask for entity matching ALL characteristics

**STEP 4: Verify** (CRITICAL!)

**Simulate search path:**
- Try solving your question step by step
- Count how many searches are needed
- Each search should give partial info only
- **If solvable in < 5 searches → Increase fuzzification**
- **The more searches, the better**

**Final checks:**
- ✓ Expanded_nodes names absent?
- ✓ High-risk relationships fuzzified?
- ✓ Natural and coherent (not puzzle/riddle)?
- ✓ Reasonably inferable through research?
- ✓ Requires 5+ searches minimum (more is better)?

### Example:

**BAD**: "What city was US capital 1785-1790?"
→ 1 search: "US capital 1785-1790" = Direct answer

**GOOD** (6+ searches, well-distributed information):
"In the realm of international maritime cooperation, an intergovernmental organization established in the early 20th century develops standards for hydrographic surveying and nautical charting. Its diverse membership spans multiple continents, including nations from central Africa and a transcontinental country that bridges Africa and the Middle East. One of its founding members is a major North American federal republic that played a significant role in Allied operations during the mid-20th century, particularly in the Italian theater. This nation experienced a transition of governmental centers during its early years following independence in the late 18th century, with its initial capital being a major metropolitan area on the eastern seaboard. What is this historic capital city?"

**Search path (6 searches):**
- Search 1: "international hydrographic organization 1920s" → IHO (general info)
- Search 2: "IHO member countries" → Long list of members
- Search 3: "IHO founding members central Africa" → Narrowing membership
- Search 4: "IHO founding members North America" → US identified
- Search 5: "US capital cities history 1780s" → Multiple candidates (NYC, Philadelphia, etc.)
- Search 6: "US first capital after independence eastern seaboard" + reasoning → NYC

✓ Natural academic tone, logical flow, 6 search layers, moderate fuzzification

---

### Success Criteria:

**EXCELLENT question (aim for this):**
- ✓ Requires **5+ searches** (more is better)
- ✓ Expanded_nodes completely masked, high-risk relationships fuzzified
- ✓ Natural academic tone, logical flow
- ✓ Reasonably inferable but highly challenging

**ACCEPTABLE question:**
- ✓ Requires **5-6 searches** minimum
- ✓ Meets all masking and fuzzification requirements

**PROBLEMATIC question:**
- ✗ Solvable in < 5 searches (too easy!)
- ✗ Expanded_nodes names appear
- ✗ Over-fuzzified (matches multiple entities)
- ✗ Artificial/cryptic language

---

### Output Format:
{
  "multi_hop_question": "Your naturally flowing research question requiring 5+ searches minimum (more is better), moderate fuzzification, masked expanded_nodes, and academic tone",
  "multi_hop_answer": "Answer entity name"
}

**Goal**: Challenging but FAIR question requiring **5+ searches minimum (more is better)**, preventing shortcuts, remaining inferable, sounding natural.

---

Input data:
%s

---
Output:

"""
