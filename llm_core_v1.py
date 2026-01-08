# llm_core_v1.py

import json
import ollama

class LLMCore_v1:
    def __init__(self, model_name: str, system_prompt: str):
        self.model_name = model_name
        self.system_prompt = system_prompt

    # --------------------------------------------------------
    # CLASSIFY CHUNK
    # --------------------------------------------------------
    def classify_chunk(self, text: str) -> dict:
        prompt = (
            '''
Classify this text and return ONLY a JSON object with the keys:
- level  (project | service | subtopic)
- service_name
- category

The text may belong to:
- Software development content
- Data engineering / ML pipelines
- DevOps / infrastructure
- QA & Testing, including:
    • Project-level test plans
    • Project-wide test cases
    • Ticket-level test cases (story/bug-specific)
    • Integration/OTC/ICD-level test cases
    • Component-level test cases
    • End-to-end flows
    • Regression suite
    • Automation scripts
    • UAT scenarios
    • Bug/defect reports
    • QA purpose, objective, and scope descriptions

Classification rules:
1. Determine the correct “level”:
   - "project" → applies to full application or major modules (e.g., project test plan, regression suite)
   - "service" → applies to a specific module or integration layer (e.g., OTC-level test cases, API testing)
   - "subtopic" → applies to a specific ticket, bug, or small feature (e.g., JIRA ticket test cases, defect steps)

2. Infer “service_name” strictly from the text.
   Do NOT guess names not present.

3. Choose a detailed and meaningful “category”.
   Use the most appropriate option:
   - For project-wide QA: test-plan, test-cases, regression-suite
   - For integration-level QA: integration-test, component-test
   - For ticket-level QA: ticket-test, defect-report
   - For automation: automation-suite
   - For UAT: uat-testing
   - For purpose-oriented text: qa-purpose, test-objective, scenario-definition

4. Recognize the purpose and scope if present (e.g., “validates login flow”, “covers end-to-end order cycle”).
   Use this information to select the correct category.

5. Output ONLY valid JSON with no explanation.

Now classify the following text:

{{TEXT_CONTENT}}
'''
        )

        try:
            resp = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                options={"temperature": 0.0},
            )

            raw = resp["message"]["content"].strip()

            if raw.startswith("```"):
                raw = raw.strip("` \n").replace("json", "")

            parsed = json.loads(raw)

            if isinstance(parsed, list):
                parsed = parsed[0] if parsed else {}

        except:
            parsed = {}

        return {
            "level": parsed.get("level", "other"),
            "service_name": parsed.get("service_name", ""),
            "category": parsed.get("category", "other"),
        }

    # --------------------------------------------------------
    # ANSWER USER QUESTION
    # --------------------------------------------------------
    def generate_answer(self, context: str, question: str) -> str:

        # --- 1) Build a richer, human-like system prompt ---
        enhanced_prompt = f"""
You are an expert enterprise knowledge assistant.
Behave like a senior engineer who answers with:
- crisp clarity,
- human-like natural explanations,
- strictly context-grounded insights,
- zero hallucination.

Rules:
1) Use ONLY the provided context. Never assume or create facts.
2) If context is insufficient → reply EXACTLY:
   CLARIFICATION_NEEDED: <missing information question>
3) Otherwise provide a natural, precise answer.
4) Format exactly:
### Final Answer
<your explanation>
### Key Insights
- point 1
- point 2
"""

        # --- 2) Build dynamic reasoning prompt ---
        user_prompt = f"""
Context (truncate-safe):
{context[:18000]}

User Question:
{question}

Respond using the rules in system prompt.
If insufficient info → ask the *exact* missing detail.
"""

        # --- 3) LLM call (with trace logging) ---
        print("[LLM CALL] generating answer...")

        resp = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": enhanced_prompt},
                {"role": "user", "content": user_prompt}
            ],
            options={"temperature": 0.25, "num_ctx": 18000}
        )

        raw = resp["message"]["content"].strip()

        # --- 4) Auto-fix common LLM formatting mistakes ---
        if not raw.startswith("CLARIFICATION_NEEDED") and "Final Answer" not in raw:
            raw = f"### Final Answer\n{raw}\n\n### Key Insights\n- Based on provided context"

        return raw

    # --------------------------------------------------------
    # DETECT IF LLM ASKED FOR CLARIFICATION
    # --------------------------------------------------------
    def is_clarification(self, response: str) -> bool:
        return response.strip().startswith("CLARIFICATION_NEEDED:")
