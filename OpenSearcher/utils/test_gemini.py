import os
import requests
import json
 
url = os.environ["GEMINI_ENDPOINT"]



new_contents = """
'{"contents": [{"role": "user", "parts": [{"text": "\\nYou are a knowledge modeling expert. Your task is to generate **atomic descriptions** for entities that appear in a multi-hop reasoning path. These descriptions will be used by a downstream reasoning model, so they must be accurate, factual, and informative.\\n\\nFor each entity, you are given:\\n\\n* **Entity name**: the target entity.\\n* **Triples**: a list of factual triples where the entity appears as the head (formatted as `[head, relation, tail]`).\\n* **Wikipedia page**: text content from the entity\'s Wikipedia page (may be empty if unavailable).\\n\\n---\\n\\n### Your goals:\\n\\n1. **Select the 3\\u20136 most representative triples (at least 3)** that best capture the identity and role of the entity. Use your judgment to choose the most informative facts.\\n\\n   * *If the given triples do not provide enough information to infer what the entity is, output `None` as the description.*\\n2. **Write a factual description** of the entity (in English), combining the selected triples and, if available, information from the Wikipedia snippet.\\n\\n   * If the Wikipedia page is empty, base the description solely on the triples and any reliable knowledge you possess. Do not fabricate uncertain facts.\\n   * The description should be informative enough for a reader to understand what the entity is or represents.\\n3. **Avoid redundancy**: Do not repeat all triples verbatim. Only use the selected ones that contribute to the final description.\\n4. Do not include any unrelated commentary or extra output\\u2014just the structured result.\\n\\n---\\nEntity name: Wikimedia internal item\\nTriples: [[\'Wikimedia category\', \'subclass of\', \'Wikimedia internal item\'], [\'Wikimedia disambiguation page\', \'subclass of\', \'Wikimedia internal item\']]\\nWikipedia snippet: \\n\\n---\\nOutput format:\\n{\\n  \\"Selected triples\\": [\\n    [\\"EntityA\\", \\"relation1\\", \\"EntityB\\"],\\n    [\\"EntityA\\", \\"relation2\\", \\"EntityC\\"],\\n    ...\\n  ],\\n  \\"descriptions\\":  \\"Description text or null\\",\\n  }\\n}\\n\\n---\\nOutput:\\n\\n"}]}], "generationConfig": {"temperature": 0.9, "maxOutputTokens": 16000, "topP": 0.8, "seed": 0, "stopSequences": ["<|user|>", "<|endoftext|>"]}}'
"""
 
payload = {
    "contents": [
        {
            "role": "user",
            "parts": [
                {
                    "text": "组织一场游学"
                }
            ]
        }
    ],
    "systemInstruction": {
        "parts": [
            {
                "text": "你是一名老师"
            }
        ]
    },
    "generationConfig": {
        "temperature": 1,
        "maxOutputTokens": 65535,
        "topP": 1,
        "seed": 0
    }
}
headers = {
  'api-key': os.environ["GEMINI_API_KEY"],
  'Content-Type': 'application/json'
}


new_contents = """
{"contents": [{"role": "user", "parts": [{"text": "\\nYou are a knowledge modeling expert. Your task is to generate **atomic descriptions** for entities that appear in a multi-hop reasoning path. These descriptions will be used by a downstream reasoning model, so they must be accurate, factual, and informative.\\n\\nFor each entity, you are given:\\n\\n* **Entity name**: the target entity.\\n* **Triples**: a list of factual triples where the entity appears as the head (formatted as `[head, relation, tail]`).\\n* **Wikipedia page**: text content from the entity\'s Wikipedia page (may be empty if unavailable).\\n\\n---\\n\\n### Your goals:\\n\\n1. **Select the 3\\u20136 most representative triples (at least 3)** that best capture the identity and role of the entity. Use your judgment to choose the most informative facts.\\n\\n   * *If the given triples do not provide enough information to infer what the entity is, output `None` as the description.*\\n2. **Write a factual description** of the entity (in English), combining the selected triples and, if available, information from the Wikipedia snippet.\\n\\n   * If the Wikipedia page is empty, base the description solely on the triples and any reliable knowledge you possess. Do not fabricate uncertain facts.\\n   * The description should be informative enough for a reader to understand what the entity is or represents.\\n3. **Avoid redundancy**: Do not repeat all triples verbatim. Only use the selected ones that contribute to the final description.\\n4. Do not include any unrelated commentary or extra output\\u2014just the structured result.\\n\\n---\\nEntity name: Wikimedia internal item\\nTriples: [[\'Wikimedia category\', \'subclass of\', \'Wikimedia internal item\'], [\'Wikimedia disambiguation page\', \'subclass of\', \'Wikimedia internal item\']]\\nWikipedia snippet: \\n\\n---\\nOutput format:\\n{\\n  \\"Selected triples\\": [\\n    [\\"EntityA\\", \\"relation1\\", \\"EntityB\\"],\\n    [\\"EntityA\\", \\"relation2\\", \\"EntityC\\"],\\n    ...\\n  ],\\n  \\"descriptions\\":  \\"Description text or null\\",\\n  }\\n}\\n\\n---\\nOutput:\\n\\n"}]}], "generationConfig": {"temperature": 0.9, "maxOutputTokens": 16000, "topP": 0.8, "seed": 0, "stopSequences": ["<|user|>", "<|endoftext|>"]}}
"""

payload = json.loads(new_contents)
 
response = requests.request("POST", url, headers=headers, json=payload)
 
print(response.text)


