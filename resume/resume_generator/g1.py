from groq import Groq
import json
import time

import os
api_key = os.environ.get("GROQ_API_KEY")

BATCH_SIZE = 30
TOTAL = 30

all_data = []

for i in range(TOTAL // BATCH_SIZE):
    print(f"🚀 Generating batch {i+1}/{TOTAL // BATCH_SIZE}...")

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "You are a data generator. Output only valid JSON, no explanation."},
            {"role": "user", "content": f"""Generate {BATCH_SIZE} resume training samples as a JSON array.

Format:
{{
    "text": "full detailed resume text including name, summary, experience, skills, tools, and education written in paragraph form (NOT keywords)",
    "location": "ahmedabad or bengaluru or india or any city from india",
    "skills": "2-4 skills from allowed list",
    "education": "any education institute from india",
    "experience": "intern or senior or explain number of years",
    "companies": "armakuni or national instruments or techsolve solutions or any indian specific companies"
}}

Allowed skills: any technical skills
Allowed educations: any education institute from india

Output ONLY the JSON array."""}
        ],
        max_tokens=60000,
        temperature=0.7
    )

    content = response.choices[0].message.content

    try:
        batch_data = json.loads(content)
        all_data.extend(batch_data)
        print(f"✅ Batch {i+1} done — {len(batch_data)} records collected (total: {len(all_data)})")
    except json.JSONDecodeError as e:
        print(f"❌ JSON parse error on batch {i+1}: {e}")
        print("Raw response:", content[:500])

    # Wait 60s after each batch except the last one
    if i < (TOTAL // BATCH_SIZE) - 1:
        print("⏳ Waiting 60 seconds before next batch...")
        time.sleep(45)

# Save to file
with open("generated_resumes.json", "w", encoding="utf-8") as f:
    json.dump(all_data, f, indent=4, ensure_ascii=False)

print(f"\n🎉 Done! {len(all_data)} resumes saved to generated_resumes.json")