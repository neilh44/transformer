from groq import Groq
import json

import os
api_key = os.environ.get("GROQ_API_KEY")

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are a data generator. Output only valid JSON, no explanation."},
        {"role": "user", "content": """Generate 500 resume training samples as a JSON array.

Format:
{
    "text":  "full detailed resume text including name, summary, experience, skills, tools, and education written in paragraph form (NOT keywords)"",
    "location": "ahmedabad or bengaluru or india" or any city from india,
    "skills": "2-4 skills from allowed list",
    "education": "exact string from allowed list",
    "experience": "intern or senior" or explain number of years,
    "companies": "armakuni or national instruments or techsolve solutions or any indian specific companies"
}

Allowed skills: any technical skills

Allowed educations: " any education instute from india"

Output ONLY the JSON array."""}
    ],
    max_tokens=150000,
    temperature=0.7
)

content = response.choices[0].message.content

# Convert string → JSON (safe parsing)
data = json.loads(content)

# Save to file
with open("generated_resumes.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("✅ Saved to generated_resumes.json")