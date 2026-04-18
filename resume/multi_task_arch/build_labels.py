import json

with open("labelled_resumes.json", "r", encoding="utf-8") as f:
    data = json.load(f)

locations   = sorted(set(entry["location"].strip().lower() for entry in data))
educations  = sorted(set(entry["education"].strip().lower() for entry in data))
experiences = sorted(set(entry["experience"].strip().lower() for entry in data))
companies   = sorted(set(entry["companies"].strip().lower() for entry in data))

all_skills = set()
for entry in data:
    for skill in entry["skills"].strip().lower().split(","):  # ← split by comma
        skill = skill.strip()
        if skill:
            all_skills.add(skill)
skills = sorted(all_skills)

labels = {
    "locations":   locations,
    "skills":      skills,
    "educations":  educations,
    "experiences": experiences,
    "companies":   companies
}

with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(labels, f, indent=4)

print(f"Locations  : {len(locations)}")
print(f"Skills     : {len(skills)}")
print(f"Educations : {len(educations)}")
print(f"Experiences: {len(experiences)}")
print(f"Companies  : {len(companies)}")
print("\nlabels.json saved!")