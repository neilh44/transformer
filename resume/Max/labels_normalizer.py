"""
labels_normalizer.py — Run this ONCE to fix labels.json and labelled_resumes.json
"""
import json
import re
from collections import Counter

EXP_BUCKETS = ["fresher", "junior", "mid", "senior", "lead"]

def normalize_experience(exp_str: str) -> str:
    exp_str = exp_str.strip().lower()
    match   = re.search(r'(\d+)', exp_str)
    if match:
        years = int(match.group(1))
        if years <= 1:   return "fresher"
        elif years <= 3: return "junior"
        elif years <= 5: return "mid"
        elif years <= 8: return "senior"
        else:            return "lead"
    if "intern"    in exp_str: return "fresher"
    if "junior"    in exp_str: return "junior"
    if "mid"       in exp_str: return "mid"
    if "senior"    in exp_str: return "senior"
    if "lead"      in exp_str: return "lead"
    if "manager"   in exp_str: return "lead"
    if "staff"     in exp_str: return "lead"
    if "principal" in exp_str: return "lead"
    return "mid"


# ── load both files ───────────────────────────────────────────
with open("labelled_resumes.json", "r", encoding="utf-8") as f:
    resumes = json.load(f)

with open("labels.json", "r", encoding="utf-8") as f:
    labels = json.load(f)


# ── Step 1: normalize experience ──────────────────────────────
for r in resumes:
    r["experience"] = normalize_experience(r["experience"])

labels["experiences"] = EXP_BUCKETS
print(f"✓  experience → {EXP_BUCKETS}")


# ── Step 2: collapse rare education → top 20 + other ─────────
edu_counts = Counter(r["education"].strip().lower() for r in resumes)
top_edus   = {edu for edu, _ in edu_counts.most_common(20)}
OTHER      = "other university"

for r in resumes:
    edu = r["education"].strip().lower()
    r["education"] = edu if edu in top_edus else OTHER

# CRITICAL: update labels.json with the NEW education list
# including "other university" so nothing gets skipped
new_edu_list = sorted(top_edus) + [OTHER]
labels["educations"] = new_edu_list

print(f"✓  education  : 107 → {len(new_edu_list)} classes")
print(f"   top 20     : {sorted(top_edus)[:5]} ...")
print(f"   fallback   : '{OTHER}'")


# ── Step 3: verify all values exist in labels ─────────────────
print("\nVerifying all resume values exist in labels...")
errors = 0
for i, r in enumerate(resumes):
    for field, lst, key in [
        ("experience", labels["experiences"],  "experience"),
        ("education",  labels["educations"],   "education"),
        ("companies",  labels["companies"],    "companies"),
        ("location",   labels["locations"],    "location"),
    ]:
        val = r[key].strip().lower()
        if val not in lst:
            print(f"  [!] Resume {i+1}: '{val}' not in {field}")
            errors += 1

if errors == 0:
    print("  ✓ All values verified — no mismatches")
else:
    print(f"  ✗ {errors} mismatches found — fix before training")


# ── Save both files ───────────────────────────────────────────
with open("labelled_resumes.json", "w", encoding="utf-8") as f:
    json.dump(resumes, f, indent=2, ensure_ascii=False)

with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(labels, f, indent=2, ensure_ascii=False)

print(f"\n✓  labelled_resumes.json saved  ({len(resumes)} resumes)")
print(f"✓  labels.json saved")
print(f"\nLabel sizes after normalization:")
print(f"  experiences : {len(labels['experiences'])}  → {labels['experiences']}")
print(f"  educations  : {len(labels['educations'])}")
print(f"  companies   : {len(labels['companies'])}")
print(f"  locations   : {len(labels['locations'])}")
print(f"  skills      : {len(labels['skills'])}")
print(f"\nNow retrain:")
print(f"  python encoder_train.py")
print(f"  python train_transformer.py")