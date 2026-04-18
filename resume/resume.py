skill_vocab      = {"python":0, "java":1, "aws":2, "bedrock":3, "ai":4, "ml":5}
location_vocab   = {"ahmedabad":0, "delhi":1, "pune":2, "bangalore":3, "mumbai":4}
education_vocab  = {"btech":0, "msc":1, "bcom":2, "mba":3}
experience_vocab = {i: i-1 for i in range(1, 11)}
companies_vocab  = {i: i-1 for i in range(1, 11)}

resumes = [
    {"skill": "python",  "experience": 5, "num_companies": 2, "education": "btech", "location": "ahmedabad"},
    {"skill": "java",    "experience": 3, "num_companies": 4, "education": "msc",   "location": "bangalore"},
    {"skill": "aws",     "experience": 7, "num_companies": 1, "education": "mba",   "location": "mumbai"},
    {"skill": "ml",      "experience": 2, "num_companies": 6, "education": "bcom",  "location": "delhi"},
    {"skill": "bedrock", "experience": 9, "num_companies": 3, "education": "btech", "location": "pune"},
]

def tokenize(resume):
    return [
        skill_vocab[resume["skill"]],
        experience_vocab[resume["experience"]],
        companies_vocab[resume["num_companies"]],
        education_vocab[resume["education"]],
        location_vocab[resume["location"]],
    ]

for r in resumes:
    print(tokenize(r), "←", r)