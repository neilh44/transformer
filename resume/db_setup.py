import sqlite3

conn = sqlite3.connect("resumes.db")
cursor = conn.cursor()

cursor.execute("DROP TABLE IF EXISTS resumes")

cursor.execute("""
CREATE TABLE resumes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    skill TEXT,
    experience INTEGER,
    num_companies INTEGER,
    education TEXT,
    location TEXT
)
""")

# 20 new resumes — not the 5 training ones
resumes = [
    ("python",  3, 2, "btech",  "pune"),
    ("python",  6, 4, "msc",    "mumbai"),
    ("python",  1, 1, "bcom",   "delhi"),
    ("java",    8, 5, "btech",  "ahmedabad"),
    ("java",    2, 2, "mba",    "pune"),
    ("java",    5, 3, "msc",    "mumbai"),
    ("aws",     4, 2, "btech",  "bangalore"),
    ("aws",     9, 6, "mba",    "delhi"),
    ("aws",     3, 1, "msc",    "ahmedabad"),
    ("bedrock", 2, 2, "btech",  "mumbai"),
    ("bedrock", 7, 4, "mba",    "pune"),
    ("bedrock", 5, 3, "msc",    "bangalore"),
    ("ai",      4, 2, "btech",  "delhi"),
    ("ai",      6, 5, "msc",    "mumbai"),
    ("ai",      1, 1, "mba",    "ahmedabad"),
    ("ml",      8, 6, "btech",  "pune"),
    ("ml",      3, 2, "msc",    "bangalore"),
    ("ml",      5, 4, "mba",    "delhi"),
    ("python",  7, 5, "mba",    "bangalore"),
    ("java",    4, 3, "bcom",   "ahmedabad"),
]

cursor.executemany("""
INSERT INTO resumes (skill, experience, num_companies, education, location)
VALUES (?, ?, ?, ?, ?)
""", resumes)

conn.commit()
conn.close()
print(f"Demo DB created with {len(resumes)} fresh resumes!")