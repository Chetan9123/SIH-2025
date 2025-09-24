import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from itertools import product

# --------------------------
# 1. Load datasets
# --------------------------
internships = pd.read_csv("ML model/datasets/indiviual dataset/internship.csv")
candidates = pd.read_csv("ML model/datasets/indiviual dataset/stackoverflow_full.csv")
applications = pd.read_csv("ML model/datasets/indiviual dataset/job_applicant_dataset.csv")

print("Internship columns:", internships.columns.tolist())
print("Candidate columns:", candidates.columns.tolist())
print("Applications columns:", applications.columns.tolist())

# --------------------------
# 2. Assign IDs
# --------------------------
internships["internship_id"] = range(1, len(internships) + 1)
candidates["candidate_id"] = range(1, len(candidates) + 1)

# --------------------------
# 3. Merge Resume + Job Roles into candidates
# --------------------------
# ⚠️ Using index alignment for now. 
# If you have a proper unique key (like Name), replace left_index/right_index with a join key.
candidates = candidates.merge(
    applications[["Resume", "Job Roles", "Best Match"]],
    left_index=True,
    right_index=True,
    how="left"
)

# --------------------------
# 4. Prepare Global TF-IDF
# --------------------------
all_texts = pd.concat([
    candidates["Resume"].astype(str),
    candidates["Job Roles"].astype(str),
    internships["internship_title"].astype(str)
])

vectorizer = TfidfVectorizer(stop_words="english")
vectorizer.fit(all_texts)

# Precompute vectors
resume_vecs = vectorizer.transform(candidates["Resume"].astype(str))
jobrole_vecs = vectorizer.transform(candidates["Job Roles"].astype(str))
internship_vecs = vectorizer.transform(internships["internship_title"].astype(str))

# --------------------------
# 5. Helper for location
# --------------------------
def location_score(candidate_resume, internship_location):
    if pd.isna(internship_location):
        return 0.5
    if "remote" in internship_location.lower():
        return 0.8
    elif internship_location.lower() in str(candidate_resume).lower():
        return 1.0
    else:
        return 0.6

# --------------------------
# 6. Generate Candidate–Internship Pairs
# --------------------------
training_rows = []

for _, cand in candidates.iterrows():
    cand_id = cand["candidate_id"]
    cand_resume_vec = resume_vecs[cand_id - 1]
    cand_jobrole_vec = jobrole_vecs[cand_id - 1]
    cand_resume_text = str(cand.get("Resume", ""))

    for _, intern in internships.iterrows():
        intern_id = intern["internship_id"]
        intern_vec = internship_vecs[intern_id - 1]

        # TF-IDF cosine similarities
        skill_overlap = cosine_similarity(cand_resume_vec, intern_vec)[0][0]
        sector_match = cosine_similarity(cand_jobrole_vec, intern_vec)[0][0]
        loc_match = location_score(cand_resume_text, intern.get("location", ""))
        popularity = 0.5

        # Label from Best Match
        applied = 0
        if str(intern.get("internship_title", "")).lower() in str(cand.get("Best Match", "")).lower():
            applied = 1

        training_rows.append([
            cand_id, intern_id, skill_overlap, sector_match, loc_match, popularity, applied
        ])

# --------------------------
# 7. Save Final Dataset
# --------------------------
training_data = pd.DataFrame(training_rows, columns=[
    "candidate_id", "internship_id", "skill_overlap",
    "sector_match", "location_match", "popularity", "applied"
])

training_data.to_csv("ML model/datasets/training_dataset.csv", index=False)

print("✅ Training dataset created:", training_data.shape)
print(training_data.head())
