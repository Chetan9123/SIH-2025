import pandas as pd
from itertools import product

# --------------------------
# 1. Load datasets with your paths
# --------------------------
internships = pd.read_csv("ML model/datasets/indiviual dataset/internship.csv")        # internship dataset
candidates = pd.read_csv("ML model/datasets/indiviual dataset/stackoverflow_full.csv") # candidate dataset
applications = pd.read_csv("ML model/datasets/indiviual dataset/job_applicant_dataset.csv")  # application dataset

print("Internship columns:", internships.columns.tolist())
print("Candidate columns:", candidates.columns.tolist())
print("Applications columns:", applications.columns.tolist())

# --------------------------
# 2. Assign IDs (since your files don’t have them)
# --------------------------
internships["internship_id"] = range(1, len(internships) + 1)
candidates["candidate_id"] = range(1, len(candidates) + 1)

# --------------------------
# 3. Feature Engineering Helpers
# --------------------------
def jaccard_similarity(text1, text2):
    set1, set2 = set(str(text1).lower().split()), set(str(text2).lower().split())
    return len(set1 & set2) / max(len(set2), 1)

def location_score(candidate_resume, internship_location):
    if pd.isna(internship_location):
        return 0.5
    if "remote" in internship_location.lower():
        return 0.8
    elif internship_location.lower() in candidate_resume.lower():
        return 1.0
    else:
        return 0.6

# --------------------------
# 4. Generate Candidate–Internship Pairs
# --------------------------
training_rows = []

for cand, intern in product(candidates.to_dict("records"), internships.to_dict("records")):
    # Features
    skill_overlap = jaccard_similarity(cand.get("Resume", ""), intern.get("internship_title", ""))
    sector_match = jaccard_similarity(cand.get("Job Roles", ""), intern.get("internship_title", ""))
    loc_match = location_score(cand.get("Resume", ""), intern.get("location", ""))
    popularity = 0.5  # neutral since no popularity info

    # Label (proxy: check Best Match column in job_applicant_dataset)
    applied = 0
    if "Best Match" in applications.columns:
        if str(intern.get("internship_title", "")).lower() in str(cand.get("Best Match", "")).lower():
            applied = 1

    training_rows.append({
        "candidate_id": cand["candidate_id"],
        "internship_id": intern["internship_id"],
        "skill_overlap": skill_overlap,
        "sector_match": sector_match,
        "location_match": loc_match,
        "popularity": popularity,
        "applied": applied
    })

# --------------------------
# 5. Save Final Dataset
# --------------------------
training_data = pd.DataFrame(training_rows)
training_data.to_csv("ML model/datasets/training_dataset.csv", index=False)

print("✅ Training dataset created:", training_data.shape)
print(training_data.head())
