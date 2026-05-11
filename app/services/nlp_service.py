import re 

Skills = [
    "python", "java", "c++", "sql", "fastapi",
    "django", "flask", "machine learning",
    "deep learning", "pandas", "numpy",
    "aws", "docker", "git"
]

def extract_skills(text : str):
    text = text.lower()
    found_skills = []

    for skill in Skills:
        if re.search(r'\b' + re.escape(skill) + r'\b' , text):
            found_skills.append(skill)
    
    return list(set(found_skills))