from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import os
import json
from dotenv import load_dotenv

# ------------------ INIT ------------------
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

NEO4J_URL = "http://localhost:7474/db/data/transaction/commit"
NEO4J_AUTH = ("neo4j", "your_password")


class QueryRequest(BaseModel):
    query: str


# ------------------ LLM CALL ------------------
def call_llm(prompt):
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=30,
        )

        data = response.json()

        if "choices" not in data:
            return ""

        return data["choices"][0]["message"]["content"]

    except Exception as e:
        print("LLM Error:", e)
        return ""


# ------------------ INTENT ------------------
def extract_intent(user_input):
    prompt = f"""
Extract structured career intent.

Return ONLY valid JSON.

Fields:
- goal_role
- current_skills (list)
- experience_level
- constraints

User Query: {user_input}
"""

    result = call_llm(prompt)

    try:
        return json.loads(result)
    except:
        return {
            "goal_role": "Data Scientist",
            "current_skills": [],
            "experience_level": "unknown",
            "constraints": [],
        }


# ------------------ GRAPH QUERY (MULTI-HOP) ------------------
def query_graph(goal_role):
    query = {
        "statements": [
            {
                "statement": f"""
                MATCH path = (n)-[*1..3]->(r:Role {{name: '{goal_role}'}})
                RETURN path
                LIMIT 10
                """
            }
        ]
    }

    try:
        response = requests.post(
            NEO4J_URL,
            auth=NEO4J_AUTH,
            json=query,
            timeout=20
        )

        data = response.json()

        paths = []

        if "results" in data:
            rows = data["results"][0]["data"]

            for row in rows:
                graph = row.get("graph", {})
                nodes = graph.get("nodes", [])

                path_nodes = []
                for node in nodes:
                    path_nodes.append({
                        "label": node["labels"][0],
                        "name": node["properties"].get("name", "")
                    })

                if path_nodes:
                    paths.append(path_nodes)

        return paths

    except Exception as e:
        print("Neo4j Error:", e)
        return []


# ------------------ HELPERS ------------------
def extract_skills_from_path(path):
    return [n["name"] for n in path if n["label"] == "Skill"]


def score_path(path, user_skills, experience_level):
    try:
        path_skills = extract_skills_from_path(path)

        # Skill match
        matched = len(set(path_skills) & set(user_skills))
        total = len(path_skills) if path_skills else 1
        skill_score = matched / total

        # Shorter path preferred
        length_score = 1 / len(path)

        # Experience adjustment
        if experience_level == "beginner":
            exp_score = 1 / len(path)
        elif experience_level == "advanced":
            exp_score = len(path) / 10
        else:
            exp_score = 0.5

        final = (0.5 * skill_score) + (0.3 * length_score) + (0.2 * exp_score)

        return round(final, 3)

    except:
        return 0.0


def rank_paths(paths, intent):
    user_skills = intent.get("current_skills", [])
    exp = intent.get("experience_level", "unknown")

    ranked = []

    for p in paths:
        score = score_path(p, user_skills, exp)
        ranked.append({"path": p, "score": score})

    ranked.sort(key=lambda x: x["score"], reverse=True)

    return ranked


def format_path(path):
    return " → ".join([n["name"] for n in path])


# ------------------ EXPLANATION ------------------
def generate_explanation(intent, best_path):
    path_text = format_path(best_path)

    prompt = f"""
You are an expert career advisor.

User Goal: {intent['goal_role']}
Current Skills: {intent['current_skills']}

Best Path:
{path_text}

Explain:
1. Why this is best path
2. Missing skills
3. Step-by-step plan
4. Short alternative mention
"""

    return call_llm(prompt)


# ------------------ API ------------------
@app.post("/query")
def process_query(req: QueryRequest):
    try:
        user_input = req.query

        intent = extract_intent(user_input)

        paths = query_graph(intent["goal_role"])

        if not paths:
            return {
                "error": "No paths found in graph. Check Neo4j data."
            }

        ranked = rank_paths(paths, intent)

        best = ranked[0]

        explanation = generate_explanation(intent, best["path"])

        return {
            "intent": intent,
            "best_path": {
                "sequence": format_path(best["path"]),
                "score": best["score"]
            },
            "all_paths": [
                {
                    "sequence": format_path(p["path"]),
                    "score": p["score"]
                }
                for p in ranked
            ],
            "explanation": explanation
        }

    except Exception as e:
        return {"error": str(e)}