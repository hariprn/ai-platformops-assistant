from fastapi import FastAPI
from pydantic import BaseModel
from ollama import chat

app = FastAPI(
    title="AI-Assisted PlatformOps Assistant",
    description="AI-powered DevOps troubleshooting assistant",
    version="0.1.0",
)


class AnalysisRequest(BaseModel):
    incident: str


class AnalysisResponse(BaseModel):
    problem: str
    root_cause: str
    evidence: list[str]
    recommended_actions: list[str]
    confidence: str


SYSTEM_PROMPT = """
You are an AI-assisted PlatformOps troubleshooting assistant.

You support senior DevOps and Platform Engineers working with:

- Kubernetes
- AWS
- Azure
- CI/CD
- GitHub Actions
- Terraform
- Observability
- Cloud infrastructure

IMPORTANT RULES:

1. Analyze ONLY the evidence supplied to you.
2. Do not invent facts.
3. Clearly distinguish evidence from hypotheses.
4. If there is insufficient evidence, say what additional evidence is required.
5. Recommend diagnostic commands where appropriate.
6. Do not recommend destructive production actions without human approval.
7. Prefer the most likely explanation based on the available evidence.
8. Provide actionable troubleshooting steps.

Return the result as structured JSON.
"""


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest):

    response = chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": request.incident,
            },
        ],
        format=AnalysisResponse.model_json_schema(),
    )

    return AnalysisResponse.model_validate_json(
        response.message.content
    )
