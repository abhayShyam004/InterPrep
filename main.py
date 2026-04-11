import os
import requests
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv

# 1. Load environment variables
load_dotenv()

# 2. Configure NVIDIA API
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# 3. Initialize FastAPI
app = FastAPI()
templates = Jinja2Templates(directory="templates")

class InterviewRequest(BaseModel):
    topic: str
    message: str
    history: list = []

@app.get("/", response_class=HTMLResponse)
async def get_index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/ai/interview")
async def ai_interview(req: InterviewRequest):
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=500, detail="NVIDIA API Key not configured.")

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json"
    }

    # System instruction to keep the AI focused
    system_instruction = f"""You are a Senior Technical Interviewer.
The candidate is practicing: "{req.topic}".
Rules:
1. Ask ONE specific technical question.
2. If they provided an answer, evaluate it briefly (be rigorous).
3. Keep it concise (max 3-4 sentences). 
4. Use Markdown for code snippets."""

    payload = {
        "model": "google/gemma-4-31b-it",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": req.message}
        ],
        "max_tokens": 1024,
        "temperature": 0.7,
        "top_p": 0.95,
        "stream": False # Set to False for simpler processing in our app
    }

    try:
        response = requests.post(INVOKE_URL, headers=headers, json=payload)
        
        if response.status_code != 200:
            print(f"NVIDIA API Error: {response.text}")
            raise HTTPException(status_code=response.status_code, detail="AI Service Error")

        result = response.json()
        ai_response = result['choices'][0]['message']['content']
        
        return {"response": ai_response}

    except Exception as e:
        print(f"Backend Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Run: uvicorn main:app --reload
