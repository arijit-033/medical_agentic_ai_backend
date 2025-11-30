from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image as PILImage
import os
import uuid

from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.media import Image as AgnoImage


# ------------------------------
# FastAPI App Initialization
# ------------------------------
app = FastAPI()

# Enable CORS so frontend can call the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For GitHub Pages
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------
# Load Google API Key
# ------------------------------
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise Exception("❌ GOOGLE_API_KEY not set in environment variables")


# ------------------------------
# Initialize AGNO Medical Agent
# ------------------------------
medical_agent = Agent(
    model=Gemini(id="gemini-2.5-pro", api_key=GOOGLE_API_KEY),
    tools=[DuckDuckGoTools()],
    markdown=True
)


# ------------------------------
# Medical Query Template
# ------------------------------
query = """
You are a highly skilled medical imaging expert with extensive knowledge...
[ USE THE SAME LONG PROMPT YOU PROVIDED EARLIER ]
"""


# ------------------------------
# API Endpoint: Analyze Image
# ------------------------------
@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    try:
        # Save uploaded file
        temp_name = f"{uuid.uuid4()}.png"
        contents = await file.read()
        with open(temp_name, "wb") as f:
            f.write(contents)

        # Resize
        img = PILImage.open(temp_name)
        w, h = img.size
        ratio = w / h
        resized = img.resize((500, int(500 / ratio)))
        resized.save(temp_name)

        # AGNO Image
        ag_img = AgnoImage(filepath=temp_name)

        # Run analysis
        response = medical_agent.run(query, images=[ag_img])

        return {"analysis": response.content}

    except Exception as e:
        return {"error": str(e)}
