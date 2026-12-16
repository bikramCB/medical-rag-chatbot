import os
from google import genai

# Your environment variables
os.environ["VERTEX_PROJECT"] = "project-a8f5b200-d874-4d72-b89"
os.environ["VERTEX_LOCATION"] = "us-central1"
os.environ["VERTEX_VISION_MODEL"] = "gemini-3.5-flash"
os.environ["VERTEX_VISION_LOCATION"] = "global"

# Initialize the client using your vision/model location
client = genai.Client(
    vertexai=True,
    project=os.environ["VERTEX_PROJECT"],
    location=os.environ["VERTEX_VISION_LOCATION"],
)

# Send the test prompt
response = client.models.generate_content(
    model=os.environ["VERTEX_VISION_MODEL"],
    contents="Who is the PM of India?",
)

print(response.text)
