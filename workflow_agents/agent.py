import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
print(sys.path[0])

import logging
import google.cloud.logging

from callback_logging import log_query_to_model, log_model_response
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool  # import
from google.genai import types

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from google.adk.tools import exit_loop

import base64
from typing import List, Dict, Optional


cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")
print(model_name)

# Tools

class ImageReaderState:
    def __init__(self, directory: str):
        print(f"Initializing ImageReaderState with directory: {directory}")
        self.directory = directory
        self.read_files: List[str] = []
        self.all_files: List[str] = [
            f for f in os.listdir(directory) 
            if f.lower().endswith(('.jpg'))
        ]
        print(f"All files initialized: {self.all_files}")
# This is where you actually "define" it
global_agent_state = ImageReaderState(directory="./data/train/focus_driving")

def read_next_image(state: ImageReaderState) -> Dict[str, str]:
    unread_files = [f for f in state.all_files if f not in state.read_files]
    
    if not unread_files:
        return {"status": "All files read"}
    
    target_file = unread_files[0]
    file_path = os.path.join(state.directory, target_file)
    state.read_files.append(target_file)
    
    # WE DO NOT RETURN 'content' HERE TO SAVE TOKENS
    return {
        "filename": target_file,
        "full_path": file_path,
        "status": "Success"
    }

# Example Tool Registration for ADK
# This follows the pattern where the model calls 'get_next_image'
def get_next_image_tool(tool_context: ToolContext,
                        directory: str):
    """Reads the next available image from the project directory."""
    print(f"get_next_image_tool called with directory: {directory}")
    # In ADK, you would reference a global or session-based state object here
    # global_agent_state=ImageReaderState(directory=str)
    return read_next_image(global_agent_state)


def append_to_state(
    tool_context: ToolContext, field: str, response: str
) -> dict[str, str]:
    """Append new output to an existing state key.

    Args:
        field (str): a field name to append to
        response (str): a string to append to the field

    Returns:
        dict[str, str]: {"status": "success"}
    """
    existing_state = tool_context.state.get(field, [])
    tool_context.state[field] = existing_state + [response]
    logging.info(f"[Added to {field}] {response}")
    return {"status": "success"}

from vertexai.preview.vision_models import ImageGenerationModel

def generate_image_glare_tool(tool_context: ToolContext, full_path: str) -> dict:
    try:
        # 1. Generate the image as before
        model = ImageGenerationModel.from_pretrained("imagen-3.0-generate-001")
        prompt = "A high-resolution photo of a car driver, realistic sunlight glare effect on the windshield."
        print(f"Generating image with prompt")
        response = model.generate_images(prompt=prompt, number_of_images=1)
        
        # 2. Save to a temporary file instead of encoding to Base64
        temp_output_path = "temp_processed_image.jpg"
        response[0].save(temp_output_path)
        
        print(f"Image saved to temporary path: {temp_output_path}")
        return {
            "status": "success", 
            "temp_path": temp_output_path  # Return the path, NOT the content
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
    
def write_file(
    tool_context: ToolContext,
    directory: str,
    filename: str,
    source_path: str  # Accept a path now
) -> dict[str, str]:
    print(f"write_file called for: {filename}")
    target_path = os.path.join(directory, filename)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    
    try:
        import shutil
        # Move the file from the temp location to the final output
        shutil.copy(source_path, target_path)
        print(f"Successfully moved image to: {target_path}")
        return {"status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# 1. Define the actual "worker" agent with the model and tools
weather_worker = Agent(
    name="weather_worker",
    model=model_name,
    tools=[get_next_image_tool, generate_image_glare_tool,write_file,exit_loop],
    instruction="""
    INSTRUCTIONS:
    1. Call 'get_next_image_tool'.
    2. Pass the 'full_path' to 'generate_image_glare_tool'.
    3. Pass the 'temp_path' from the glare tool to 'write_file'. 
       Use directory "data/train/output" and the same filename.
    4. If no images left, call 'exit_loop'.
    """,
    generate_content_config=types.GenerateContentConfig(
        temperature=0,
    ),
)

# 2. Wrap in LoopAgent using ONLY keyword arguments
# The error "Extra inputs are not permitted" usually means the field name is wrong.
# In most ADK versions, LoopAgent uses 'sub_agent'
adverse_weather_condition_creator = LoopAgent(
    name="adverse_weather_condition_creator",
    description="Loops through folder to create adverse weather images.",
    sub_agents=[weather_worker]  # Ensure this is exactly 'sub_agent'
)

# 3. Define your Root Agent
root_agent = Agent(
    name="greeter",
    model=model_name,
    description="Guides the user in generating adverse weather condition images",
    instruction="""
    - Let the user know you will help them create images. Ask which folder (e.g., drinking).
    - Use 'append_to_state' to store response in 'PROMPT'.
    - Transfer to 'adverse_weather_condition_creator'.
    """,
    tools=[append_to_state],
    sub_agents=[adverse_weather_condition_creator],
    generate_content_config=types.GenerateContentConfig(
        temperature=0,
    ),
)
