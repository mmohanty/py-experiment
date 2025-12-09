import os

from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


load_dotenv(override=True)

# 1. Authenticate with your token
# Replace 'hf_YOUR_ACCESS_TOKEN_HERE' with your actual token string
try:
    token = os.getenv("HF_TOKEN")
    login(token=f"{token}")
    print("Successfully logged in via script.")
except Exception as e:
    print(f"Login failed: {e}")
    # Handle the error appropriately, maybe exit the script if login is critical

# 2. Define the model ID and download location
model_id = "meta-llama/Llama-3.1-8B"
# Define your specific location (e.g., in a 'models' directory within your project)
download_dir = "/Users/manas/work/aiml/models-hf/llama/llama_3_1_8b_local"

# 3. Download the model using the authenticated session
print(f"Attempting to download model to: {download_dir}")

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir=download_dir # Specify the location
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    cache_dir=download_dir, # Specify the location
    dtype=torch.bfloat16 # Recommended for this model if you have appropriate GPU/RAM
)

print("Download complete and model loaded!")