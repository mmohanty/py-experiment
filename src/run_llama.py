import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# NOTE: No need for BitsAndBytesConfig or bitsandbytes library on MPS

# ⚠️ --- DEFINE YOUR LOCAL PATH ---
local_path = "/Users/manas/work/aiml/models-hf/llama/llama_3_1_8b_local"  # <-- REPLACE WITH YOUR ACTUAL LOCAL FOLDER PATH

print(f"Loading model from local directory: {local_path} using MPS backend...")

system_prompt = """
    You are a helpful assistant.
    """

try:
    # --- ⭐️ STEP 1: DEFINE THE DEVICE FOR MAC MPS ⭐️ ---
    # The device should be "mps" if available, otherwise fall back to "cpu"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    if not torch.backends.mps.is_available():
        raise EnvironmentError("MPS not available. Check your PyTorch installation and macOS version.")

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)

    # Load the model with float16 precision (half memory, better speed on MPS)
    model = AutoModelForCausalLM.from_pretrained(
        local_path,
        local_files_only=True,
        torch_dtype=torch.float16,  # Critical for memory limits
    ).to(device)  # Move the entire model to the MPS device

    model.eval()

    print(f"Model successfully loaded onto {model.device}!")

    # --- Run an inference (generate text) ---
    print("\nGenerating a response...")

    # Prepare the input prompt in Llama's chat format


    messages = [
        {"role": "system", f"content": f"{system_prompt}"},
        {"role": "user",
         "content": "Explain how to run a locally downloaded language model, focusing on speed and memory constraints."},
    ]

    # Apply chat template and ensure tensors are on the correct device
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(device)

    # Generate text (Reduced max_new_tokens is a common fix for buffer size errors on MPS)
    generated_ids = model.generate(
        model_inputs,
        max_new_tokens=128,  # <-- Reduced tokens to avoid buffer size error
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    newly_generated_tokens = generated_ids[0, model_inputs.shape[-1]:]
    response = tokenizer.decode(newly_generated_tokens, skip_special_tokens=True)

    print("\n--- Model Output ---")
    print(response.strip())
    print("--------------------")

except EnvironmentError as e:
    print(f"\nEnvironment Error: {e}")
except Exception as e:
    print(f"\nAn error occurred while running the model: {e}")
    print("Try reducing 'max_new_tokens' further to address the Invalid buffer size issue.")