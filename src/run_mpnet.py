from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer
from sentence_transformers.models import Pooling, Transformer

# --- 1. Define the model name and the required dimension ---
model_local_path = "/Users/manas/work/aiml/models-hf/sentence-transformers/all-mpnet-base-v2"
WORD_EMBEDDING_DIMENSION = 768

# --- 2. Load the base Transformer model and tokenizer ---
# The Transformer model handles the token embeddings.
transformer_model = Transformer(model_local_path)

# --- 3. Manually create the Pooling layer and pass the dimension ---
# The Pooling layer is what failed to load automatically.
# Here, we explicitly tell it the input dimension is 768.
pooling_layer = Pooling(
    word_embedding_dimension=WORD_EMBEDDING_DIMENSION,
    pooling_mode_mean_tokens=True,  # Standard pooling mode for all-mpnet-base-v2
    pooling_mode_cls_token=False,
    pooling_mode_max_tokens=False
)

# --- 4. Combine the layers into the final SentenceTransformer model ---
# The model is a sequential list of the transformer followed by the pooling.
model = SentenceTransformer(modules=[transformer_model, pooling_layer])

print(f"Model '{model_local_path}' successfully loaded by manual construction.")

# --- 5. Verification (Optional) ---
sentences = ["This model loads successfully now.", "The dimension was passed manually."]
embeddings = model.encode(sentences, convert_to_tensor=True)
print(embeddings)
print(f"Embeddings generated with shape: {embeddings.shape}")