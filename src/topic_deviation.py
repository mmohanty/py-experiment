from sentence_transformers import SentenceTransformer, util
from transformers import AutoModel
from sentence_transformers.models import Pooling, Transformer
import torch
import numpy as np

# --- 1. Model Setup (Reusing your successful manual construction) ---
model_local_path = "/Users/manas/work/aiml/models-hf/sentence-transformers/all-mpnet-base-v2"
WORD_EMBEDDING_DIMENSION = 768

transformer_model = Transformer(model_local_path)
pooling_layer = Pooling(
    word_embedding_dimension=WORD_EMBEDDING_DIMENSION,
    pooling_mode_mean_tokens=True,
    pooling_mode_cls_token=False,
    pooling_mode_max_tokens=False
)
model = SentenceTransformer(modules=[transformer_model, pooling_layer])
print(f"Model {model_local_path} loaded and ready for use.")

# --- 2. Configuration for Topic Detection ---
# The threshold determines how low the similarity must drop to flag a deviation.
# A value between 0.5 and 0.7 is a good starting point.
TOPIC_DEVIATION_THRESHOLD = 0.55

# --- 3. Conversation Log (Simulated) ---
conversation_history = []


def check_topic_drift_revised(new_utterance, history, window_size=4):
    """
    Checks if a new utterance deviates from the average embedding of the context window.
    """
    history.append(new_utterance)

    if len(history) < 2:
        return 1.0, "Start of conversation. Establishing topic."

    # 2a. Define the comparison window (all sentences EXCEPT the new one)
    context_sentences = history[max(0, len(history) - window_size - 1): -1]

    # 2b. Encode all sentences in the context window
    # Normalize embeddings is crucial for averaging
    context_embeddings_tensor = model.encode(context_sentences,
                                             convert_to_tensor=True,
                                             normalize_embeddings=True)

    # Calculate the average (centroid) of the context embeddings
    context_centroid = torch.mean(context_embeddings_tensor, dim=0, keepdim=True)

    # 2c. Encode the new utterance
    new_utterance_embedding = model.encode(new_utterance,
                                           convert_to_tensor=True,
                                           normalize_embeddings=True)

    # 2d. Calculate Cosine Similarity between centroid and new utterance
    # Note: util.cos_sim expects two tensors, so we use item() for the scalar result.
    similarity = util.cos_sim(context_centroid, new_utterance_embedding).item()

    # 2e. Check for Deviation
    if similarity < TOPIC_DEVIATION_THRESHOLD:
        return similarity, "**TOPIC DEVIATION DETECTED**"
    else:
        return similarity, "On topic."





# --- 4. Running the Simulation ---
print("\n--- Conversation Simulation ---")

utterances = [
    "A: I think we should focus on the Q3 marketing budget for now.",  # Initial Topic: Q3 Marketing Budget
    "B: Right. Did we get the final numbers on the social media ad spend?",
    "A: Yes, it came in 10% under projection, which is great.",
    "B: That's good news. By the way, my car broke down this morning on the way in.",  # TOPIC DEVIATION
    "A: Oh no! That sounds terrible. Did you call a tow truck?",
    "B: Yeah, but going back to the budget, we need to reallocate that 10%.",  # Returning to Topic
    "A: Exactly. Let's put it into the content creation team."
]

for i, utterance in enumerate(utterances):
    score, status = check_topic_drift_revised(utterance, conversation_history, window_size=4)

    print(f"\n[{i + 1}] {utterance}")
    print(f"   Similarity: {score:.4f}")
    print(f"   Status:     {status}")

    if status.startswith('**'):
        print(
            f"   (Context was: '{' '.join(conversation_history[-4:-1])[:50]}...')")  # Show context leading up to shift