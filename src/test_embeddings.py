
import math

from openai import OpenAI
from azure.identity import (
    AzureCliCredential,
    get_bearer_token_provider
)

# Azure OpenAI configuration
ENDPOINT = (
    "https://openai-audit-copilot"
    ".openai.azure.com/openai/v1/"
)

DEPLOYMENT = "text-embedding-3-small"

# Authenticate without an API key
token_provider = get_bearer_token_provider(
    AzureCliCredential(),
    "https://cognitiveservices.azure.com/.default"
)

client = OpenAI(
    base_url=ENDPOINT,
    api_key=token_provider
)

# Test sentences
texts = [
    "Le chiffre d'affaires du groupe Orange.",
    "Les revenus annuels de l'entreprise Orange.",
    "Les émissions de gaz à effet de serre."
]

# Generate embeddings
response = client.embeddings.create(
    model=DEPLOYMENT,
    input=texts,
    dimensions=512
)

vectors = [
    item.embedding for item in response.data
]

# Cosine similarity
def cosine_similarity(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(y*y for y in b))

    return dot / (norm_a * norm_b)


print("Azure OpenAI connection: OK")
print("Embeddings generated:", len(vectors))
print("Dimensions:", len(vectors[0]))
print("First 5 values:", vectors[0][:5])

print("\n--- SIMILARITY TEST ---")

print(
    "Sentence 1 vs Sentence 2:",
    round(cosine_similarity(vectors[0], vectors[1]), 4)
)

print(
    "Sentence 1 vs Sentence 3:",
    round(cosine_similarity(vectors[0], vectors[2]), 4)
)

print("\nTokens consumed:", response.usage.total_tokens)
print("Test completed successfully!")
