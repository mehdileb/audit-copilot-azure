
from openai import OpenAI
from azure.identity import (
    AzureCliCredential,
    get_bearer_token_provider
)

# Secure authentication with Microsoft Entra ID
credential = AzureCliCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default"
)

client = OpenAI(
    base_url=(
        "https://openai-audit-copilot"
        ".openai.azure.com/openai/v1/"
    ),
    api_key=token_provider
)

# Test the deployed language model
response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {
            "role": "system",
            "content": "Tu es un assistant spécialisé en audit financier."
        },
        {
            "role": "user",
            "content": "Explique le chiffre d'affaires en deux phrases."
        }
    ],
    temperature=0,
    max_completion_tokens=200
)

print("Response:", response.choices[0].message.content)

print("\n--- TOKEN USAGE ---")
print("Input tokens:", response.usage.prompt_tokens)
print("Output tokens:", response.usage.completion_tokens)
print("Total tokens:", response.usage.total_tokens)

print("\nLLM connection: OK")
