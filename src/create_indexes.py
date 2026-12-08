
from azure.identity import AzureCliCredential
from azure.search.documents.indexes import SearchIndexClient

from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    HnswParameters,
    VectorSearchProfile
)

# ==========================================
# CONFIGURATION
# ==========================================

SEARCH_ENDPOINT = (
    "https://search-audit-copilot2026.search.windows.net"
)

EMBEDDING_DIMENSIONS = 512

INDEX_NAMES = [
    "audit-fixed",
    "audit-section"
]

credential = AzureCliCredential()

client = SearchIndexClient(
    endpoint=SEARCH_ENDPOINT,
    credential=credential
)


# ==========================================
# INDEX CREATION
# ==========================================

def create_index(index_name):

    # Define the index schema
    fields = [

        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True
        ),

        SearchableField(
            name="text",
            type=SearchFieldDataType.String,
            analyzer_name="fr.lucene"
        ),

        SimpleField(
            name="company",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True
        ),

        SimpleField(
            name="year",
            type=SearchFieldDataType.Int32,
            filterable=True
        ),

        SimpleField(
            name="document",
            type=SearchFieldDataType.String,
            filterable=True
        ),

        SimpleField(
            name="page",
            type=SearchFieldDataType.Int32,
            filterable=True
        ),

        SearchableField(
            name="section",
            type=SearchFieldDataType.String,
            analyzer_name="fr.lucene",
            filterable=True
        ),

        SimpleField(
            name="strategy",
            type=SearchFieldDataType.String,
            filterable=True
        ),

        SimpleField(
            name="chunk_index",
            type=SearchFieldDataType.Int32
        ),

        SimpleField(
            name="token_count",
            type=SearchFieldDataType.Int32
        ),

        # Vector field
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(
                SearchFieldDataType.Single
            ),
            searchable=True,
            hidden=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile"
        )
    ]

    # Configure HNSW vector search
    vector_search = VectorSearch(

        algorithms=[
            HnswAlgorithmConfiguration(
                name="hnsw-config",
                parameters=HnswParameters(
                    metric="cosine",
                    m=4,
                    ef_construction=400,
                    ef_search=500
                )
            )
        ],

        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config"
            )
        ]
    )

    # Create the index definition
    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search
    )

    # Create or update the index
    result = client.create_or_update_index(index)

    print(f"[OK] Index created: {result.name}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    for index_name in INDEX_NAMES:
        create_index(index_name)

    print("\n--- AVAILABLE INDEXES ---")

    for name in client.list_index_names():
        print(name)

    print("\nIndex creation completed!")
