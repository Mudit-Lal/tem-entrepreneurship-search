import os
import json
import argparse
import glob
import sys
from typing import List, Dict, Any

# LlamaIndex imports
from llama_index.core import (
    VectorStoreIndex,
    Document,
    StorageContext,
    load_index_from_storage
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Directory paths
SECTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections")
STORAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")

def load_json_files(directory: str) -> List[Document]:
    """Load all JSON files from a directory and convert them to LlamaIndex Documents."""
    json_files = glob.glob(os.path.join(directory, "*.json"))
    documents = []
    
    for file_path in json_files:
        try:
            with open(file_path, "r") as f:
                sections = json.load(f)
                
            for section in sections:
                # Create metadata with all fields except transcript
                metadata = {
                    "title": section["title"],
                    "start_timestamp": section["start_timestamp"],
                    "end_timestamp": section["end_timestamp"],
                    "source_file": os.path.basename(file_path)
                }
                
                # Create a Document with the transcript as content and other fields as metadata
                doc = Document(
                    text=section["transcript"], 
                    metadata=metadata
                )
                documents.append(doc)
                
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return documents

def create_index(documents: List[Document], llm, embedding_model):
    """Create and save a vector index from documents."""
    # Use sentence splitter for better chunking
    parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = parser.get_nodes_from_documents(documents)
    
    # Create the index
    index = VectorStoreIndex(
        nodes=nodes,
        llm=llm,
        embed_model=embedding_model,
    )
    
    # Save the index to disk
    os.makedirs(STORAGE_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    
    return index

def load_or_create_index(llm, embedding_model):
    """Load index from disk or create a new one if it doesn't exist."""
    if os.path.exists(STORAGE_DIR):
        try:
            storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
            index = load_index_from_storage(storage_context, llm=llm, embed_model=embedding_model)
            print("Loaded existing index from storage")
            return index
        except Exception as e:
            print(f"Error loading index: {e}, creating a new one...")
    
    # If we couldn't load the index or it doesn't exist, create a new one
    documents = load_json_files(SECTIONS_DIR)
    
    if not documents:
        print(f"No documents found in {SECTIONS_DIR}. Please add JSON transcript files.")
        sys.exit(1)
    
    print(f"Creating new index from {len(documents)} documents...")
    return create_index(documents, llm, embedding_model)

def process_query(query: str, index):
    """Process a natural language query and return relevant results."""
    query_engine = index.as_query_engine(
        response_mode="no_text",  # Return only node references, not synthetic answers
        similarity_top_k=5  # Return top 5 most relevant sections
    )
    
    response = query_engine.query(query)
    
    results = []
    for node in response.source_nodes:
        source_text = node.get_content()
        metadata = node.metadata
        
        # Calculate a human-readable relevance score (0-100%)
        relevance_score = int(node.score * 100) if hasattr(node, 'score') and node.score else None
        
        result = {
            "title": metadata.get("title", "Untitled"),
            "start_timestamp": metadata.get("start_timestamp", ""),
            "end_timestamp": metadata.get("end_timestamp", ""),
            "source_file": metadata.get("source_file", ""),
            "transcript": source_text,
            "relevance_score": relevance_score
        }
        results.append(result)
    
    return results

def format_results(results: List[Dict[str, Any]]) -> str:
    """Format the results for terminal output."""
    if not results:
        return "No relevant results found."
    
    output = []
    for i, result in enumerate(results, 1):
        relevance = f" (Relevance: {result['relevance_score']}%)" if result['relevance_score'] is not None else ""
        
        output.append(f"\n{'-'*80}")
        output.append(f"Result {i}{relevance}")
        output.append(f"{'-'*80}")
        
        # Extract the filename without extension
        source_file = result['source_file']
        video_id = os.path.splitext(source_file)[0]
        
        # Convert timestamp from HH:MM:SS,ms format to seconds for YouTube URL
        timestamp_parts = result['start_timestamp'].split(',')[0].split(':')
        seconds = int(timestamp_parts[0]) * 3600 + int(timestamp_parts[1]) * 60 + int(timestamp_parts[2])
        
        # Format the timestamp for display (HH:MM:SS)
        display_timestamp = ':'.join(timestamp_parts)
        
        output.append(f"Title: {result['title']}")
        output.append(f"URL: https://youtu.be/{video_id}?t={seconds}")
        output.append(f"Timestamp: {display_timestamp}")
        output.append(f"\nTranscript: {result['transcript']}")
    
    return "\n".join(output)

def main():
    parser = argparse.ArgumentParser(description='Query ASU lecture transcripts using natural language')
    parser.add_argument('query', nargs='?', help='Natural language query')
    parser.add_argument('--rebuild-index', action='store_true', help='Force rebuilding the index')
    
    args = parser.parse_args()
    
    # Check if OPENAI_API_KEY is set
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Please set it with: export OPENAI_API_KEY='your-api-key'")
        sys.exit(1)
    
    # Initialize OpenAI models
    llm = OpenAI(model="gpt-4o-mini", api_key=api_key)
    embedding_model = OpenAIEmbedding(
        model="text-embedding-3-small", 
        api_key=api_key,
        embed_batch_size=10  # Process 10 documents at a time during embedding
    )
    
    # Remove existing index if rebuild is requested
    if args.rebuild_index and os.path.exists(STORAGE_DIR):
        import shutil
        shutil.rmtree(STORAGE_DIR)
        print("Removed existing index, rebuilding...")
    
    # Load or create the index
    index = load_or_create_index(llm, embedding_model)
    
    # Process the query if provided
    if args.query:
        results = process_query(args.query, index)
        print(format_results(results))
    else:
        # If no query provided, start interactive mode
        print("Interactive query mode. Type 'exit' to quit.")
        while True:
            query = input("\nEnter your query: ")
            if query.lower() in ('exit', 'quit'):
                break
                
            results = process_query(query, index)
            print(format_results(results))

if __name__ == "__main__":
    main()