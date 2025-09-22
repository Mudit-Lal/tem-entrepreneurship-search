import os
import json
import argparse
import glob
import sys
from typing import List, Dict, Any, Optional
from supermemory import Supermemory

# Directory paths
SECTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections")

class SupermemoryQuery:
    """Query engine using Supermemory for semantic search of lecture transcripts."""

    def __init__(self, api_key: str, user_id: Optional[str] = None):
        """Initialize the Supermemory client."""
        self.client = Supermemory(api_key=api_key)
        self.user_id = user_id or "default_user"
        self.container_tag = f"entrepreneurship_lectures_{self.user_id}"

    def ingest_json_files(self, directory: str) -> int:
        """Ingest all JSON transcript files into Supermemory."""
        json_files = glob.glob(os.path.join(directory, "*.json"))
        total_ingested = 0

        for file_path in json_files:
            try:
                with open(file_path, "r") as f:
                    sections = json.load(f)

                for section in sections:
                    # Create document content with structured format
                    content = f"Title: {section['title']}\n\nTranscript: {section['transcript']}"

                    # Create metadata
                    metadata = {
                        "title": section["title"],
                        "start_timestamp": section["start_timestamp"],
                        "end_timestamp": section["end_timestamp"],
                        "source_file": os.path.basename(file_path),
                        "video_id": os.path.splitext(os.path.basename(file_path))[0]
                    }

                    # Ingest into Supermemory
                    self.client.documents.add(
                        content=content,
                        container_tag=self.container_tag,
                        metadata=metadata
                    )
                    total_ingested += 1

            except Exception as e:
                print(f"Error ingesting {file_path}: {e}")

        return total_ingested

    def check_and_ingest_data(self, force_reingest: bool = False):
        """Check if data exists in Supermemory, ingest if needed."""
        if force_reingest:
            print("Force reingesting data...")
            total_ingested = self.ingest_json_files(SECTIONS_DIR)
            print(f"Ingested {total_ingested} sections into Supermemory")
            return

        # Check if we have any memories with our container tag
        try:
            test_results = self.client.search.documents(
                q="test",
                container_tags=[self.container_tag],
                limit=1,
                include_full_docs=True
            )

            if not test_results.results:
                print("No existing data found, ingesting transcript files...")
                total_ingested = self.ingest_json_files(SECTIONS_DIR)
                print(f"Ingested {total_ingested} sections into Supermemory")
            else:
                print("Found existing data in Supermemory")

        except Exception as e:
            print(f"Error checking existing data: {e}, attempting to ingest...")
            total_ingested = self.ingest_json_files(SECTIONS_DIR)
            print(f"Ingested {total_ingested} sections into Supermemory")

    def search_memories(self, query: str, limit: int = 5, threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Search memories using Supermemory semantic search."""
        try:
            response = self.client.search.documents(
                q=query,
                container_tags=[self.container_tag],
                limit=limit,
                rewrite_query=True,
                include_full_docs=True
            )

            results = []
            for memory in response.results:
                # Extract transcript content (remove "Title: X\n\nTranscript: " prefix)
                content = memory.content
                if content and content.startswith("Title:"):
                    parts = content.split("\n\nTranscript: ", 1)
                    transcript = parts[1] if len(parts) > 1 else content
                else:
                    transcript = content

                metadata = memory.metadata or {}

                # Convert Supermemory score to percentage (0-100%)
                relevance_score = memory.score

                result = {
                    "title": metadata.get("title", "Untitled"),
                    "start_timestamp": metadata.get("start_timestamp", ""),
                    "end_timestamp": metadata.get("end_timestamp", ""),
                    "source_file": metadata.get("source_file", ""),
                    "transcript": transcript,
                    "relevance_score": relevance_score
                }
                results.append(result)

            return results

        except Exception as e:
            print(f"Error searching memories: {e}")
            return []

def process_query(query: str, supermemory_client):
    """Process a natural language query and return relevant results."""
    return supermemory_client.search_memories(query)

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
    parser = argparse.ArgumentParser(description='Query ASU lecture transcripts using natural language with Supermemory')
    parser.add_argument('query', nargs='?', help='Natural language query')
    parser.add_argument('--reingest', action='store_true', help='Force reingesting all transcript data')
    parser.add_argument('--user-id', type=str, help='User ID for organizing memories (optional)')

    args = parser.parse_args()

    # Check if SUPERMEMORY_API_KEY is set
    api_key = os.environ.get("SUPERMEMORY_API_KEY")
    if not api_key:
        print("Error: SUPERMEMORY_API_KEY environment variable not set.")
        print("Please set it with: export SUPERMEMORY_API_KEY='your-api-key'")
        sys.exit(1)

    # Initialize Supermemory client
    supermemory_client = SupermemoryQuery(api_key=api_key, user_id=args.user_id)

    # Check and ingest data if needed
    supermemory_client.check_and_ingest_data(force_reingest=args.reingest)

    # Process the query if provided
    if args.query:
        results = process_query(args.query, supermemory_client)
        print(format_results(results))
    else:
        # If no query provided, start interactive mode
        print("Interactive query mode. Type 'exit' to quit.")
        while True:
            query = input("\nEnter your query: ")
            if query.lower() in ('exit', 'quit'):
                break

            results = process_query(query, supermemory_client)
            print(format_results(results))

if __name__ == "__main__":
    main()
