import os
import re
import json
import time
import google.generativeai as genai
from pathlib import Path
import logging
from datetime import timedelta

# --- Configuration ---
TRANSCRIPT_DIR = Path("transcript")
SECTIONS_DIR = Path("sections")
MODEL_NAME = "gemini-2.5-pro-exp-03-25" # Use the specific model available to you
MAX_RETRIES = 3
RETRY_DELAY = 5 # seconds
MAX_CONTINUATION_ATTEMPTS = 5 # Max times to ask the model to continue for a single file
# Set safety settings to allow potentially longer/complex content if needed
# Be aware of the implications of changing safety settings.
SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]
GENERATION_CONFIG = {
    # "max_output_tokens": 8192, # Usually managed by the SDK/API, but can be set
    "temperature": 0.5, # Adjust creativity vs. factuality
}

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Helper Functions ---

def parse_srt(file_path):
    """Parses an SRT file into a list of entries and a full transcript string."""
    logging.info(f"Parsing SRT file: {file_path}")
    entries = []
    full_transcript_for_llm = ""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Regex to capture sequence, time, and text blocks
        pattern = re.compile(r'(\d+)\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\n(.*?)(?=\n\n|\Z)', re.DOTALL | re.MULTILINE)
        matches = pattern.findall(content)

        if not matches:
            logging.warning(f"No standard SRT blocks found in {file_path}. Trying alternative parsing.")
             # Fallback for potentially slightly malformed SRTs (e.g., inconsistent newlines)
            lines = content.strip().split('\n')
            current_entry = {}
            text_buffer = []
            state = 'index' # index, time, text

            for i, line in enumerate(lines):
                line = line.strip()
                if not line and state == 'text': # End of text block
                    if current_entry and text_buffer:
                        current_entry['text'] = "\n".join(text_buffer).strip()
                        # Add to LLM transcript *before* resetting
                        llm_line = f"[{current_entry['start']} --> {current_entry['end']}] {current_entry['text']}\n"
                        full_transcript_for_llm += llm_line
                        entries.append(current_entry)
                    current_entry = {}
                    text_buffer = []
                    state = 'index'
                    continue

                if state == 'index':
                     if line.isdigit():
                         current_entry = {'id': line}
                         state = 'time'
                     # else: skip potentially empty lines before first index
                elif state == 'time':
                    time_match = re.match(r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})', line)
                    if time_match:
                        current_entry['start'] = time_match.group(1)
                        current_entry['end'] = time_match.group(2)
                        state = 'text'
                    else: # Invalid time format, reset
                        logging.warning(f"Invalid time format found near line {i+1} in {file_path}. Resetting block.")
                        current_entry = {}
                        text_buffer = []
                        state = 'index'
                elif state == 'text':
                    text_buffer.append(line)

            # Handle last entry if file doesn't end with newline
            if current_entry and text_buffer and 'start' in current_entry:
                 current_entry['text'] = "\n".join(text_buffer).strip()
                 llm_line = f"[{current_entry['start']} --> {current_entry['end']}] {current_entry['text']}\n"
                 full_transcript_for_llm += llm_line
                 entries.append(current_entry)

            if not entries: # If fallback also failed
                 raise ValueError("Could not parse any valid SRT blocks.")

        else: # Standard parsing successful
             for match in matches:
                seq, start, end, text = match
                text = text.strip()
                entries.append({'id': seq, 'start': start, 'end': end, 'text': text})
                # Format for LLM: include timestamp range for context
                llm_line = f"[{start} --> {end}] {text}\n"
                full_transcript_for_llm += llm_line


        logging.info(f"Successfully parsed {len(entries)} entries from {file_path}.")
        return entries, full_transcript_for_llm.strip()

    except FileNotFoundError:
        logging.error(f"SRT file not found: {file_path}")
        raise
    except Exception as e:
        logging.error(f"Error parsing SRT file {file_path}: {e}")
        raise

def get_gemini_response(prompt_text, api_key, model_name, attempt=1):
    """Sends prompt to Gemini and handles potential errors with retries."""
    logging.info(f"Sending request to Gemini (Attempt {attempt})...")
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name,
            safety_settings=SAFETY_SETTINGS,
            generation_config=GENERATION_CONFIG
            )
        response = model.generate_content(prompt_text)

        # Check for safety blocks or other explicit refusals
        if not response.candidates:
             # Look for block reason in prompt feedback if available
            block_reason = response.prompt_feedback.block_reason if hasattr(response.prompt_feedback, 'block_reason') else "Unknown"
            error_message = f"Gemini request blocked or failed. Reason: {block_reason}. Prompt Feedback: {response.prompt_feedback}"
            logging.error(error_message)
            # Depending on the block reason, a retry might not help
            if block_reason in ["SAFETY", "OTHER"]:
                 return None, "BLOCKED" # Indicate a non-retryable block
            else:
                 return None, "API_ERROR" # Indicate a potentially retryable API issue

        # Accessing generated text safely
        if response.candidates[0].content and response.candidates[0].content.parts:
            generated_text = response.candidates[0].content.parts[0].text
        else:
            generated_text = "" # Model generated empty response

        finish_reason = response.candidates[0].finish_reason.name if response.candidates[0].finish_reason else "UNKNOWN"
        logging.info(f"Gemini response received. Finish Reason: {finish_reason}")

        # Check if the response might be incomplete due to output limits
        if finish_reason == "MAX_TOKENS":
            logging.warning("Potential truncation due to MAX_TOKENS.")
            return generated_text, "MAX_TOKENS"
        elif finish_reason == "STOP":
             return generated_text, "COMPLETE"
        elif finish_reason in ["SAFETY", "RECITATION", "OTHER"]:
             logging.warning(f"Generation stopped due to: {finish_reason}. Treating as potentially incomplete.")
             # Consider this incomplete if the JSON isn't valid yet, maybe retry won't help?
             return generated_text, "STOPPED_UNEXPECTEDLY"
        else: # Unknown reason
            return generated_text, "UNKNOWN_FINISH"


    except Exception as e:
        logging.error(f"Error interacting with Gemini API: {e}")
        # Distinguish potentially transient errors from others if possible
        # For now, treat most exceptions as potentially retryable API errors
        return None, "API_ERROR"

def validate_and_extract_json(text):
    """Attempts to parse JSON, potentially from incomplete/dirty LLM output."""
    # Try to find the start and end of the JSON list
    start_index = text.find('[')
    end_index = text.rfind(']')

    if start_index == -1:
        logging.warning("Could not find start of JSON list '[' in response.")
        return None, False # Not even partial JSON found

    # Extract potential JSON substring
    if end_index == -1:
        # No closing bracket, likely truncated. Try parsing what we have.
        potential_json = text[start_index:]
        is_potentially_complete = False
    else:
        potential_json = text[start_index : end_index + 1]
        is_potentially_complete = True # Has start and end brackets

    try:
        # Try parsing the extracted string
        parsed_json = json.loads(potential_json)
        # Basic validation: Is it a list? Does it contain dicts?
        if isinstance(parsed_json, list):
             # Could add more checks here (e.g., keys in dicts)
            logging.info(f"Successfully parsed JSON list with {len(parsed_json)} items.")
            # If it parsed and has closing bracket, assume complete for now
            return parsed_json, is_potentially_complete
        else:
            logging.warning("Parsed JSON is not a list.")
            return None, False # Parsed, but wrong structure

    except json.JSONDecodeError as e:
        logging.warning(f"JSON Decode Error: {e}. Response might be incomplete or malformed.")
        # If we found '[' and ']', but it failed to parse, it's likely malformed.
        # If we only found '[', it's likely truncated.
        return None, False # Indicate parsing failed


def format_timestamp_srt_to_hhmmss(srt_timestamp):
    """Converts HH:MM:SS,ms to HH:MM:SS string."""
    if not isinstance(srt_timestamp, str) or ',' not in srt_timestamp:
        return "00:00:00" # Default or error placeholder
    return srt_timestamp.split(',')[0]

# --- Main Processing Logic ---

def process_single_transcript(srt_path, output_path, api_key):
    """Processes a single SRT file to generate sectioned JSON."""
    logging.info(f"--- Starting processing for: {srt_path.name} ---")
    try:
        _, full_transcript_llm = parse_srt(srt_path)
        if not full_transcript_llm:
            logging.warning(f"Transcript is empty for {srt_path.name}. Skipping.")
            return False
    except Exception as e:
        logging.error(f"Failed to parse {srt_path.name}: {e}. Skipping.")
        return False

    base_prompt = f"""
Analyze the following lecture transcript, which includes timestamps for each segment.
Identify logical sections or topics within the lecture.
For each section, provide:
1. A concise and descriptive "title".
2. The "start_timestamp" of the *first* transcript segment included in that section (format HH:MM:SS,ms).
3. The "end_timestamp" of the *last* transcript segment included in that section (format HH:MM:SS,ms).
4. The full "transcript" text for that section, combining the text from all segments within the section's time range, preserving original line breaks within segments.

Output the result ONLY as a valid JSON list object. Each element in the list should be a JSON object with the keys "title", "start_timestamp", "end_timestamp", and "transcript". Ensure timestamps are precise and match the format in the input (HH:MM:SS,ms).

Example Input Segment:
[00:04:13,440 --> 00:04:15,559] for modern computing, right,
[00:04:15,559 --> 00:04:18,760] consist of hundreds of millions of transistors.

Example JSON Output Format:
[
  {{
    "title": "Introduction to Transistors",
    "start_timestamp": "00:04:13,440",
    "end_timestamp": "00:04:18,760",
    "transcript": "for modern computing, right,\\nconsist of hundreds of millions of transistors."
  }},
  {{
    "title": "Next Section Topic",
    "start_timestamp": "00:04:18,761", // Hypothetical next start
    "end_timestamp": "...",
    "transcript": "..."
  }}
]

Ensure the entire transcript is covered by the sections without gaps, unless there are large silent periods explicitly identifiable. Make sure the final output is *only* the JSON list, starting with '[' and ending with ']'.

Transcript:
{full_transcript_llm}
JSON Output:
[
""" # Note: We start the prompt with '[' to encourage correct formatting

    full_response_text = ""
    last_successful_response = ""
    continuation_count = 0
    last_error_type = None

    while continuation_count < MAX_CONTINUATION_ATTEMPTS:
        prompt = base_prompt if not full_response_text else f"""
The previous response was incomplete. Please continue generating the JSON list exactly where you left off.
Ensure the final output is a single, valid JSON list containing all sections.

Previous Output (ends here):
```json
{full_response_text}
Continue JSON Output:
"""
        current_retry = 0
        response_text = None
        finish_status = "API_ERROR" # Default to error state

        while current_retry < MAX_RETRIES:
            response_text, finish_status = get_gemini_response(prompt, api_key, MODEL_NAME, attempt=current_retry + 1)
            last_error_type = finish_status # Store the reason for potential failure

            if response_text is not None:
                logging.info(f"Received response chunk (length {len(response_text)}). Status: {finish_status}")
                break # Success or non-retryable error like BLOCKED
            elif finish_status == "BLOCKED":
                logging.error(f"Generation blocked for {srt_path.name}. Cannot continue.")
                return False # Non-retryable
            else: # API_ERROR or other retryable issue
                current_retry += 1
                logging.warning(f"Retrying ({current_retry}/{MAX_RETRIES}) after {RETRY_DELAY} seconds due to {finish_status}...")
                time.sleep(RETRY_DELAY)

        if response_text is None:
            logging.error(f"Failed to get response from Gemini for {srt_path.name} after {MAX_RETRIES} retries. Last error type: {last_error_type}. Skipping file.")
            return False

        # Append the new response text. Handle the initial prompt case.
        if not full_response_text:
             # The base prompt already includes '[', so the response should start directly with '{' or be empty.
             # We need to reconstruct the full potential JSON list.
             if response_text.strip().startswith('{'):
                 full_response_text = "[" + response_text # Add the opening bracket expected from the prompt guide
             elif response_text.strip().startswith('['): # Model might ignore instruction and add its own bracket
                 full_response_text = response_text
             else: # Unexpected start
                 full_response_text += response_text # Append anyway, might be parseable later
        else:
            # Append the continuation chunk. The prompt asks it to continue,
            # so it should ideally just provide the next part of the JSON.
            # Need to handle potential overlaps or missing commas if the model doesn't perfectly continue.
            # A simple approach: if the existing text doesn't end with ',' and the new text starts with '{', add a comma.
            clean_existing = full_response_text.strip()
            clean_new = response_text.strip()
            if clean_existing.endswith('}') and clean_new.startswith('{'):
                 full_response_text += ",\n" + response_text # Add comma separator
            elif clean_existing.endswith(',') and clean_new.startswith(','): # Avoid double commas
                 full_response_text += response_text.lstrip(',')
            elif not clean_existing.endswith('[') and not clean_existing.endswith(','): # Needs separator likely
                 # This case is tricky. Could be inside a string or just missing a comma.
                 # Let's assume a comma is needed if it looks like it's starting a new object.
                 if clean_new.startswith('{'):
                     full_response_text += ",\n" + response_text
                 else:
                     full_response_text += response_text # Append directly, hope for the best
            else:
                 full_response_text += response_text # Append directly

        last_successful_response = full_response_text # Keep track of the latest raw text

        # --- Check for completion ---
        parsed_data, is_complete = validate_and_extract_json(full_response_text)

        if parsed_data is not None and is_complete:
            logging.info(f"Successfully generated and parsed complete JSON for {srt_path.name}.")
            # Optional: Final validation of structure
            if isinstance(parsed_data, list) and all(isinstance(item, dict) for item in parsed_data):
                 # Reformat timestamps in the final valid JSON to HH:MM:SS if needed
                 # based on original request example (though prompt asks for ms)
                 # Let's keep the milliseconds as requested in the detailed prompt.
                # for section in parsed_data:
                #    section['start_timestamp'] = format_timestamp_srt_to_hhmmss(section.get('start_timestamp'))
                #    section['end_timestamp'] = format_timestamp_srt_to_hhmmss(section.get('end_timestamp'))

                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(parsed_data, f, indent=4, ensure_ascii=False)
                logging.info(f"Successfully saved sections to {output_path}")
                return True
            else:
                 logging.error(f"Final JSON for {srt_path.name} has incorrect structure (not a list of objects). Saving raw output.")
                 # Save the raw output for debugging instead
                 output_path_raw = output_path.with_suffix(".raw.txt")
                 with open(output_path_raw, 'w', encoding='utf-8') as f:
                    f.write(last_successful_response)
                 logging.info(f"Saved raw Gemini output to {output_path_raw}")
                 return False


        elif finish_status == "MAX_TOKENS" or finish_status == "STOPPED_UNEXPECTEDLY" or (finish_status=="COMPLETE" and not is_complete):
             # Incomplete: MAX_TOKENS explicitly, or stopped but JSON is not valid/complete yet.
             continuation_count += 1
             logging.info(f"Response seems incomplete (Status: {finish_status}, Parsed: {parsed_data is not None}, CompleteFlag: {is_complete}). Attempting continuation ({continuation_count}/{MAX_CONTINUATION_ATTEMPTS}).")
             # Optional: Add a small delay before asking for continuation
             time.sleep(1)
        elif finish_status == "COMPLETE" and parsed_data is None:
             # Model finished but output is not valid JSON at all.
             logging.error(f"Model finished but output for {srt_path.name} is not valid JSON. Saving raw output.")
             output_path_raw = output_path.with_suffix(".raw.txt")
             with open(output_path_raw, 'w', encoding='utf-8') as f:
                 f.write(last_successful_response)
             logging.info(f"Saved raw Gemini output to {output_path_raw}")
             return False
        else: # Other finish reasons or unexpected states
             logging.error(f"Unhandled finish status '{finish_status}' or state for {srt_path.name}. Stopping processing for this file.")
             # Save raw output for debugging
             output_path_raw = output_path.with_suffix(".raw.txt")
             with open(output_path_raw, 'w', encoding='utf-8') as f:
                 f.write(last_successful_response)
             logging.info(f"Saved raw Gemini output to {output_path_raw}")
             return False


    # If loop finishes without returning True
    logging.error(f"Failed to generate complete JSON for {srt_path.name} after {MAX_CONTINUATION_ATTEMPTS} continuation attempts.")
    # Save the last (incomplete) response for debugging
    output_path_raw = output_path.with_suffix(".raw.txt")
    with open(output_path_raw, 'w', encoding='utf-8') as f:
        f.write(last_successful_response)
    logging.info(f"Saved last incomplete Gemini output to {output_path_raw}")
    return False

if __name__ == "__main__":
    logging.info("Script started.")
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logging.error("GOOGLE_API_KEY environment variable not set.")
        exit(1)

    if not TRANSCRIPT_DIR.is_dir():
        logging.error(f"Transcript directory not found: {TRANSCRIPT_DIR}")
        exit(1)

    SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    logging.info(f"Output directory: {SECTIONS_DIR}")

    processed_count = 0
    failed_count = 0
    skipped_count = 0

    srt_files = list(TRANSCRIPT_DIR.glob("*.srt"))
    if not srt_files:
         logging.warning(f"No .srt files found in {TRANSCRIPT_DIR}")
         exit(0)

    logging.info(f"Found {len(srt_files)} SRT files to process.")

    for srt_file in srt_files:
        output_filename = srt_file.stem + ".json"
        output_file_path = SECTIONS_DIR / output_filename

        if output_file_path.exists():
            logging.info(f"Output file {output_file_path} already exists. Skipping.")
            skipped_count += 1
            continue

        success = process_single_transcript(srt_file, output_file_path, api_key)
        if success:
            processed_count += 1
        else:
            failed_count += 1
        # Optional: Add a small delay between processing files to avoid rate limits
        time.sleep(2)

    logging.info("--- Processing Summary ---")
    logging.info(f"Successfully processed: {processed_count}")
    logging.info(f"Failed: {failed_count}")
    logging.info(f"Skipped (already exists): {skipped_count}")
    logging.info("Script finished.")