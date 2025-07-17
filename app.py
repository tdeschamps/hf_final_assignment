import os
import gradio as gr
import requests
import pandas as pd
import logging
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Import our new agent with fallback
try:
    from gaia_agent import GAIAAgent
    AGENT_AVAILABLE = True
    logger.info("✅ Multi-agent GAIA implementation imported successfully")
except ImportError as e:
    logger.error(f"Could not import GAIA agent: {e}")
    AGENT_AVAILABLE = False

# Check availability flags
try:
    from gaia_agent import OPENAI_AVAILABLE, ANTHROPIC_AVAILABLE, SERPAPI_AVAILABLE, TOOLS_AVAILABLE
except ImportError:
    # Fallback checks
    OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
    ANTHROPIC_AVAILABLE = bool(os.getenv("ANTHROPIC_API_KEY"))
    SERPAPI_AVAILABLE = bool(os.getenv("SERPAPI_API_KEY"))
    TOOLS_AVAILABLE = True

# (Keep Constants as is)
# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

def run_and_submit_all():
    """
    Fetches all questions, runs the GAIAAgent on them, submits all answers,
    and displays the results.
    """
    # For local testing, we'll use a placeholder profile
    username = "toto_duduche"

    # --- Determine HF Space Runtime URL and Repo URL ---
    space_id = os.getenv("SPACE_ID", "test-space") # Get the SPACE_ID for sending link to the code

    print(f"User: {username}")

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"
    file_url = f"{api_url}/files"

    # 1. Instantiate Agent with enhanced capabilities
    try:
        if AGENT_AVAILABLE:
            # Create the multi-agent GAIA implementation
            try:
                from gaia_agent import GAIAAgent
                # Get model from environment variable with fallback
                model_name = os.getenv("GAIA_MODEL", "gpt-4.1-2025-04-14")
                agent = GAIAAgent(model_name)
                logger.info(f"✅ Multi-agent GAIA implementation created successfully with model: {model_name}")

                # Test the agent
                test_result = agent.process_question("Test: What is 2+2?")
                if isinstance(test_result, dict) and test_result.get("answer"):
                    logger.info("✅ Agent test passed")
                else:
                    raise Exception("Agent test failed")

            except Exception as e:
                logger.warning(f"Multi-agent implementation failed: {e}")
                return f"❌ Multi-agent GAIA implementation failed: {e}", None
        else:
            return "❌ GAIA Agent not available. Please install missing dependencies.", None
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None

    # In the case of an app running as a hugging Face space, this link points toward your codebase
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
             print("Fetched questions list is empty.")
             return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
         print(f"Error decoding JSON response from questions endpoint: {e}")
         print(f"Response text: {response.text[:500]}")
         return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run your Agent with enhanced capabilities
    results_log = []
    answers_payload = []
    logger.info(f"🚀 Running enhanced agent on {len(questions_data)} questions...")

    successful_answers = 0
    total_questions = len(questions_data)

    for i, item in enumerate(questions_data):
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name")

        if not task_id or question_text is None:
            logger.warning(f"Skipping item with missing task_id or question: {item}")
            continue

        logger.info(f"📝 Processing question {i+1}/{total_questions}: {task_id}")
        logger.info(f"Question: {question_text[:150]}...")

        # Initialize file processing variables
        downloaded_files = []
        images = []
        video_urls = []

        # Check for YouTube URLs in the question text
        youtube_patterns = [
            r'https?://(?:www\.)?youtube\.com/watch\?v=[\w-]+',
            r'https?://youtu\.be/[\w-]+',
            r'https?://(?:www\.)?youtube\.com/embed/[\w-]+'
        ]

        import re
        for pattern in youtube_patterns:
            matches = re.findall(pattern, question_text)
            if matches:
                video_urls.extend(matches)
                logger.info(f"🎬 YouTube URLs detected: {matches}")

        # Check if there's a file to download
        if file_name and file_name.strip():
            logger.info(f"📎 File attached: {file_name}")
            try:
                # Download the file
                file_download_url = f"{file_url}/{task_id}"
                logger.info(f"Downloading file from: {file_download_url}")

                file_response = requests.get(file_download_url, timeout=30)
                file_response.raise_for_status()

                # Save file temporarily
                import tempfile
                temp_dir = tempfile.mkdtemp()
                file_path = os.path.join(temp_dir, file_name)

                with open(file_path, 'wb') as f:
                    f.write(file_response.content)

                # Categorize file type for appropriate agent handling
                file_extension = os.path.splitext(file_name)[1].lower()

                # Image files
                image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']
                # Audio files
                audio_extensions = ['.mp3', '.wav', '.m4a', '.ogg', '.flac', '.aac']
                # Data files
                data_extensions = ['.txt', '.json', '.yaml', '.yml', '.csv', '.xlsx', '.xls', '.pdf', '.docx', '.doc']

                if file_extension in image_extensions:
                    images.append(file_path)
                    logger.info(f"🖼️ Image file detected: {file_name}")
                elif file_extension in audio_extensions:
                    downloaded_files.append(file_path)
                    logger.info(f"🎵 Audio file detected: {file_name}")
                elif file_extension in data_extensions:
                    downloaded_files.append(file_path)
                    logger.info(f"📊 Data file detected: {file_name}")
                else:
                    # Default to treating as data file
                    downloaded_files.append(file_path)
                    logger.info(f"📄 File treated as data file: {file_name}")

                logger.info(f"✅ File downloaded and categorized successfully: {file_path}")

            except Exception as e:
                logger.error(f"❌ Failed to download file {file_name}: {e}")
                # Continue processing without the file

        try:
            # Use enhanced agent calling method with proper file categorization
            if hasattr(agent, 'process_question'):
                result = agent.process_question(
                    question=question_text,
                    files=downloaded_files,
                    images=images,
                    video_urls=video_urls
                )
                submitted_answer = result.get("answer", "Unable to generate answer")
            else:
                submitted_answer = agent(question_text, task_id)

            # Validate answer quality
            if submitted_answer and not submitted_answer.startswith("ERROR") and len(submitted_answer.strip()) > 0:
                successful_answers += 1
                logger.info(f"✅ Answer generated: {submitted_answer[:100]}...")
            else:
                logger.warning(f"⚠️ Poor quality answer: {submitted_answer}")

            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:200] + "..." if len(question_text) > 200 else question_text,
                "Submitted Answer": submitted_answer
            })

        except Exception as e:
            error_msg = f"AGENT ERROR: {e}"
            logger.error(f"❌ Error running agent on task {task_id}: {e}")
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:200] + "..." if len(question_text) > 200 else question_text,
                "Submitted Answer": error_msg
            })

        # Cleanup downloaded files
        all_files = downloaded_files + images
        for file_path in all_files:
            try:
                import shutil
                temp_dir = os.path.dirname(file_path)
                shutil.rmtree(temp_dir)
                logger.debug(f"🗑️ Cleaned up temporary file: {file_path}")
            except Exception as cleanup_error:
                logger.warning(f"Failed to cleanup file {file_path}: {cleanup_error}")

    # Log success statistics
    success_rate = (successful_answers / total_questions) * 100 if total_questions > 0 else 0
    logger.info(f"📊 Agent performance: {successful_answers}/{total_questions} ({success_rate:.1f}% success rate)")

    if not answers_payload:
        error_msg = "Agent did not produce any answers to submit."
        logger.error(error_msg)
        return error_msg, pd.DataFrame(results_log)

    # 4. Prepare Submission
    submission_data = {"username": username.strip(), "agent_code": agent_code, "answers": answers_payload}
    status_update = f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'..."
    print(status_update)

    # 5. Submit
    print(f"Submitting {len(answers_payload)} answers to: {submit_url}")
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df


# --- Build Gradio Interface using Blocks ---
with gr.Blocks() as demo:
    gr.Markdown("# Advanced GAIA Agent Evaluation Runner")
    gr.Markdown(
        """
        **Instructions:**

        1.  **Setup**: Clone this space and add your API keys to `.env` file:
            - `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (required for AI reasoning)
            - `SERPAPI_API_KEY` (optional, for web search capabilities)
            - `GAIA_MODEL` (optional, defaults to gpt-4.1-2025-04-14)

        2.  **Customize**: Modify the `GAIAAgent` class to implement your own tools and reasoning logic.

        3.  **Login**: Use the Hugging Face login button below.

        4.  **Run**: Click 'Run Evaluation & Submit All Answers' to test on all GAIA questions.

        **Enhanced Agent Capabilities:**
        - ✅ **Multi-Agent Architecture**: Specialized agents for different tasks
        - ✅ **Smart File Processing**:
          - 📊 Data files (TXT, JSON, YAML, CSV, XLSX, PDF, DOCX)
          - 🎵 Audio files (MP3, WAV, M4A, OGG, FLAC, AAC)
          - 🖼️ Image files (JPG, PNG, GIF, BMP, TIFF, WEBP)
        - ✅ **YouTube Video Analysis**: Automatic detection and processing of YouTube URLs
        - ✅ **Web Search**: Current information retrieval via SerpAPI
        - ✅ **Mathematical Reasoning**: Advanced calculations and problem solving
        - ✅ **Answer Optimization**: GAIA benchmark compliance with precise output

        ---
        **Configuration Status:**
        """
    )

    # Show configuration status
    config_status = []

    # Show model configuration
    model_name = os.getenv("GAIA_MODEL", "gpt-4.1-2025-04-14")
    config_status.append(f"🤖 Model: {model_name}")

    if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        config_status.append("✅ OpenAI API configured")
    elif OPENAI_AVAILABLE:
        config_status.append("⚠️ OpenAI available but API key missing")
    else:
        config_status.append("❌ OpenAI not available")

    if ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY"):
        config_status.append("✅ Anthropic API configured")
    elif ANTHROPIC_AVAILABLE:
        config_status.append("⚠️ Anthropic available but API key missing")
    else:
        config_status.append("❌ Anthropic not available")

    if SERPAPI_AVAILABLE and os.getenv("SERPAPI_API_KEY"):
        config_status.append("✅ SerpAPI configured")
    elif SERPAPI_AVAILABLE:
        config_status.append("⚠️ SerpAPI available but key missing")
    else:
        config_status.append("❌ SerpAPI not available")

    if TOOLS_AVAILABLE:
        config_status.append("✅ File processing tools available")
    else:
        config_status.append("❌ Some tool libraries missing")

    gr.Markdown("\n".join(config_status))

    if not any([OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"),
                ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY")]):
        gr.Markdown("**⚠️ Warning: No AI API keys configured. Agent will not work properly.**")

    # Note: Login button is commented out for local testing
    # Uncomment for deployment on Hugging Face Spaces
    # gr.LoginButton()

    run_button = gr.Button("Run Evaluation & Submit All Answers")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    # Removed max_rows=10 from DataFrame constructor
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(
        fn=run_and_submit_all,
        inputs=[],
        outputs=[status_output, results_table]
    )

if __name__ == "__main__":
    print("\n" + "-"*30 + " App Starting " + "-"*30)
    # Check for SPACE_HOST and SPACE_ID at startup for information
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID") # Get SPACE_ID at startup

    if space_host_startup:
        print(f"✅ SPACE_HOST found: {space_host_startup}")
        print(f"   Runtime URL should be: https://{space_host_startup}.hf.space")
    else:
        print("ℹ️  SPACE_HOST environment variable not found (running locally?).")

    if space_id_startup: # Print repo URLs if SPACE_ID is found
        print(f"✅ SPACE_ID found: {space_id_startup}")
        print(f"   Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(f"   Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main")
    else:
        print("ℹ️  SPACE_ID environment variable not found (running locally?). Repo URL cannot be determined.")

    print("-"*(60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for Basic Agent Evaluation...")
    demo.launch(debug=True, share=False)
