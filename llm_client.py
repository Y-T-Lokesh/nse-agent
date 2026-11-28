import time
import logging
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

load_dotenv()
logger = logging.getLogger(__name__)
client = genai.Client()

CANDIDATE_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
]

def generate_with_fallback(prompt: str, config: types.GenerateContentConfig = None):
    """Automatically cycles across active Gemini models on 503 spikes."""
    for model_name in CANDIDATE_MODELS:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
        except ServerError:
            logger.warning(f"[503 Busy on {model_name}] Switching to next fallback...")
            time.sleep(1)
        except ClientError as e:
            logger.warning(f"[ClientError {e.code} on {model_name}] Skipping...")
            continue
    raise RuntimeError("All Gemini fallback models are temporarily busy.")
