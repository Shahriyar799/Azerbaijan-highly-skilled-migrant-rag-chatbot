from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

API_URL = "http://127.0.0.1:5050/chat/"

API_KEY = os.getenv("API_KEY")
