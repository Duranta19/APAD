"""APAD application package.

Load .env on import so every entry point — uvicorn, `python -m app.*`
scripts, tests — sees the same configuration without needing a wrapper
flag. Real process environment variables already set are not overridden.
"""

from dotenv import load_dotenv

load_dotenv()
