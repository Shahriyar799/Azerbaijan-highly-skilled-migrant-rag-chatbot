from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    google_api_key: str
    openai_api_key: str

    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"

    llm_temperature: float = 0

    llm_timeout: int = 60

    llm_max_retries: int = 3

    class Config:
        env_file = ".env"


settings = Settings()