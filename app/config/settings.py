from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    google_api_key: str | None = None
    openai_api_key: str | None = None
    api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0
    llm_timeout: int = 60
    llm_max_retries: int = 3
    current_minimum_wage_azn: int | None = None
    current_minimum_wage_effective_from: str | None = None


settings = Settings()

GOOGLE_API_KEY = settings.google_api_key
OPENAI_API_KEY = settings.openai_api_key
API_KEY = settings.api_key
GEMINI_MODEL = settings.gemini_model
OPENAI_MODEL = settings.openai_model
