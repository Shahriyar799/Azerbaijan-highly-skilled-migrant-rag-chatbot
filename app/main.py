from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def home():
    return {"message": "Welcome to MigrationAI!"}

@app.get("/health")
async def health():
    return {"status": "healthy"}