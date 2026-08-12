from fastapi import Header
from fastapi import HTTPException
from fastapi import status

from app.config.settings import API_KEY


async def api_key_auth(

    x_api_key: str | None = Header(
        default=None,
    ),

):

    if x_api_key is None:

        raise HTTPException(

            status_code=status.HTTP_401_UNAUTHORIZED,

            detail="Missing API Key.",

        )

    if x_api_key != API_KEY:

        raise HTTPException(

            status_code=status.HTTP_401_UNAUTHORIZED,

            detail="Invalid API Key.",

        )