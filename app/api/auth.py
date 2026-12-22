# app/api/auth.py
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from app.config.settings import settings
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.api.auth")

# In a full production app, this points to your login endpoint
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token", auto_error=False)

def get_current_tenant(token: str = Depends(oauth2_scheme)) -> str:
    """
    Dependency that extracts the tenant_id from the JWT token.
    For the prototype transition, if no token is provided, it safely falls back 
    to the DEMO-ORG so the Streamlit dashboard does not immediately break.
    """
    if not token:
        logger.debug("No JWT provided. Defaulting to DEMO-ORG for prototype compatibility.")
        return "DEMO-ORG"
        
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        tenant_id: str = payload.get("tenant_id")
        
        if tenant_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token payload missing tenant_id"
            )
        return tenant_id
        
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired")
    except jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Could not validate credentials")

def create_access_token(data: dict) -> str:
    """Utility to generate a signed JWT for a specific tenant."""
    to_encode = data.copy()
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt