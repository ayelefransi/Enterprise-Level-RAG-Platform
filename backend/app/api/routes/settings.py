"""Settings API route — provider management and pipeline config."""

import logging
from typing import Dict, List
from fastapi import APIRouter

from app.providers.router import llm_router
from app.config import pipeline_config, settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("/providers")
async def get_providers():
    """Get all provider statuses."""
    return llm_router.get_status()


@router.post("/providers/{provider_name}/key")
async def update_provider_key(provider_name: str, body: dict):
    """Update a provider's API key."""
    key = body.get("key", "")
    llm_router.update_api_key(provider_name, key)
    return {"updated": True, "provider": provider_name}


@router.post("/providers/{provider_name}/test")
async def test_provider(provider_name: str):
    """Test a provider's connection."""
    if provider_name not in llm_router.providers:
        return {"success": False, "error": "Unknown provider"}

    provider = llm_router.providers[provider_name]
    if not provider.is_available:
        return {"success": False, "error": "No API key configured"}

    success = await provider.test_connection()
    return {"success": success, "provider": provider_name, "model": provider.get_model_name()}


@router.post("/providers/priority")
async def update_priority(body: dict):
    """Update provider priority order."""
    priority = body.get("priority", [])
    llm_router.set_priority(priority)
    return {"updated": True, "priority": llm_router.priority}


@router.get("/pipeline")
async def get_pipeline_config():
    """Get current pipeline configuration."""
    return pipeline_config.model_dump()


@router.post("/pipeline")
async def update_pipeline_config(body: dict):
    """Update pipeline configuration (toggle stages on/off)."""
    for key, value in body.items():
        if hasattr(pipeline_config, key):
            setattr(pipeline_config, key, value)
    return pipeline_config.model_dump()
