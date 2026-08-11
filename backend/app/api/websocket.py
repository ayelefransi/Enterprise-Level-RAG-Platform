"""WebSocket endpoint for real-time pipeline trace streaming."""

import logging
import json
from typing import Set

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

# Connected WebSocket clients
_connections: Set[WebSocket] = set()


async def websocket_endpoint(websocket: WebSocket):
    """Handle WebSocket connections for real-time trace updates."""
    await websocket.accept()
    _connections.add(websocket)
    logger.info(f"WebSocket connected. Active connections: {len(_connections)}")

    try:
        while True:
            # Keep connection alive, receive any client messages
            data = await websocket.receive_text()
            # Client can send ping/pong or config updates
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        _connections.discard(websocket)
        logger.info(f"WebSocket disconnected. Active connections: {len(_connections)}")
    except Exception as e:
        _connections.discard(websocket)
        logger.error(f"WebSocket error: {e}")


async def broadcast_trace_event(stage_name: str, trace_data: dict):
    """Broadcast a pipeline trace event to all connected clients."""
    message = json.dumps({
        "type": "trace_event",
        "stage": stage_name,
        "data": trace_data,
    }, default=str)

    disconnected = set()
    for ws in _connections:
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.add(ws)

    _connections.difference_update(disconnected)


async def broadcast_ingestion_event(doc_id: str, stage: str, data: dict):
    """Broadcast document ingestion progress."""
    message = json.dumps({
        "type": "ingestion_event",
        "doc_id": doc_id,
        "stage": stage,
        "data": data,
    }, default=str)

    disconnected = set()
    for ws in _connections:
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.add(ws)

    _connections.difference_update(disconnected)
