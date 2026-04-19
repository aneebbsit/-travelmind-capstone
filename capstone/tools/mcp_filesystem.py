"""
tools/mcp_filesystem.py – Part G: Filesystem MCP Server

Implements the Filesystem MCP server integration.
Used to persist and load trip itineraries as JSON files on disk.

MCP Server: @modelcontextprotocol/server-filesystem
Purpose: Save final itineraries so users can revisit them later,
         load past itineraries for modification, and list saved trips.

In a production deployment this would connect over stdio or SSE
to the running MCP server process. Here we implement the file
operations directly (same semantics) using standard Python I/O.
"""

import json
import os
from datetime import datetime
from typing import Optional
from config import ITINERARIES_DIR


class FilesystemMCP:
    """
    Simulates the Filesystem MCP server tool calls:
      - write_file   → save_itinerary
      - read_file    → load_itinerary
      - list_files   → list_itineraries
      - delete_file  → delete_itinerary

    Each method mirrors the JSON-RPC tool interface that the actual
    MCP server exposes, making it straightforward to swap this class
    for a real mcp client later.
    """

    def __init__(self):
        os.makedirs(ITINERARIES_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # MCP tool: write_file
    # ------------------------------------------------------------------
    def save_itinerary(self, trip_name: str, itinerary: dict) -> dict:
        """
        Persist a complete itinerary to disk as a JSON file.

        Args:
            trip_name:  Human-readable name, e.g. "Paris_2025"
            itinerary:  Dict produced by BookingAgent

        Returns:
            {"success": True, "path": str} or {"success": False, "error": str}
        """
        safe_name = trip_name.replace(" ", "_").replace("/", "-")
        filename = f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(ITINERARIES_DIR, filename)

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(
                    {"trip_name": trip_name, "saved_at": datetime.now().isoformat(), **itinerary},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"[FilesystemMCP] Itinerary saved: {filename}")
            return {"success": True, "path": filepath, "filename": filename}
        except OSError as e:
            return {"success": False, "error": str(e)}

    # ------------------------------------------------------------------
    # MCP tool: read_file
    # ------------------------------------------------------------------
    def load_itinerary(self, filename: str) -> dict:
        """
        Load a previously saved itinerary from disk.

        Args:
            filename: The exact filename returned by save_itinerary or list_itineraries.

        Returns:
            The itinerary dict, or {"error": str} if not found.
        """
        filepath = os.path.join(ITINERARIES_DIR, filename)

        if not os.path.exists(filepath):
            return {"error": f"Itinerary '{filename}' not found."}

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"[FilesystemMCP] Loaded itinerary: {filename}")
            return data
        except (OSError, json.JSONDecodeError) as e:
            return {"error": f"Failed to load itinerary: {e}"}

    # ------------------------------------------------------------------
    # MCP tool: list_files
    # ------------------------------------------------------------------
    def list_itineraries(self) -> list:
        """
        List all saved itinerary files in the itineraries directory.

        Returns:
            List of dicts: [{"filename": str, "saved_at": str, "trip_name": str}, ...]
        """
        files = []
        for fname in sorted(os.listdir(ITINERARIES_DIR)):
            if fname.endswith(".json"):
                filepath = os.path.join(ITINERARIES_DIR, fname)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    files.append({
                        "filename": fname,
                        "trip_name": meta.get("trip_name", "Unknown"),
                        "saved_at": meta.get("saved_at", "Unknown"),
                    })
                except Exception:
                    files.append({"filename": fname, "trip_name": "Unknown", "saved_at": "Unknown"})

        return files

    # ------------------------------------------------------------------
    # MCP tool: delete_file
    # ------------------------------------------------------------------
    def delete_itinerary(self, filename: str) -> dict:
        """Delete a saved itinerary file."""
        filepath = os.path.join(ITINERARIES_DIR, filename)
        if not os.path.exists(filepath):
            return {"success": False, "error": f"'{filename}' not found."}
        os.remove(filepath)
        return {"success": True, "deleted": filename}
