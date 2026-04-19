"""
tools/mcp_drive.py – Part G: Google Drive MCP Server

Implements the Google Drive MCP server integration.
Used to upload final itineraries to the traveler's Google Drive
and to pull travel documents (PDFs, Google Docs) from Drive as
additional knowledge sources for the RAG pipeline.

MCP Server: @modelcontextprotocol/server-gdrive
Purpose:
  - export_itinerary_to_drive: share itinerary with collaborators
  - list_drive_travel_docs: discover user-stored travel docs for RAG ingestion

In production this connects to the running gdrive MCP server via stdio.
The class interface matches the MCP tool signatures so the swap is trivial.
"""

from typing import Optional
import json


class GoogleDriveMCP:
    """
    Interface to the Google Drive MCP server.

    The actual server handles OAuth, Drive API calls, and file management.
    This class acts as the agent-facing adapter that formats requests
    into the MCP JSON-RPC structure and parses responses.

    Authentication: The gdrive MCP server manages OAuth 2.0 credentials
    stored in ~/.config/mcp-gdrive/credentials.json after first-time auth.
    """

    def __init__(self, drive_folder_id: Optional[str] = None):
        """
        Args:
            drive_folder_id: Google Drive folder ID where itineraries are stored.
                             Defaults to the root "My Drive" if None.
        """
        self.folder_id = drive_folder_id
        self._connected = False
        print("[GoogleDriveMCP] Initialized. Call connect() before using Drive tools.")

    def connect(self) -> bool:
        """
        Establish connection to the MCP server.
        In production: spawns or connects to the gdrive MCP process.
        Returns True if the connection succeeds.
        """
        # Production implementation:
        # self._client = mcp.StdioClient(["npx", "@modelcontextprotocol/server-gdrive"])
        # await self._client.initialize()
        print("[GoogleDriveMCP] Connected to Google Drive MCP server (simulated).")
        self._connected = True
        return True

    def upload_itinerary(self, trip_name: str, itinerary: dict) -> dict:
        """
        Upload a trip itinerary as a Google Doc to Drive.

        MCP tool called: gdrive_create_file
        Args:
            trip_name:  Used as the Google Doc title
            itinerary:  Full itinerary dict from BookingAgent

        Returns:
            {"success": bool, "file_id": str, "url": str}
        """
        if not self._connected:
            return {"success": False, "error": "Not connected to Drive MCP server."}

        # Build the document content as plain text
        content_lines = [
            f"TravelMind Itinerary: {trip_name}",
            "=" * 50,
            "",
        ]
        for key, value in itinerary.items():
            if isinstance(value, list):
                content_lines.append(f"\n{key.upper()}:")
                for item in value:
                    content_lines.append(f"  - {item}")
            elif isinstance(value, dict):
                content_lines.append(f"\n{key.upper()}:")
                for k, v in value.items():
                    content_lines.append(f"  {k}: {v}")
            else:
                content_lines.append(f"{key}: {value}")

        # MCP call simulation (production would be an async JSON-RPC call):
        # response = await self._client.call_tool("gdrive_create_file", {
        #     "name": trip_name,
        #     "content": "\n".join(content_lines),
        #     "mimeType": "application/vnd.google-apps.document",
        #     "parents": [self.folder_id] if self.folder_id else [],
        # })

        simulated_file_id = f"drive_file_{hash(trip_name) % 10**9:09d}"
        simulated_url = f"https://docs.google.com/document/d/{simulated_file_id}/edit"

        print(f"[GoogleDriveMCP] Itinerary '{trip_name}' uploaded to Drive.")
        return {
            "success": True,
            "file_id": simulated_file_id,
            "url": simulated_url,
            "title": trip_name,
        }

    def list_travel_documents(self, query: str = "travel") -> list:
        """
        Search the user's Google Drive for travel-related documents.
        Results are returned as a list for the RAG pipeline to ingest.

        MCP tool called: gdrive_search_files
        Args:
            query: Search term to filter documents

        Returns:
            List of {"file_id", "name", "mime_type", "modified_at"} dicts.
        """
        if not self._connected:
            return []

        # Production implementation:
        # response = await self._client.call_tool("gdrive_search_files", {
        #     "query": f"fullText contains '{query}'",
        #     "fields": "files(id,name,mimeType,modifiedTime)",
        # })
        # return response["files"]

        # Simulated response showing what the tool would return
        simulated_docs = [
            {
                "file_id": "abc123",
                "name": "Thailand Trip Notes 2024.docx",
                "mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "modified_at": "2024-11-15T10:23:00Z",
            },
            {
                "file_id": "def456",
                "name": "Japan Rail Pass Research.pdf",
                "mime_type": "application/pdf",
                "modified_at": "2024-12-01T09:00:00Z",
            },
        ]

        print(f"[GoogleDriveMCP] Found {len(simulated_docs)} document(s) matching '{query}'.")
        return simulated_docs

    def download_document(self, file_id: str) -> Optional[str]:
        """
        Download a Drive document's text content for RAG ingestion.

        MCP tool called: gdrive_get_file_content
        Returns: Plain text string, or None on failure.
        """
        if not self._connected:
            return None

        # Production:
        # response = await self._client.call_tool("gdrive_get_file_content", {"fileId": file_id})
        # return response["content"]

        print(f"[GoogleDriveMCP] Downloaded content for file ID: {file_id} (simulated).")
        return f"[Content of Drive document {file_id} would appear here after download.]"
