"""Tracing and logging for LLM calls."""

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class TraceProvider(ABC):
    """Abstract base class for tracing LLM interactions."""

    @abstractmethod
    def log_request(
        self,
        model: str,
        messages: list[Dict[str, Any]],
        parameters: Dict[str, Any],
    ) -> str:
        """
        Log an LLM request.

        Args:
            model: Model name
            messages: List of messages
            parameters: Additional parameters

        Returns:
            Trace ID for this request
        """
        pass

    @abstractmethod
    def log_response(
        self,
        trace_id: str,
        response: str,
        metadata: Dict[str, Any],
    ) -> None:
        """
        Log an LLM response.

        Args:
            trace_id: ID from log_request
            response: The LLM response text
            metadata: Additional metadata (tokens, latency, etc.)
        """
        pass

    @abstractmethod
    def log_error(
        self,
        trace_id: str,
        error: Exception,
    ) -> None:
        """
        Log an error during LLM call.

        Args:
            trace_id: ID from log_request
            error: The exception that occurred
        """
        pass


class ConsoleTraceProvider(TraceProvider):
    """Simple console-based trace provider."""

    def __init__(self) -> None:
        self.logger = logging.getLogger("codewalk.llm")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def log_request(
        self,
        model: str,
        messages: list[Dict[str, Any]],
        parameters: Dict[str, Any],
    ) -> str:
        """Log request to console."""
        trace_id = f"trace_{datetime.now().timestamp()}"
        self.logger.info(f"[{trace_id}] Request to {model}")
        self.logger.debug(f"Messages: {len(messages)} messages")
        return trace_id

    def log_response(
        self,
        trace_id: str,
        response: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Log response to console."""
        tokens = metadata.get("tokens", {})
        latency = metadata.get("latency_ms", 0)
        self.logger.info(
            f"[{trace_id}] Response received "
            f"(tokens: {tokens.get('total', 'N/A')}, latency: {latency:.0f}ms)"
        )

    def log_error(
        self,
        trace_id: str,
        error: Exception,
    ) -> None:
        """Log error to console."""
        self.logger.error(f"[{trace_id}] Error: {str(error)}")


class FileTraceProvider(TraceProvider):
    """File-based trace provider that logs to JSON files."""

    def __init__(self, log_dir: str = "./logs/llm") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("codewalk.llm.file")

    def log_request(
        self,
        model: str,
        messages: list[Dict[str, Any]],
        parameters: Dict[str, Any],
    ) -> str:
        """Log request to file."""
        trace_id = f"trace_{datetime.now().timestamp()}"
        log_file = self.log_dir / f"{trace_id}.json"

        log_data = {
            "trace_id": trace_id,
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "messages": messages,
            "parameters": parameters,
        }

        with open(log_file, "w") as f:
            json.dump(log_data, f, indent=2)

        return trace_id

    def log_response(
        self,
        trace_id: str,
        response: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Log response to file."""
        log_file = self.log_dir / f"{trace_id}.json"

        if log_file.exists():
            with open(log_file, "r") as f:
                log_data = json.load(f)
        else:
            log_data = {"trace_id": trace_id}

        log_data["response"] = response
        log_data["metadata"] = metadata
        log_data["completed_at"] = datetime.now().isoformat()

        with open(log_file, "w") as f:
            json.dump(log_data, f, indent=2)

    def log_error(
        self,
        trace_id: str,
        error: Exception,
    ) -> None:
        """Log error to file."""
        log_file = self.log_dir / f"{trace_id}.json"

        if log_file.exists():
            with open(log_file, "r") as f:
                log_data = json.load(f)
        else:
            log_data = {"trace_id": trace_id}

        log_data["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "timestamp": datetime.now().isoformat(),
        }

        with open(log_file, "w") as f:
            json.dump(log_data, f, indent=2)


class NoOpTraceProvider(TraceProvider):
    """No-op trace provider that doesn't log anything."""

    def log_request(
        self,
        model: str,
        messages: list[Dict[str, Any]],
        parameters: Dict[str, Any],
    ) -> str:
        """No-op."""
        return f"trace_{datetime.now().timestamp()}"

    def log_response(
        self,
        trace_id: str,
        response: str,
        metadata: Dict[str, Any],
    ) -> None:
        """No-op."""
        pass

    def log_error(
        self,
        trace_id: str,
        error: Exception,
    ) -> None:
        """No-op."""
        pass
