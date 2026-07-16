"""
Audit logging for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  Every decision cycle produces a complete AuditRecord written as a
  JSON-lines entry. This provides:
    1. Full traceability — every decision can be reviewed
    2. Explainability — human-readable rationale for every action
    3. Certification evidence — immutable log of system behavior

FAILURE MODE:
  If logging fails, the system should trigger RTH. A drone that
  cannot log its decisions cannot be certified.
"""

from __future__ import annotations

import json
import os
import sys
from typing import List, Optional

from .models import (
    AuditRecord,
    serialize_record,
    ActionType,
    IntentType,
)
from . import config


class AuditLogger:
    """
    Append-only audit logger that writes AuditRecords as JSON-lines.
    
    Thread-safety: Not thread-safe. In a multi-threaded system,
    wrap calls in a lock.
    """

    def __init__(self, log_path: Optional[str] = None):
        self.log_path = log_path or config.AUDIT_LOG_PATH
        self._records: List[AuditRecord] = []
        self._log_healthy = True

        # Ensure the log directory exists
        log_dir = os.path.dirname(os.path.abspath(self.log_path))
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        # Truncate log file on init (new session = new log)
        try:
            with open(self.log_path, "w") as f:
                f.write("")  # Empty file
        except OSError as e:
            self._log_healthy = False
            print(
                f"[AUDIT CRITICAL] Cannot initialize log file: {e}",
                file=sys.stderr,
            )

    @property
    def is_healthy(self) -> bool:
        """Returns False if logging has failed. Safety shield should check this."""
        return self._log_healthy

    def mark_unhealthy(self, reason: str) -> None:
        """Mark the audit/actuation chain unhealthy for the safety shield."""
        self._log_healthy = False
        print(f"[AUDIT CRITICAL] {reason}", file=sys.stderr)

    def log(self, record: AuditRecord) -> bool:
        """
        Write an AuditRecord to the log file.
        
        Returns True on success, False on failure.
        On failure, sets is_healthy to False.
        """
        self._records.append(record)

        try:
            serialized = serialize_record(record)
            with open(self.log_path, "a") as f:
                f.write(serialized + "\n")
            return True
        except (OSError, TypeError, ValueError) as e:
            self._log_healthy = False
            print(
                f"[AUDIT CRITICAL] Failed to write audit record "
                f"(tick={record.tick}): {e}",
                file=sys.stderr,
            )
            return False

    def get_records(self) -> List[AuditRecord]:
        """Return all in-memory audit records (for testing/review)."""
        return list(self._records)

    def get_record_count(self) -> int:
        """Return the number of records logged."""
        return len(self._records)

    @staticmethod
    def explain(record: AuditRecord) -> str:
        """
        Generate a human-readable explanation of a single decision cycle.
        
        This is the primary interface for post-flight review. Every
        decision should be fully explainable from the AuditRecord.
        """
        lines = []
        lines.append(f"═══ Tick {record.tick} | t={record.timestamp:.2f}s ═══")

        # Drone state summary
        ds = record.world_state.drone_state
        lines.append(
            f"  Drone: pos=({ds.position.x:.1f}, {ds.position.y:.1f}, "
            f"{ds.position.z:.1f}) alt={ds.altitude:.1f}m "
            f"bat={ds.battery:.1f}% fence={ds.geofence_status.value}"
        )

        # Environment summary
        env = record.world_state.environment
        lines.append(
            f"  Env: vis={env.visibility:.2f} wind={env.wind_speed:.1f}m/s "
            f"gps={env.gps_health:.2f}"
        )

        # Objects detected
        n_objects = len(record.world_state.objects)
        lines.append(f"  Objects detected: {n_objects}")
        for obj in record.world_state.objects:
            lines.append(
                f"    [{obj.id}] type={obj.type} conf={obj.confidence:.2f} "
                f"pos=({obj.position.x:.1f}, {obj.position.y:.1f}, "
                f"{obj.position.z:.1f})"
            )

        # LLM intent
        if record.proposed_intent:
            intent = record.proposed_intent
            lines.append(
                f"  LLM Intent: {intent.intent_type.value} "
                f"target={intent.target_id} "
                f"conf={intent.confidence:.2f} "
                f"horizon={intent.time_horizon:.1f}s"
            )
        else:
            lines.append("  LLM Intent: NONE (no proposal)")

        # Safety verdict
        if record.safety_verdict:
            v = record.safety_verdict
            status = "ALLOWED" if v.allowed else "REJECTED"
            lines.append(f"  Verifier: {status}")
            if v.violations:
                for violation in v.violations:
                    lines.append(f"    ✗ {violation}")
            if v.rationale:
                lines.append(f"    Rationale: {v.rationale}")

        # Safety shield
        if record.shield_override:
            lines.append(f"  Shield Override: {record.shield_override}")
        else:
            lines.append("  Shield: No override")

        # Final command
        cmd = record.final_command
        lines.append(
            f"  Final Command: {cmd.action_type.name}"
        )
        if cmd.target_position:
            lines.append(
                f"    Target: ({cmd.target_position.x:.1f}, "
                f"{cmd.target_position.y:.1f}, "
                f"{cmd.target_position.z:.1f})"
            )
        if cmd.rationale:
            lines.append(f"    Reason: {cmd.rationale}")

        # Rationale chain
        if record.rationale_chain:
            lines.append("  Decision Chain:")
            for i, reason in enumerate(record.rationale_chain, 1):
                lines.append(f"    {i}. {reason}")

        return "\n".join(lines)

    def dump_log(self, last_n: Optional[int] = None) -> str:
        """
        Pretty-print the audit trail.
        
        Args:
            last_n: If specified, only show the last N records.
        
        Returns:
            Human-readable string of the full (or partial) audit trail.
        """
        records = self._records
        if last_n is not None:
            records = records[-last_n:]

        if not records:
            return "[AUDIT] No records to display."

        sections = []
        for record in records:
            sections.append(self.explain(record))

        header = (
            f"╔══ AUDIT TRAIL ══ "
            f"{len(records)} records "
            f"(ticks {records[0].tick}–{records[-1].tick}) ══╗"
        )
        return header + "\n\n" + "\n\n".join(sections) + "\n"

    def print_log(self, last_n: Optional[int] = None) -> None:
        """Print the audit trail to stdout."""
        print(self.dump_log(last_n))
