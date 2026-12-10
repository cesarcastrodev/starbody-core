"""
Persistent Monotonic Anti-Replay Sequence Guard (`starbody.replay_state.v1`).

Provides `MonotonicSequenceGuard` for enforcing strictly increasing non-negative integer
sequence numbers across reboot boundaries via atomic JSON persistence (`os.fsync` + `os.replace`).
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional, Union

from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    strict_json_bytes,
    strict_json_loads,
)


def _parse_strict_sequence(value: Any, *, field_name: str = "sequence_num") -> int:
    """Strictly parses a non-negative integer sequence, rejecting booleans, floats, and float strings."""
    if isinstance(value, bool) or isinstance(value, float):
        raise StarbodyPolicyError(f"Invalid {field_name}: expected integer >= 0, got {value!r}.")
    if isinstance(value, int):
        if value < 0:
            raise StarbodyPolicyError(f"Invalid {field_name}: expected integer >= 0, got {value!r}.")
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s or not s.isascii() or not s.isdigit():
            raise StarbodyPolicyError(f"Invalid {field_name}: expected integer >= 0, got {value!r}.")
        return int(s)
    raise StarbodyPolicyError(f"Invalid {field_name}: expected integer >= 0, got {value!r}.")


class MonotonicSequenceGuard:
    """
    Fail-closed monotonic counter per scope identifier with optional atomic disk persistence.
    """

    STATE_FORMAT = "starbody.replay_state.v1"

    def __init__(
        self,
        initial_sequence: int = 0,
        state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.initial_sequence = _parse_strict_sequence(initial_sequence, field_name="initial_sequence")
        self.state_path = Path(state_path) if state_path is not None else None
        self._seq_by_scope: Dict[str, int] = {}
        if self.state_path is not None and self.state_path.exists():
            self._load()

    def _load(self) -> None:
        assert self.state_path is not None
        try:
            raw_bytes = self.state_path.read_bytes()
            data = strict_json_loads(raw_bytes)
        except (OSError, StarbodyIntegrityError, ValueError, TypeError) as exc:
            raise StarbodyIntegrityError(f"Corrupt replay guard state file '{self.state_path}': {exc}") from exc

        if not isinstance(data, dict) or data.get("format") != self.STATE_FORMAT:
            raise StarbodyIntegrityError(f"Invalid replay guard state format in '{self.state_path}'.")
        seqs = data.get("sequences")
        if not isinstance(seqs, dict):
            raise StarbodyIntegrityError(f"Replay guard state missing 'sequences' object in '{self.state_path}'.")

        parsed: Dict[str, int] = {}
        for k, v in seqs.items():
            if not isinstance(k, str) or not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise StarbodyIntegrityError(
                    f"Invalid sequence entry ({k!r}: {v!r}) in replay guard state '{self.state_path}'."
                )
            parsed[k] = int(v)
        self._seq_by_scope = parsed

    def _save_atomic(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.STATE_FORMAT,
            "initial_sequence": self.initial_sequence,
            "sequences": dict(sorted(self._seq_by_scope.items())),
        }
        raw = strict_json_bytes(payload)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.state_path.parent,
                prefix=f".{self.state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.state_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def last_sequence_for(self, scope_id: str) -> int:
        """Returns the last committed sequence number for `scope_id` (or `initial_sequence`)."""
        return self._seq_by_scope.get(str(scope_id), self.initial_sequence)

    def check(self, scope_id: str, sequence_num: Any) -> int:
        """Validates `sequence_num` is strictly greater than `last_sequence_for(scope_id)` without mutating state."""
        seq = _parse_strict_sequence(sequence_num)
        prev = self.last_sequence_for(scope_id)
        if seq <= prev:
            raise StarbodyPolicyError(
                f"Anti-replay violation for '{scope_id}': sequence_num={seq} <= last_accepted_seq={prev}."
            )
        return seq

    def commit(self, scope_id: str, sequence_num: Any) -> int:
        """Validates and durably records `sequence_num` as the new monotonic watermark for `scope_id`."""
        seq = self.check(scope_id, sequence_num)
        key = str(scope_id)
        had_prev = key in self._seq_by_scope
        prev_val = self._seq_by_scope.get(key)
        self._seq_by_scope[key] = seq
        try:
            self._save_atomic()
        except Exception:
            if had_prev and prev_val is not None:
                self._seq_by_scope[key] = prev_val
            else:
                self._seq_by_scope.pop(key, None)
            raise
        return seq


__all__ = [
    "MonotonicSequenceGuard",
]
