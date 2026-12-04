from dataclasses import asdict
from typing import Any

from ..domain.merge_requests import DiffRefs
from ..domain.reviews import DiffPosition


def encode_position(position: DiffPosition) -> dict[str, str | int]:
    # Existing publication plans store positions in the GitLab API format.
    return {
        "position_type": "text",
        **asdict(position.refs),
        "old_path": position.old_path,
        "new_path": position.new_path,
        f"{position.side}_line": position.line,
    }


def decode_position(data: dict[str, Any]) -> DiffPosition:
    refs = DiffRefs(data["base_sha"], data["start_sha"], data["head_sha"])
    side = "new" if "new_line" in data else "old"
    return DiffPosition(refs, data["old_path"], data["new_path"], side, data[f"{side}_line"])
