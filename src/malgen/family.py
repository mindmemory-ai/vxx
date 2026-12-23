from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class FamilyResult:
    family: Optional[str] = None
    subtype: Optional[str] = None


def parse_family(signature: str) -> FamilyResult:
    s = re.sub(r"-\d+$", "", signature)
    parts = s.split(".")
    if len(parts) >= 2:
        family = parts[0] + "." + parts[1]
        subtype = ".".join(parts[2:]) or None
    else:
        family = parts[0] or None
        subtype = None
    return FamilyResult(family=family, subtype=subtype)
