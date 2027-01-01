"""A refusal that says which kind it is.

`refused`: the command's own refusal table names it (`llm_npu.BLOCKED`,
`onnx_convert.REFUSED_FAMILIES`), each entry with its reason. `not_built`: the command has no
path for it. The predicate that decides says which; a caller that only shows the reason reads
`reason`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RefusalKind = Literal["refused", "not_built"]


@dataclass(frozen=True)
class Refusal:
    kind: RefusalKind
    reason: str
