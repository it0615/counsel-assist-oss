from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field


ALLOWED_ENTITY_TYPES = {
    "상품명",
    "상품",
    "쇼핑몰명",
    "카드명",
    "은행명",
    "결제방법",
    "색상",
    "사이즈",
    "구성",
    "구성품",
    "환불방법",
}
MASKED_OR_NUMERIC = re.compile(
    r"^(?:\d+|x+|\*+|마스킹|없음|null|none|unknown)$", re.IGNORECASE
)


def normalize_entity_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).lower().strip()
    return re.sub(r"[\s\W_]+", "", normalized, flags=re.UNICODE)


class EntityMatch(BaseModel):
    canonical: str
    matched_alias: str
    entity_type: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class EntityCatalogEntry(BaseModel):
    canonical: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)


class EntityCatalogManifest(BaseModel):
    tenant_id: str
    knowledge_version: str
    catalog_hash: str
    entries: list[EntityCatalogEntry]


@dataclass(frozen=True)
class _Alias:
    normalized: str
    display: str
    canonical: str
    entity_type: str


class EntityCatalog:
    def __init__(self, manifest: EntityCatalogManifest) -> None:
        self.manifest = manifest
        aliases: dict[tuple[str, str], _Alias] = {}
        for entry in manifest.entries:
            if entry.entity_type not in ALLOWED_ENTITY_TYPES:
                continue
            canonical = entry.canonical.strip()
            for display in [canonical, *entry.aliases]:
                normalized = normalize_entity_text(display)
                if (
                    len(normalized) < 2
                    or len(normalized) > 80
                    or MASKED_OR_NUMERIC.fullmatch(normalized)
                ):
                    continue
                aliases[(normalized, canonical)] = _Alias(
                    normalized=normalized,
                    display=display,
                    canonical=canonical,
                    entity_type=entry.entity_type,
                )
        self._aliases = sorted(
            aliases.values(), key=lambda item: (-len(item.normalized), item.canonical)
        )

    def match(self, text: str) -> list[EntityMatch]:
        normalized_text = normalize_entity_text(text)
        occupied: list[tuple[int, int]] = []
        matches: list[EntityMatch] = []
        seen: set[tuple[str, str]] = set()
        for alias in self._aliases:
            start = normalized_text.find(alias.normalized)
            while start >= 0:
                end = start + len(alias.normalized)
                if not any(start < right and end > left for left, right in occupied):
                    key = (alias.canonical, alias.entity_type)
                    if key not in seen:
                        matches.append(
                            EntityMatch(
                                canonical=alias.canonical,
                                matched_alias=alias.display,
                                entity_type=alias.entity_type,
                                start=start,
                                end=end,
                            )
                        )
                        seen.add(key)
                        occupied.append((start, end))
                    break
                start = normalized_text.find(alias.normalized, start + 1)
        return sorted(matches, key=lambda item: (item.start, -(item.end - item.start)))


class EntityCatalogRegistry:
    def __init__(self, manifests: Iterable[EntityCatalogManifest] = ()) -> None:
        self._catalogs = {
            (manifest.tenant_id, manifest.knowledge_version): EntityCatalog(manifest)
            for manifest in manifests
        }

    @classmethod
    def from_path(cls, path: str | Path | None) -> "EntityCatalogRegistry":
        if not path:
            return cls()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        values = payload if isinstance(payload, list) else [payload]
        return cls(EntityCatalogManifest.model_validate(value) for value in values)

    def match(
        self, tenant_id: str, knowledge_version: str | None, text: str
    ) -> list[EntityMatch]:
        if not knowledge_version:
            return []
        catalog = self._catalogs.get((tenant_id, knowledge_version))
        return catalog.match(text) if catalog else []


def build_entity_catalog_manifest(
    tenant_id: str,
    knowledge_version: str,
    records: Iterable[dict[str, Any]],
) -> EntityCatalogManifest:
    values: dict[tuple[str, str], set[str]] = {}
    for record in records:
        entity_type = str(record.get("entity_type", "")).strip()
        canonical = str(record.get("canonical", "")).strip()
        if entity_type not in ALLOWED_ENTITY_TYPES:
            continue
        normalized = normalize_entity_text(canonical)
        if (
            len(normalized) < 2
            or len(normalized) > 80
            or MASKED_OR_NUMERIC.fullmatch(normalized)
        ):
            continue
        aliases = {
            str(value).strip()
            for value in record.get("aliases", [])
            if str(value).strip()
        }
        values.setdefault((entity_type, canonical), set()).update(aliases)
    entries = [
        EntityCatalogEntry(
            canonical=canonical,
            entity_type=entity_type,
            aliases=sorted(aliases),
        )
        for (entity_type, canonical), aliases in sorted(values.items())
    ]
    stable = json.dumps(
        [entry.model_dump(mode="json") for entry in entries],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return EntityCatalogManifest(
        tenant_id=tenant_id,
        knowledge_version=knowledge_version,
        catalog_hash=hashlib.sha256(stable.encode()).hexdigest(),
        entries=entries,
    )
