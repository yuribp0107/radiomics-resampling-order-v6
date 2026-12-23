"""Privacy-preserving cohort-linkage artifacts and fail-closed approval checks."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


LINKAGE_ALGORITHM_VERSION = "HMAC_SHA256_EXACT_V1"
LINKAGE_TOOL_VERSION = "radiomics-codex-linkage/1"
MATCH_CATEGORIES = {"EXACT_MATCH", "PROBABLE_MATCH", "UNRESOLVED", "NON_MATCH"}
APPROVED_CONCLUSIONS = {"INDEPENDENT_VERIFIED", "DEDUPLICATED", "EXCLUDED_PRIMARY"}


class LinkageValidationError(RuntimeError):
    """Raised when linkage evidence is absent, unsafe, unresolved, or unapproved."""


def _valid_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def derive_linkage_token(
    subject_identifier: str,
    linkage_key: bytes,
    *,
    namespace: str = "radiomics-codex2-cross-cohort-linkage",
) -> str:
    """Derive a cross-cohort keyed token without retaining the direct identifier."""
    if not isinstance(linkage_key, bytes) or len(linkage_key) < 32:
        raise LinkageValidationError("La clave HMAC de linkage debe tener al menos 32 bytes.")
    identifier = str(subject_identifier).strip()
    if not identifier:
        raise LinkageValidationError("No se admiten identificadores directos vacíos para linkage.")
    message = f"{namespace}|{LINKAGE_ALGORITHM_VERSION}|{identifier}".encode("utf-8")
    return hmac.new(linkage_key, message, hashlib.sha256).hexdigest()


def build_exact_linkage_artifact(
    dataset_subjects: Mapping[str, Sequence[str]],
    input_hashes: Mapping[str, str],
    dataset_hashes: Mapping[str, str],
    *,
    cohort_family: str,
    key_id: str,
    linkage_key: bytes,
) -> Dict[str, Any]:
    """Build unapproved exact-match evidence containing no direct identifiers."""
    datasets = sorted(dataset_subjects)
    if len(datasets) < 2:
        raise LinkageValidationError("El linkage requiere al menos dos datasets.")
    if not cohort_family.strip() or not key_id.strip() or key_id.strip().upper() == "PENDING":
        raise LinkageValidationError("cohort_family y key_id deben estar definidos.")
    for label, hashes in (
        ("artefacto privado de IDs", input_hashes),
        ("artefacto científico", dataset_hashes),
    ):
        if set(hashes) != set(datasets) or any(
            not _valid_sha256(hashes[dataset]) for dataset in datasets
        ):
            raise LinkageValidationError(f"Cada dataset requiere el SHA-256 de su {label}.")

    token_datasets: Dict[str, List[str]] = {}
    input_artifacts: List[Dict[str, Any]] = []
    for dataset in datasets:
        identifiers = [str(value).strip() for value in dataset_subjects[dataset]]
        if not identifiers or any(not value for value in identifiers):
            raise LinkageValidationError(f"{dataset}: lista de identificadores vacía o incompleta.")
        tokens = [derive_linkage_token(value, linkage_key) for value in identifiers]
        if len(set(tokens)) != len(tokens):
            raise LinkageValidationError(f"{dataset}: identificadores duplicados en la entrada de linkage.")
        for token in tokens:
            token_datasets.setdefault(token, []).append(dataset)
        input_artifacts.append(
            {
                "dataset_id": dataset,
                "identifier_input_sha256": str(input_hashes[dataset]).lower(),
                "dataset_sha256": str(dataset_hashes[dataset]).lower(),
                "subject_count": len(tokens),
            }
        )

    matches: List[Dict[str, Any]] = []
    for token, present_in in sorted(token_datasets.items()):
        if len(present_in) > 1:
            for left_index, left_dataset in enumerate(present_in[:-1]):
                for right_dataset in present_in[left_index + 1 :]:
                    matches.append(
                        {
                            "left_dataset_id": left_dataset,
                            "left_subject_token": token,
                            "right_dataset_id": right_dataset,
                            "right_subject_token": token,
                            "category": "EXACT_MATCH",
                            "method": LINKAGE_ALGORITHM_VERSION,
                        }
                    )
    return {
        "schema_version": 1,
        "scope_type": "FAMILY",
        "cohort_family": cohort_family,
        "datasets": datasets,
        "linkage_algorithm_version": LINKAGE_ALGORITHM_VERSION,
        "tool_version": LINKAGE_TOOL_VERSION,
        "key_id": key_id,
        "key_sha256": hashlib.sha256(linkage_key).hexdigest(),
        "input_artifacts": input_artifacts,
        "matches": matches,
        "match_category_counts": {
            category: sum(match["category"] == category for match in matches)
            for category in sorted(MATCH_CATEGORIES)
        },
        "unmatched_subject_counts": {
            dataset: sum(
                len(present_in) == 1 and present_in[0] == dataset
                for present_in in token_datasets.values()
            )
            for dataset in datasets
        },
        "independence_conclusion": "UNRESOLVED",
        "related_dataset_rule_applied": "PENDING",
        "approval": {
            "status": "PENDING",
            "authority_role": "PENDING",
            "record_reference": "PENDING",
        },
    }


def _contains_forbidden_identifier_field(value: Any) -> bool:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = str(key).lower()
            if normalized in {"subject_id", "patient_id", "direct_identifier", "raw_identifier"}:
                return True
            if _contains_forbidden_identifier_field(nested):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_identifier_field(item) for item in value)
    return False


def validate_linkage_payload(
    payload: Mapping[str, Any],
    *,
    expected_family: str,
    expected_datasets: Sequence[str],
    require_approved: bool = True,
) -> List[str]:
    """Return semantic linkage errors, including category/conclusion contradictions."""
    issues: List[str] = []
    if payload.get("schema_version") != 1:
        issues.append("schema_version de linkage debe ser 1")
    if payload.get("scope_type") not in {"PAIRWISE", "FAMILY"}:
        issues.append("scope_type de linkage no es válido")
    if payload.get("cohort_family") != expected_family:
        issues.append("cohort_family de linkage contradice el manifiesto")
    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or sorted(map(str, datasets)) != sorted(map(str, expected_datasets)):
        issues.append("datasets de linkage no coinciden con la familia del manifiesto")
    if payload.get("linkage_algorithm_version") != LINKAGE_ALGORITHM_VERSION:
        issues.append("linkage_algorithm_version no está soportado")
    if payload.get("tool_version") != LINKAGE_TOOL_VERSION:
        issues.append("tool_version de linkage no está soportado")
    if not isinstance(payload.get("key_id"), str) or payload.get("key_id", "").upper() == "PENDING":
        issues.append("key_id de linkage ausente o pendiente")
    if not _valid_sha256(payload.get("key_sha256")):
        issues.append("key_sha256 de linkage ausente o malformado")
    if _contains_forbidden_identifier_field(payload):
        issues.append("el artefacto de linkage contiene un campo de identificador directo prohibido")

    input_artifacts = payload.get("input_artifacts")
    if not isinstance(input_artifacts, list) or not input_artifacts:
        issues.append("input_artifacts de linkage está vacío")
    else:
        input_datasets = []
        for artifact in input_artifacts:
            if not isinstance(artifact, dict):
                issues.append("input_artifacts contiene una entrada inválida")
                continue
            input_datasets.append(str(artifact.get("dataset_id", "")))
            if not _valid_sha256(artifact.get("identifier_input_sha256")):
                issues.append(f"{artifact.get('dataset_id')}: hash de IDs de linkage inválido")
            if not _valid_sha256(artifact.get("dataset_sha256")):
                issues.append(f"{artifact.get('dataset_id')}: hash de dataset de linkage inválido")
            count = artifact.get("subject_count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                issues.append(f"{artifact.get('dataset_id')}: subject_count de linkage inválido")
        if sorted(input_datasets) != sorted(map(str, expected_datasets)):
            issues.append("input_artifacts no cubre exactamente los datasets de linkage")

    unmatched = payload.get("unmatched_subject_counts")
    if not isinstance(unmatched, dict) or sorted(map(str, unmatched)) != sorted(map(str, expected_datasets)):
        issues.append("unmatched_subject_counts no cubre exactamente los datasets")
    elif any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in unmatched.values()
    ):
        issues.append("unmatched_subject_counts contiene conteos inválidos")

    matches = payload.get("matches")
    observed_categories = set()
    expected_counts = {category: 0 for category in MATCH_CATEGORIES}
    matches_is_list = isinstance(matches, list)
    if not matches_is_list:
        issues.append("matches de linkage debe ser una lista")
        matches = []
    for index, match in enumerate(matches):
        if not isinstance(match, dict):
            issues.append(f"match {index} no es un objeto")
            continue
        category = match.get("category")
        if category not in MATCH_CATEGORIES:
            issues.append(f"match {index} tiene category inválida")
        else:
            observed_categories.add(category)
            expected_counts[category] += 1
        for field in ("left_subject_token", "right_subject_token"):
            if not _valid_sha256(match.get(field)):
                issues.append(f"match {index}: {field} no es un token válido")
        if match.get("method") != LINKAGE_ALGORITHM_VERSION and category == "EXACT_MATCH":
            issues.append(f"match {index}: método exacto no coincide con la versión")

    counts_map = payload.get("match_category_counts")
    if not isinstance(counts_map, dict) or set(counts_map) != MATCH_CATEGORIES:
        issues.append("match_category_counts no cubre exactamente MATCH_CATEGORIES")
    elif any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in counts_map.values()
    ):
        issues.append("match_category_counts contiene conteos inválidos")
    elif matches_is_list and counts_map != expected_counts:
        issues.append(
            f"match_category_counts ({counts_map}) contradice matches ({expected_counts})"
        )

    conclusion = payload.get("independence_conclusion")
    approval = payload.get("approval")
    if require_approved:
        if conclusion not in APPROVED_CONCLUSIONS:
            issues.append("independence_conclusion no está resuelta")
        if not isinstance(approval, dict) or approval.get("status") != "APPROVED":
            issues.append("el resultado de linkage no está aprobado")
        else:
            for field in ("authority_role", "record_reference"):
                value = approval.get(field)
                if not isinstance(value, str) or not value.strip() or value.upper() == "PENDING":
                    issues.append(f"approval.{field} de linkage está ausente")
    if conclusion == "INDEPENDENT_VERIFIED" and observed_categories.intersection(
        {"EXACT_MATCH", "PROBABLE_MATCH", "UNRESOLVED"}
    ):
        issues.append("INDEPENDENT_VERIFIED contradice matches exactos/probables/no resueltos")
    if "UNRESOLVED" in observed_categories:
        issues.append("el linkage contiene matches UNRESOLVED")
    if payload.get("related_dataset_rule_applied") in {None, "", "PENDING"}:
        issues.append("related_dataset_rule_applied está pendiente")
    return sorted(set(issues))


def validate_linkage_artifact(
    path: Path,
    *,
    expected_family: str,
    expected_datasets: Sequence[str],
    require_approved: bool = True,
) -> List[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LinkageValidationError(f"Artefacto de linkage ilegible: {path}") from exc
    if not isinstance(payload, dict):
        raise LinkageValidationError(f"Artefacto de linkage no es un objeto JSON: {path}")
    return validate_linkage_payload(
        payload,
        expected_family=expected_family,
        expected_datasets=expected_datasets,
        require_approved=require_approved,
    )
