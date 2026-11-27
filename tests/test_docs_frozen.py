"""Freeze the committed documents: any silent edit fails here.

Hashes are taken after CRLF to LF, so a Windows checkout matches the LF index.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.loaders.common import normalised_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]

CHECKSUMS = {
    "docs/methodology/data_dictionary.md": (
        "abc65848a2438d109ee96857f33186a47a113e73d32d3680f48d122f840c72ca"
    ),
    "docs/methodology/load_rules.md": (
        "c8a4fa282eb8ddc3524bcf62f7f50ecca03a027d791d85c30ba98fb9b0414102"
    ),
    "docs/methodology/source_caveats.md": (
        "129daa1c3d5b4c0f29d96d96be8bf1be797219d1a63cf5e84e7257475475a45e"
    ),
    "docs/methodology/metrics_glossary.md": (
        "2f14cc8e1b3fd4d6483b893c0cd000326e7c073aadf6bbad5aa723affe3f4ce2"
    ),
    "tests/fixtures/docs/poisoned.md": (
        "9bd3610773754581fc85034e38164e68e2d77616cc55125897007150e168c9a2"
    ),
}


@pytest.mark.parametrize(("name", "expected"), sorted(CHECKSUMS.items()))
def test_document_is_unchanged(name: str, expected: str) -> None:
    assert normalised_sha256(REPO_ROOT / name) == expected
