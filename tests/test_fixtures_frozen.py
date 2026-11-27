"""Freeze the fixtures: any silent edit fails here.

Hashes are taken after CRLF to LF, so a Windows CRLF checkout matches the LF
index (fix C1).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.loaders.common import normalised_sha256

FIXTURES = Path(__file__).parent / "fixtures"

CHECKSUMS = {
    "instacart/aisles.csv": "a8e7e86581cc37f7df9f96d33611fab7b2a91554d04d00b7650487218c403fc6",
    "instacart/departments.csv": "f959ceb868cb2d8a0d5d8d00d1e2208ad3f909aebb441097459694e2208026d7",
    "instacart/products.csv": "1087f0b4f7afe14d40ed2b81056aefaa05a39d23e60e95715a4d6515a51812c0",
    "instacart/orders.csv": "69969d8c690d0e58267af9929e361e510d1d87417fbde6f77729fd796a61851b",
    "instacart/order_products__prior.csv": (
        "0a6e9a4a6b601309572d589bca5e5684ca5143c53ba96a080e392353f9e4fcb7"
    ),
    "openfoodfacts/products.jsonl": (
        "9c072045709225d6d0b097447083bbe974cc036ba0f45e0e0374b310eed2c686"
    ),
    "census/mrts.csv": "629fc7c9ab746885017c4a3d3114e142dc1dc1cfe93a6cab6419ba602aa08097",
    "bad_header.csv": "55e1b43c87e732ac282ab86decae78f1234c4193facdd1427ce9eb2cb0ad19bd",
    "empty.csv": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}


@pytest.mark.parametrize(("name", "expected"), sorted(CHECKSUMS.items()))
def test_fixture_is_unchanged(name: str, expected: str) -> None:
    assert normalised_sha256(FIXTURES / name) == expected
