import math

import pytest

from memory_mcp.storage.db import MemoryDatabase


def test_embedding_is_bound_as_a_postgres_vector_literal() -> None:
    assert MemoryDatabase._vector_literal([0.125, -0.5, 1.0]) == "[0.125,-0.5,1.0]"


def test_embedding_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite numeric values"):
        MemoryDatabase._vector_literal([math.nan])
