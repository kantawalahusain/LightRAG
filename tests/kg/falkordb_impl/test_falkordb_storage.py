import pytest

pytest.importorskip("falkordb")

import redis.exceptions
from tenacity import wait_none

from lightrag.kg.falkordb_impl import FalkorDBStorage


pytestmark = pytest.mark.offline


class _FakeNode:
    def __init__(self, node_id: int, properties: dict):
        self.id = node_id
        self.properties = properties


class _FakeEdge:
    def __init__(
        self,
        edge_id: int,
        relation: str,
        src_node: int,
        dest_node: int,
        properties: dict | None = None,
    ):
        self.id = edge_id
        self.relation = relation
        self.src_node = src_node
        self.dest_node = dest_node
        self.properties = properties or {}


class _FakeQueryResult:
    def __init__(self, result_set):
        self.result_set = result_set


class _FakeGraph:
    """Returns queued results in order; an Exception entry is raised instead."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    def query(self, query, params=None):
        self.calls.append((query, params))
        outcome = self._results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_storage(results, workspace="test", monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.delenv("FALKORDB_WORKSPACE", raising=False)
    storage = FalkorDBStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace=workspace,
    )
    fake = _FakeGraph(results)
    storage._graph = fake
    return storage, fake


@pytest.mark.asyncio
async def test_get_knowledge_graph_truncation_keeps_edges_consistent():
    """AC1: truncated result must not contain edges referencing dropped nodes,
    and is_truncated must come from the real total, not a length heuristic."""
    kept_nodes = [
        _FakeNode(1, {"entity_id": "A"}),
        _FakeNode(2, {"entity_id": "B"}),
    ]
    relationships = [_FakeEdge(10, "DIRECTED", 1, 2)]
    total_nodes = 5  # subgraph larger than max_nodes
    storage, fake = _make_storage(
        [_FakeQueryResult([[kept_nodes, relationships, total_nodes]])]
    )

    result = await storage.get_knowledge_graph("A", max_depth=2, max_nodes=2)

    assert result.is_truncated is True
    node_ids = {n.id for n in result.nodes}
    assert node_ids == {"1", "2"}
    assert len(result.edges) == 1
    for edge in result.edges:
        assert edge.source in node_ids
        assert edge.target in node_ids

    # The BFS Cypher itself must restrict relationships to the kept node set
    query, params = fake.calls[0]
    assert "WHERE neighbor IN kept_nodes" in query
    assert params == {"entity_id": "A"}


@pytest.mark.asyncio
async def test_get_knowledge_graph_exactly_max_nodes_is_not_truncated():
    """AC1: a graph with exactly max_nodes nodes is NOT truncated (the old
    len(nodes) >= max_nodes heuristic false-positived here)."""
    kept_nodes = [
        _FakeNode(1, {"entity_id": "A"}),
        _FakeNode(2, {"entity_id": "B"}),
    ]
    storage, _ = _make_storage([_FakeQueryResult([[kept_nodes, [], 2]])])

    result = await storage.get_knowledge_graph("A", max_depth=2, max_nodes=2)

    assert result.is_truncated is False
    assert len(result.nodes) == 2


@pytest.mark.asyncio
async def test_get_knowledge_graph_isolated_start_node():
    """An isolated start node yields one node, zero edges, no truncation."""
    storage, _ = _make_storage(
        [_FakeQueryResult([[[_FakeNode(1, {"entity_id": "Lonely"})], [], 1]])]
    )

    result = await storage.get_knowledge_graph("Lonely", max_depth=3, max_nodes=100)

    assert len(result.nodes) == 1
    assert result.nodes[0].labels == ["Lonely"]
    assert result.edges == []
    assert result.is_truncated is False


@pytest.mark.asyncio
async def test_get_knowledge_graph_raises_instead_of_silent_empty(caplog):
    """AC2: a backend failure must propagate, not return an empty graph."""
    storage, _ = _make_storage([RuntimeError("falkordb exploded")])

    with pytest.raises(RuntimeError, match="falkordb exploded"):
        await storage.get_knowledge_graph("A", max_depth=2, max_nodes=10)


@pytest.mark.asyncio
async def test_read_retry_recovers_from_transient_connection_errors():
    """AC3: transient redis errors are retried; the call eventually succeeds."""
    storage, fake = _make_storage(
        [
            redis.exceptions.ConnectionError("down"),
            redis.exceptions.ConnectionError("still down"),
            _FakeQueryResult([[True]]),
        ]
    )

    # retry_with strips the exponential backoff so the test runs fast;
    # policy (attempts, exception filter) is unchanged
    fast_has_node = FalkorDBStorage.has_node.retry_with(wait=wait_none())
    assert await fast_has_node(storage, "Alice") is True
    assert len(fake.calls) == 3


@pytest.mark.asyncio
async def test_read_retry_does_not_retry_cypher_errors():
    """AC3: non-transient errors (ResponseError = Cypher error) are raised
    immediately as the ORIGINAL exception type, after exactly one attempt."""
    storage, fake = _make_storage(
        [redis.exceptions.ResponseError("Invalid Cypher")]
    )

    fast_has_node = FalkorDBStorage.has_node.retry_with(wait=wait_none())
    with pytest.raises(redis.exceptions.ResponseError, match="Invalid Cypher"):
        await fast_has_node(storage, "Alice")
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_remove_nodes_has_no_nested_retry():
    """AC3: remove_nodes must not wrap the already-retried delete_node."""
    assert not hasattr(FalkorDBStorage.remove_nodes, "retry")
    assert hasattr(FalkorDBStorage.delete_node, "retry")


@pytest.mark.asyncio
async def test_workspace_label_backticks_are_escaped(monkeypatch):
    """AC4: a backtick in the workspace name cannot break out of the
    backtick-quoted Cypher label."""
    storage, fake = _make_storage(
        [_FakeQueryResult([[True]])], workspace="a`b", monkeypatch=monkeypatch
    )

    assert storage._get_workspace_label() == "a``b"

    fast_has_node = FalkorDBStorage.has_node.retry_with(wait=wait_none())
    await fast_has_node(storage, "Alice")
    query, _ = fake.calls[0]
    assert "`a``b`" in query
    assert "`a`b`" not in query


def test_workspace_path_traversal_rejected(monkeypatch):
    """AC4: validate_workspace rejects path-separator workspace names."""
    monkeypatch.delenv("FALKORDB_WORKSPACE", raising=False)
    with pytest.raises(ValueError):
        FalkorDBStorage(
            namespace="chunk_entity_relation",
            global_config={"max_graph_nodes": 1000},
            embedding_func=None,
            workspace="../../etc",
        )


@pytest.mark.asyncio
async def test_run_query_raises_clear_error_when_uninitialized(monkeypatch):
    """AC5: calling methods before initialize() raises RuntimeError, not
    AttributeError on a None graph."""
    monkeypatch.delenv("FALKORDB_WORKSPACE", raising=False)
    storage = FalkorDBStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )

    with pytest.raises(RuntimeError, match="not initialized"):
        await storage._run_query("RETURN 1")
