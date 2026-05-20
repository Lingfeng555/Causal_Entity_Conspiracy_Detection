## @DEPRECATED

class HeterogeneousNode:
    def __init__(self, node_type, features):
        self.node_type = node_type
        self.features = features

class HyperEdge:
    def __init__(self, edge_type, nodes):
        self.edge_type = edge_type
        self.nodes = nodes

class HeterogeneousHypergraph:
    def __init__(self, nodes: list[HeterogeneousNode], hyperedges: list[HyperEdge]):
        self.nodes = nodes
        self.hyperedges = hyperedges