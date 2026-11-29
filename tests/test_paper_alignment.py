import unittest

import torch
import torch.nn as nn

from configs.default_config import HeteroDesignerConfig
from models.binary_star_transformer import BinaryStarTransformer
from models.edge_predictor import EdgePredictor
from models.graph_encoder import GraphEncoder
from models.hetero_designer import GraphSpec, HeteroDesigner
from models.node_predictor import NodePredictor
from training.rl_trainer import RLTrainer


class FixedSemanticEncoder(nn.Module):
    def __init__(self, semantic_dim: int):
        super().__init__()
        self.semantic_dim = semantic_dim

    def encode_query(self, query: str) -> torch.Tensor:
        return torch.zeros(1, self.semantic_dim) + (len(query) * 0.0)

    def encode_llms(self, descriptions: list[str]) -> torch.Tensor:
        return torch.ones(len(descriptions), self.semantic_dim)

    def encode_roles(self, descriptions: list[str]) -> torch.Tensor:
        return torch.ones(len(descriptions), self.semantic_dim) * 2

    def get_end_embedding(self) -> torch.Tensor:
        return torch.ones(1, self.semantic_dim) * 3


class SequenceNodePredictor(nn.Module):
    def __init__(self, candidate_count: int, end_index: int):
        super().__init__()
        self.candidate_count = candidate_count
        self.end_index = end_index
        self.calls = 0

    def forward(
        self,
        graph_context: torch.Tensor,
        _llm_features: torch.Tensor,
        _role_features: torch.Tensor,
        _end_feature: torch.Tensor,
    ) -> torch.Tensor:
        zero = (
            graph_context.sum()
            + _llm_features.sum()
            + _role_features.sum()
            + _end_feature.sum()
        ) * 0
        logits = torch.full(
            (1, self.candidate_count + 1),
            -20.0,
            device=graph_context.device,
            dtype=graph_context.dtype,
        ) + zero
        selected = 0 if self.calls == 0 else self.end_index
        logits[0, selected] = 20.0
        self.calls += 1
        return logits


def make_designer(max_agents: int = 2) -> HeteroDesigner:
    config = HeteroDesignerConfig(
        semantic_dim=8,
        sentence_transformer_dim=8,
        graph_dim=16,
        num_heads=2,
        bsformer_layers=1,
        bsformer_dropout=0.0,
        max_agents=max_agents,
        llm_descriptions=["model-a", "model-b"],
    )
    designer = HeteroDesigner.__new__(HeteroDesigner)
    nn.Module.__init__(designer)
    designer.config = config
    designer.semantic_encoder = FixedSemanticEncoder(config.semantic_dim)
    designer.bsformer = BinaryStarTransformer(config)
    designer.graph_encoder = GraphEncoder(config)
    designer.node_predictor = NodePredictor(config)
    designer.edge_predictor = EdgePredictor(config)
    return designer


class PaperAlignmentTests(unittest.TestCase):
    def test_binary_star_satellites_do_not_self_attend_to_other_satellites(self):
        config = HeteroDesignerConfig(
            semantic_dim=8,
            graph_dim=16,
            num_heads=2,
            bsformer_layers=1,
            bsformer_dropout=0.0,
        )
        model = BinaryStarTransformer(config).eval()
        query = torch.randn(1, 1, 8)
        llms = torch.randn(1, 2, 8)
        roles = torch.randn(1, 2, 8)
        end = torch.randn(1, 1, 8)

        original = model(query, llms, roles, end)
        changed_llms = llms.clone()
        changed_llms[:, 1] += 10
        changed = model(query, changed_llms, roles, end)

        torch.testing.assert_close(original[0][:, 0], changed[0][:, 0])
        self.assertEqual(original[0].shape, (1, 2, 8))
        self.assertEqual(original[2].shape, (1, 1, 8))
        self.assertEqual(original[4].shape, (1, 1, 8))

    def test_dag_encoder_uses_position_and_query_conditioned_readout(self):
        config = HeteroDesignerConfig(
            semantic_dim=8,
            graph_dim=16,
            num_heads=2,
            bsformer_dropout=0.0,
        )
        encoder = GraphEncoder(config)
        query_context = torch.randn(1, 16)
        root = encoder.get_initial_state(1, query_context)
        node = encoder.make_node_embedding(torch.randn(1, 8), torch.randn(1, 8))

        shallow = encoder.step(node, depth=0, rank=0)
        deep = encoder.step(node, depth=1, rank=0)
        self.assertFalse(torch.allclose(shallow, deep))
        depth, rank = encoder.node_position([], [0, 0, 0])
        self.assertEqual((depth, rank), (0, 2))

        states = torch.stack((root.squeeze(0), shallow.squeeze(0)), dim=0).unsqueeze(0)
        self.assertEqual(encoder.graph_embedding(states, query_context).shape, (1, 16))

    def test_teacher_forcing_omits_end_after_maximum_agent_count(self):
        designer = make_designer(max_agents=2)
        graph = GraphSpec(nodes=[(0, 0), (1, 1)], edges=[(0, 1)])

        output = designer(
            "query",
            ["model-a", "model-b"],
            ["role-a", "role-b"],
            graph,
        )

        self.assertEqual(len(output.node_logits_list), 2)
        self.assertEqual(len(output.edge_logits_list), 1)
        torch.testing.assert_close(
            output.edge_targets_list[0],
            torch.tensor([[1.0]]),
        )

    def test_inference_argmax_and_early_end(self):
        designer = make_designer(max_agents=2)
        designer.node_predictor = SequenceNodePredictor(
            candidate_count=4,
            end_index=4,
        )

        graph = designer.generate(
            "query",
            ["model-a", "model-b"],
            ["role-a", "role-b"],
        )

        self.assertEqual(graph.nodes, [(0, 0)])
        self.assertEqual(graph.edges, [])

    def test_rl_sampling_tracks_differentiable_joint_log_probability(self):
        designer = make_designer(max_agents=2)
        trainer = RLTrainer.__new__(RLTrainer)
        trainer.config = designer.config
        trainer.designer = designer
        trainer.llm_descriptions = ["model-a", "model-b"]
        trainer.role_descriptions = ["role-a", "role-b"]
        trainer.device = torch.device("cpu")

        _, log_probability = trainer._generate_with_log_prob("query")

        self.assertTrue(log_probability.requires_grad)
        log_probability.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in designer.parameters())
        )

    def test_invalid_non_topological_edge_is_rejected(self):
        designer = make_designer(max_agents=2)
        with self.assertRaisesRegex(ValueError, "earlier node"):
            designer(
                "query",
                ["model-a", "model-b"],
                ["role-a", "role-b"],
                GraphSpec(nodes=[(0, 0), (1, 1)], edges=[(1, 0)]),
            )


if __name__ == "__main__":
    unittest.main()
