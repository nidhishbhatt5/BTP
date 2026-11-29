"""
============================================================================
Module 14 — Cold-Start Trainer
============================================================================
Supervised training loop for the Hetero-Designer cold-start phase
(paper Section 3.4).

The cold-start phase teaches Hetero-Designer to reproduce successful
MAS topologies found by the ColdStartGenerator.  This gives the model
a reasonable starting point before RL fine-tuning.

Loss function (paper Appendix B.3):
    L_cold = α · L_node  +  (1 - α) · L_edge
    L_node and L_edge are summed negative log-likelihoods weighted per graph
    by (1 - λ' C). The END decision is included in L_node.
    α = 0.7 and λ' ∈ {15, 25}. BTP applies λ' to a per-thousand-token local
    cost proxy, not billed API dollars.

Training details:
    - Optimizer: Adam with lr = 1e-4, weight_decay = 1e-5
    - Epochs: 30 (configurable)
    - The training set comes from ColdStartGenerator
    - Each example is processed one at a time (batch_size=1 for the
      autoregressive forward pass), but we accumulate gradients over
      a virtual batch before stepping.

Usage:
    trainer = ColdStartTrainer(config, designer, role_descriptions)
    trainer.train(cold_start_dataset, save_path="checkpoints/")
============================================================================
"""

import sys
import os
import time
from typing import List, Optional

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import HeteroDesigner, GraphSpec
from roles.roles import get_role_descriptions


class ColdStartTrainer:
    """
    Supervised trainer for the cold-start phase.

    Trains Hetero-Designer to reproduce ground-truth MAS topologies
    using teacher forcing.
    """

    def __init__(
        self,
        config: HeteroDesignerConfig,
        designer: HeteroDesigner,
        role_descriptions: Optional[List[str]] = None,
    ):
        """
        Args:
            config:             HeteroDesignerConfig.
            designer:           HeteroDesigner model instance.
            role_descriptions:  list of R role description strings.
                                Defaults to the standard 6 roles.
        """
        self.config = config
        self.designer = designer
        self.role_descriptions = role_descriptions or get_role_descriptions()
        self.llm_descriptions = config.llm_descriptions

        # Determine device.
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        # Move model to device.
        self.designer = self.designer.to(self.device)

        # Optimizer.
        trainable_params = [
            p for p in self.designer.parameters() if p.requires_grad
        ]
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=config.lr_cold,
            weight_decay=config.weight_decay_cold,
        )

    # ------------------------------------------------------------------
    # Single training step on one example
    # ------------------------------------------------------------------
    def _train_step(
        self,
        query: str,
        target_graph: GraphSpec,
        graph_cost: float = 0.0,
    ) -> float:
        """Compute the cost-weighted teacher-forced loss for one graph."""
        output = self.designer.forward(
            query,
            self.llm_descriptions,
            self.role_descriptions,
            target_graph,
        )
        loss = self.designer.compute_cold_start_loss(output, graph_cost)
        loss.backward()

        return loss.item()

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(
        self,
        dataset: list,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        save_path: Optional[str] = None,
        verbose: bool = True,
    ) -> List[float]:
        """
        Run the full cold-start training loop.

        Args:
            dataset:    list of ColdStartExample objects (from the
                        ColdStartGenerator).
            epochs:     number of training epochs (default from config).
            batch_size: virtual batch size for gradient accumulation
                        (default from config).
            save_path:  directory to save checkpoints.  If None, no
                        checkpoints are saved.
            verbose:    print progress.

        Returns:
            List of average losses per epoch.
        """
        if epochs is None:
            epochs = self.config.cold_start_epochs
        if batch_size is None:
            batch_size = self.config.cold_start_batch_size

        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)

        self.designer.train()
        epoch_losses = []
        best_loss = float("inf")

        for epoch in range(epochs):
            epoch_start = time.time()
            total_loss = 0.0
            num_examples = 0

            # Shuffle the dataset each epoch.
            import random
            indices = list(range(len(dataset)))
            random.Random(self.config.seed + epoch).shuffle(indices)

            self.optimizer.zero_grad()

            for step, idx in enumerate(indices):
                example = dataset[idx]

                try:
                    loss_val = self._train_step(
                        example.query, example.graph, example.cost
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Cold-start training failed on example {idx}"
                    ) from exc

                total_loss += loss_val
                num_examples += 1

                # Gradient accumulation: step every `batch_size` examples.
                if (step + 1) % batch_size == 0 or (step + 1) == len(indices):
                    # Scale gradients by the number of accumulated steps.
                    acc_steps = min(batch_size, (step % batch_size) + 1)
                    for p in self.designer.parameters():
                        if p.grad is not None:
                            p.grad.data.div_(acc_steps)

                    # Gradient clipping for stability.
                    torch.nn.utils.clip_grad_norm_(
                        self.designer.parameters(), max_norm=1.0
                    )

                    self.optimizer.step()
                    self.optimizer.zero_grad()

            avg_loss = total_loss / max(1, num_examples)
            epoch_losses.append(avg_loss)
            elapsed = time.time() - epoch_start

            if verbose:
                print(
                    f"  Epoch {epoch + 1:3d}/{epochs} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Examples: {num_examples} | "
                    f"Time: {elapsed:.1f}s"
                )

            # Save best checkpoint.
            if save_path is not None and avg_loss < best_loss:
                best_loss = avg_loss
                ckpt_path = os.path.join(save_path, "best_cold_start.pt")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": self.designer.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "loss": avg_loss,
                    },
                    ckpt_path,
                )
                if verbose:
                    print(f"    → Saved best checkpoint (loss={avg_loss:.4f})")

        # Save final checkpoint.
        if save_path is not None:
            final_path = os.path.join(save_path, "final_cold_start.pt")
            torch.save(
                {
                    "epoch": epochs,
                    "model_state_dict": self.designer.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss": epoch_losses[-1] if epoch_losses else 0.0,
                },
                final_path,
            )

        return epoch_losses

    # ------------------------------------------------------------------
    # Load a checkpoint
    # ------------------------------------------------------------------
    def load_checkpoint(self, path: str):
        """
        Load a saved checkpoint.

        Args:
            path: path to the .pt checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.designer.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(
            f"  [ColdStartTrainer] Loaded checkpoint from epoch "
            f"{checkpoint['epoch']} (loss={checkpoint['loss']:.4f})"
        )


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Cold-Start Trainer — smoke test")
    print("=" * 60)

    from data.cold_start_generator import ColdStartExample

    cfg = HeteroDesignerConfig()
    cfg.device = "cpu"

    designer = HeteroDesigner(cfg)

    # Create a tiny synthetic dataset for testing.
    mini_dataset = [
        ColdStartExample(
            query="What is 5 * 7?",
            graph=GraphSpec(
                nodes=[(0, 0), (1, 2)],
                edges=[(0, 1)],
            ),
            ground_truth="35",
            predicted_answer="35",
            cost=0.01,
        ),
        ColdStartExample(
            query="Alice has 10 apples and eats 3. How many are left?",
            graph=GraphSpec(
                nodes=[(2, 3), (0, 5)],
                edges=[(0, 1)],
            ),
            ground_truth="7",
            predicted_answer="7",
            cost=0.02,
        ),
        ColdStartExample(
            query="A store sells 12 widgets per day for 5 days. Total?",
            graph=GraphSpec(
                nodes=[(1, 0), (2, 2), (0, 5)],
                edges=[(0, 1), (0, 2), (1, 2)],
            ),
            ground_truth="60",
            predicted_answer="60",
            cost=0.03,
        ),
    ]

    trainer = ColdStartTrainer(cfg, designer)

    print("\n  Training on 3 examples for 3 epochs…")
    losses = trainer.train(
        mini_dataset,
        epochs=3,
        batch_size=2,
        verbose=True,
    )

    print(f"\n  Epoch losses: {[f'{l:.4f}' for l in losses]}")
    print("\n  ✓ Cold-start trainer is functional.")
    print("=" * 60)
