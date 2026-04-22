"""Custom ANFIS-like classifier with Gaussian membership functions."""

from __future__ import annotations

from itertools import product
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ANFISClassifier(nn.Module):
    """First-order Sugeno ANFIS classifier optimized via gradient learning."""

    def __init__(self, n_features: int, n_mfs: int = 2, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.n_features = n_features
        self.n_mfs = n_mfs

        self.centers = nn.Parameter(torch.randn(n_features, n_mfs) * 0.2)
        self.log_sigmas = nn.Parameter(torch.zeros(n_features, n_mfs))

        rules = list(product(range(n_mfs), repeat=n_features))
        self.register_buffer("rule_indices", torch.tensor(rules, dtype=torch.long))
        self.n_rules = len(rules)

        self.consequents = nn.Parameter(torch.randn(self.n_rules, n_features + 1) * 0.1)

    def _membership(self, X: torch.Tensor) -> list[torch.Tensor]:
        sigmas = torch.nn.functional.softplus(self.log_sigmas) + 1e-3
        memberships = []
        for j in range(self.n_features):
            xj = X[:, j : j + 1]
            cj = self.centers[j].unsqueeze(0)
            sj = sigmas[j].unsqueeze(0)
            mu = torch.exp(-0.5 * ((xj - cj) / sj) ** 2)
            memberships.append(mu)
        return memberships

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memberships = self._membership(X)
        firing = torch.ones((X.shape[0], self.n_rules), dtype=X.dtype, device=X.device)

        for j in range(self.n_features):
            idx = self.rule_indices[:, j]
            mu_j = memberships[j][:, idx]
            firing = firing * mu_j

        firing_norm = firing / (firing.sum(dim=1, keepdim=True) + 1e-8)

        X_aug = torch.cat([X, torch.ones((X.shape[0], 1), device=X.device, dtype=X.dtype)], dim=1)
        rule_outputs = X_aug @ self.consequents.T
        logits = (firing_norm * rule_outputs).sum(dim=1)
        return logits, firing_norm

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 80,
        lr: float = 0.01,
        verbose: bool = True,
    ) -> list[float]:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()

        history = []
        self.train()
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            logits, _ = self.forward(X_t)
            loss = criterion(logits, y_t)
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach().cpu().item()))

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                print(f"[ANFIS] Epoch {epoch:03d}/{epochs} - loss: {history[-1]:.4f}")

        return history

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        logits, _ = self.forward(X_t)
        return torch.sigmoid(logits).cpu().numpy()

    @torch.no_grad()
    def explain_rules(self, feature_names: Iterable[str]) -> list[str]:
        """Return human-readable fuzzy rules with consequent parameters."""
        names = list(feature_names)
        labels = ["Low", "High"] if self.n_mfs == 2 else [f"MF{i}" for i in range(self.n_mfs)]
        rules = []
        for r_idx, combo in enumerate(self.rule_indices.cpu().numpy()):
            premise = " AND ".join([f"{names[j]} is {labels[int(combo[j])]}" for j in range(self.n_features)])
            cons = self.consequents[r_idx].detach().cpu().numpy()
            parts = [f"{cons[j]:+.3f}*{names[j]}" for j in range(self.n_features)]
            parts.append(f"{cons[-1]:+.3f}")
            rules.append(f"Rule {r_idx+1}: IF {premise} THEN z = {' '.join(parts)}")
        return rules

    @torch.no_grad()
    def explain_prediction(
        self,
        x_row: np.ndarray,
        feature_names: Iterable[str],
        top_n_rules: int = 3,
    ) -> str:
        """Return rule-level reasoning for a single prediction."""
        X_t = torch.tensor(x_row.reshape(1, -1), dtype=torch.float32)
        logits, weights = self.forward(X_t)
        prob = float(torch.sigmoid(logits)[0].cpu().item())
        top_idx = torch.topk(weights[0], k=min(top_n_rules, self.n_rules)).indices.cpu().numpy()

        rules = self.explain_rules(feature_names)
        lines = [f"Predicted probability of heart disease: {prob:.3f}", "Top contributing fuzzy rules:"]
        for idx in top_idx:
            lines.append(f"- weight={float(weights[0, idx].cpu().item()):.3f} | {rules[int(idx)]}")
        return "\n".join(lines)
