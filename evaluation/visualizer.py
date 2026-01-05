"""
Visualization suite for TVTP-HMM models.

Implements:
- Regime probability plots
- State sequence visualization
- Transition probability heatmaps
- Diagnostic plots
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
import pandas as pd


class HMMVisualizer:
    """
    Visualization tools for HMM regime analysis.
    """

    def __init__(self, state_names: Optional[List[str]] = None):
        """
        Initialize visualizer.

        Args:
            state_names: Names for states (default: ['Bull', 'Neutral', 'Bear'])
        """
        if state_names is None:
            self.state_names = ['Bull', 'Neutral', 'Bear']
        else:
            self.state_names = state_names

        self.state_colors = ['green', 'gray', 'red']

    def plot_regime_probabilities(
        self,
        dates: np.ndarray,
        probs: np.ndarray,
        returns: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ):
        """
        Plot regime probabilities over time.

        Args:
            dates: Date array (T,)
            probs: State probabilities (T, n_states)
            returns: Optional returns to overlay (T,)
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        n_states = probs.shape[1]

        if returns is not None:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        else:
            fig, ax2 = plt.subplots(1, 1, figsize=figsize)
            ax1 = None

        # Plot returns with regime shading
        if returns is not None and ax1 is not None:
            ax1.plot(dates, returns, color='black', linewidth=0.5, alpha=0.7)
            ax1.axhline(0, color='black', linestyle='--', linewidth=0.5)
            ax1.set_ylabel('Returns', fontsize=12)
            ax1.set_title('Returns with Regime Probabilities', fontsize=14)
            ax1.grid(True, alpha=0.3)

        # Plot stacked regime probabilities
        ax2.stackplot(
            dates,
            *[probs[:, i] for i in range(n_states)],
            labels=self.state_names[:n_states],
            colors=self.state_colors[:n_states],
            alpha=0.6
        )
        ax2.set_ylabel('Regime Probability', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.legend(loc='upper left', fontsize=10)
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3)

        if ax1 is None:
            ax2.set_title('Regime Probabilities Over Time', fontsize=14)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved regime probability plot to {save_path}")

        plt.show()

    def plot_state_sequence(
        self,
        dates: np.ndarray,
        states: np.ndarray,
        returns: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (14, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot most likely state sequence (Viterbi path).

        Args:
            dates: Date array (T,)
            states: State sequence (T,)
            returns: Optional returns to overlay (T,)
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # Plot returns
        if returns is not None:
            ax.plot(dates, returns, color='black', linewidth=0.5, alpha=0.5, label='Returns')
            ax.axhline(0, color='black', linestyle='--', linewidth=0.5)

        # Shade background by regime
        for i, name in enumerate(self.state_names):
            mask = (states == i)
            if mask.sum() > 0:
                # Find contiguous segments
                segments = self._find_segments(mask)
                for start, end in segments:
                    ax.axvspan(
                        dates[start],
                        dates[end],
                        alpha=0.3,
                        color=self.state_colors[i],
                        label=name if start == segments[0][0] else ""
                    )

        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Returns', fontsize=12)
        ax.set_title('Most Likely State Sequence (Viterbi)', fontsize=14)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved state sequence plot to {save_path}")

        plt.show()

    def plot_transition_heatmap(
        self,
        trans_matrix: np.ndarray,
        title: str = 'Average Transition Matrix',
        figsize: Tuple[int, int] = (8, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot transition probability heatmap.

        Args:
            trans_matrix: Transition matrix (n_states, n_states)
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        sns.heatmap(
            trans_matrix,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            xticklabels=self.state_names,
            yticklabels=self.state_names,
            vmin=0,
            vmax=1,
            cbar_kws={'label': 'Probability'},
            ax=ax
        )

        ax.set_xlabel('To State', fontsize=12)
        ax.set_ylabel('From State', fontsize=12)
        ax.set_title(title, fontsize=14)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved transition heatmap to {save_path}")

        plt.show()

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        normalize: bool = True,
        figsize: Tuple[int, int] = (8, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix.

        Args:
            cm: Confusion matrix (n_states, n_states)
            normalize: Whether to normalize rows to sum to 1
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        if normalize:
            cm_plot = cm.astype('float') / cm.sum(axis=1, keepdims=True)
            cm_plot = np.nan_to_num(cm_plot)
            fmt = '.3f'
        else:
            cm_plot = cm
            fmt = 'd'

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        sns.heatmap(
            cm_plot,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.state_names,
            yticklabels=self.state_names,
            vmin=0,
            vmax=1 if normalize else None,
            cbar_kws={'label': 'Probability' if normalize else 'Count'},
            ax=ax
        )

        ax.set_xlabel('Predicted State', fontsize=12)
        ax.set_ylabel('True State', fontsize=12)
        ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''), fontsize=14)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved confusion matrix to {save_path}")

        plt.show()

    def plot_emission_distributions(
        self,
        model,
        returns: np.ndarray,
        figsize: Tuple[int, int] = (14, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot fitted emission distributions.

        Args:
            model: Fitted HMM model with emission parameters
            returns: Observed returns (T,)
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # Plot histogram of returns
        ax.hist(returns, bins=50, density=True, alpha=0.3, color='gray', label='Data')

        # Get emission parameters
        if hasattr(model, 'emission'):
            emission = model.emission
            params = emission.get_parameters()

            # Plot each state's emission distribution
            x = np.linspace(returns.min(), returns.max(), 500)
            for i, name in enumerate(self.state_names):
                if hasattr(emission, 'mus'):
                    mu = params['mus'][i]
                    sigma = params['sigmas'][i]

                    if hasattr(emission, 'nus'):
                        # Student-t distribution
                        from scipy.stats import t as student_t
                        nu = params['nus'][i]
                        y = student_t.pdf(x, df=nu, loc=mu, scale=sigma)
                        label = f'{name}: t(nu={nu:.1f}, mu={mu:.4f}, sigma={sigma:.4f})'
                    else:
                        # Gaussian distribution
                        from scipy.stats import norm
                        y = norm.pdf(x, loc=mu, scale=sigma)
                        label = f'{name}: N(mu={mu:.4f}, sigma={sigma:.4f})'

                    ax.plot(x, y, color=self.state_colors[i], linewidth=2, label=label)

        ax.set_xlabel('Returns', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Fitted Emission Distributions', fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved emission distributions plot to {save_path}")

        plt.show()

    def plot_covariate_effects(
        self,
        model,
        feature_names: List[str],
        figsize: Tuple[int, int] = (12, 8),
        save_path: Optional[str] = None
    ):
        """
        Plot covariate effects on transition probabilities.

        Args:
            model: Fitted TVTP-HMM model
            feature_names: Names of features
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        if not hasattr(model, 'transition') or not hasattr(model.transition, 'W'):
            print("[WARN] Model does not have TVTP transition weights")
            return

        W = model.transition.W  # (n_states, n_states, n_features+1)
        n_states = W.shape[0]

        # Plot weights as heatmaps (one per transition)
        n_transitions = n_states * n_states
        n_cols = n_states
        n_rows = n_states

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

        for i in range(n_states):
            for j in range(n_states):
                ax = axes[i, j] if n_states > 1 else axes

                weights = W[i, j, :-1]  # Exclude intercept
                ax.barh(range(len(feature_names)), weights, color='steelblue')
                ax.set_yticks(range(len(feature_names)))
                ax.set_yticklabels(feature_names, fontsize=8)
                ax.set_xlabel('Weight', fontsize=9)
                ax.set_title(f'{self.state_names[i]} -> {self.state_names[j]}', fontsize=10)
                ax.axvline(0, color='black', linestyle='--', linewidth=0.5)
                ax.grid(True, alpha=0.3, axis='x')

        plt.suptitle('Covariate Effects on Transition Probabilities', fontsize=14, y=1.00)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved covariate effects plot to {save_path}")

        plt.show()

    def plot_diagnostic_summary(
        self,
        model,
        returns: np.ndarray,
        dates: np.ndarray,
        probs: np.ndarray,
        states: np.ndarray,
        feature_names: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (16, 12),
        save_path: Optional[str] = None
    ):
        """
        Create comprehensive diagnostic summary plot.

        Args:
            model: Fitted HMM model
            returns: Observed returns (T,)
            dates: Date array (T,)
            probs: State probabilities (T, n_states)
            states: State sequence (T,)
            feature_names: Names of features
            figsize: Figure size
            save_path: Path to save figure (optional)
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Top: Returns with regime probabilities
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(dates, returns, color='black', linewidth=0.5, alpha=0.7)
        ax1.axhline(0, color='black', linestyle='--', linewidth=0.5)
        ax1.set_ylabel('Returns', fontsize=10)
        ax1.set_title('Returns with Regime Shading', fontsize=12)
        ax1.grid(True, alpha=0.3)

        # Shade by most likely state
        for i, name in enumerate(self.state_names):
            mask = (states == i)
            if mask.sum() > 0:
                segments = self._find_segments(mask)
                for start, end in segments:
                    ax1.axvspan(dates[start], dates[end], alpha=0.2, color=self.state_colors[i])

        # Middle left: Regime probabilities
        ax2 = fig.add_subplot(gs[1, 0])
        for i in range(probs.shape[1]):
            ax2.plot(dates, probs[:, i], label=self.state_names[i], color=self.state_colors[i])
        ax2.set_ylabel('Probability', fontsize=10)
        ax2.set_xlabel('Date', fontsize=10)
        ax2.set_title('Regime Probabilities', fontsize=12)
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # Middle right: Emission distributions
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.hist(returns, bins=30, density=True, alpha=0.3, color='gray', label='Data')
        if hasattr(model, 'emission'):
            params = model.emission.get_parameters()
            x = np.linspace(returns.min(), returns.max(), 200)
            for i in range(len(self.state_names)):
                mu = params['mus'][i]
                sigma = params['sigmas'][i]
                from scipy.stats import norm
                y = norm.pdf(x, loc=mu, scale=sigma)
                ax3.plot(x, y, color=self.state_colors[i], linewidth=1.5, label=self.state_names[i])
        ax3.set_xlabel('Returns', fontsize=10)
        ax3.set_ylabel('Density', fontsize=10)
        ax3.set_title('Emission Distributions', fontsize=12)
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # Bottom left: Transition matrix
        ax4 = fig.add_subplot(gs[2, 0])
        if hasattr(model, 'get_avg_transition_matrix'):
            trans_mat = model.get_avg_transition_matrix()
        elif hasattr(model, 'A'):
            trans_mat = model.A
        else:
            trans_mat = np.eye(len(self.state_names))

        sns.heatmap(
            trans_mat,
            annot=True,
            fmt='.2f',
            cmap='YlOrRd',
            xticklabels=self.state_names,
            yticklabels=self.state_names,
            vmin=0,
            vmax=1,
            cbar_kws={'label': 'Prob'},
            ax=ax4
        )
        ax4.set_title('Avg Transition Matrix', fontsize=12)

        # Bottom right: State duration histogram
        ax5 = fig.add_subplot(gs[2, 1])
        durations = self._compute_durations(states)
        for i, name in enumerate(self.state_names):
            if i in durations and len(durations[i]) > 0:
                ax5.hist(
                    durations[i],
                    bins=range(1, max(durations[i]) + 2),
                    alpha=0.5,
                    color=self.state_colors[i],
                    label=name
                )
        ax5.set_xlabel('Duration (days)', fontsize=10)
        ax5.set_ylabel('Frequency', fontsize=10)
        ax5.set_title('Regime Duration Distribution', fontsize=12)
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)

        plt.suptitle('HMM Diagnostic Summary', fontsize=14, y=0.995)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved diagnostic summary to {save_path}")

        plt.show()

    def _find_segments(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """
        Find contiguous True segments in boolean mask.

        Args:
            mask: Boolean array

        Returns:
            List of (start, end) tuples
        """
        segments = []
        in_segment = False
        start = 0

        for i in range(len(mask)):
            if mask[i] and not in_segment:
                start = i
                in_segment = True
            elif not mask[i] and in_segment:
                segments.append((start, i - 1))
                in_segment = False

        if in_segment:
            segments.append((start, len(mask) - 1))

        return segments

    def _compute_durations(self, states: np.ndarray) -> Dict[int, List[int]]:
        """
        Compute duration of each state regime.

        Args:
            states: State sequence (T,)

        Returns:
            Dictionary mapping state to list of durations
        """
        durations = {i: [] for i in range(len(self.state_names))}

        current_state = states[0]
        duration = 1

        for i in range(1, len(states)):
            if states[i] == current_state:
                duration += 1
            else:
                durations[current_state].append(duration)
                current_state = states[i]
                duration = 1

        # Add last duration
        durations[current_state].append(duration)

        return durations
