"""Small numerical reference kernels for four execution-response candidates.

These kernels are NOT a VLA, robot controller, or proven robot-transfer method.
The caller must define physical frames, timing, normalization, A0/b0, and v_ref.
Only normalized command/effect regression and bounded action correction live here.
"""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
from scipy.optimize import lsq_linear


class ResponseModel:
    """Prior-centred residual response model with episode-wise updates.

    Variants:
      diag:    r[j] = w[j,0] * u[j] + w[j,1]
      affine:  r = W @ [u, 1]
      posture: r = W @ kron(h(q), [u,1]), with unit-norm h(q)
      memory:  r = W @ [u, y_prev, 1]

    observe() receives pre-action context and the actual executed command.
    Its label is r = y - (A0 @ u + b0). Observations affect only pending
    sufficient statistics until commit_episode() is called.

    Default A0=I, b0=0 is convenient for algebraic tests. It is not evidence
    that a VLA action token equals a measured robot displacement.
    """

    VARIANTS = ("diag", "affine", "posture", "memory")
    SCHEMA_VERSION = 1
    SOLVER_EPS = 1e-10

    def __init__(self, dimension: int, variant: str = "affine",
                 posture_dof: int | None = None, ridge: float = 1.0):
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if variant == "posture" and (
            not isinstance(posture_dof, int) or posture_dof <= 0
        ):
            raise ValueError("posture requires a positive posture_dof")
        self.dimension = dimension
        self.variant = variant
        self.posture_dof = posture_dof
        self.ridge = float(ridge)
        if variant == "diag":
            self.feature_dim = 2
            self._gram = np.repeat((ridge * np.eye(2))[None], dimension, axis=0)
            self._cross = np.zeros((dimension, 2))
        else:
            self.feature_dim = {
                "affine": dimension + 1,
                "memory": 2 * dimension + 1,
                "posture": (1 + 2 * (posture_dof or 0)) * (dimension + 1),
            }[variant]
            self._gram = ridge * np.eye(self.feature_dim)
            self._cross = np.zeros((dimension, self.feature_dim))
        self._pending_gram = np.zeros_like(self._gram)
        self._pending_cross = np.zeros_like(self._cross)
        self._coef = np.zeros_like(self._cross)
        self.committed_samples = 0
        self.pending_samples = 0
        self._pending_episode_id: str | None = None
        self.committed_episode_ids: list[str] = []

    @property
    def parameter_count(self) -> int:
        return self.dimension * self.feature_dim

    @property
    def coefficients(self) -> np.ndarray:
        return self._coef.copy()

    def _vec(self, x: Any, size: int, name: str) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (size,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite vector with shape {(size,)}")
        return arr

    def _nominal(self, A0: Any, b0: Any) -> tuple[np.ndarray, np.ndarray]:
        d = self.dimension
        A = np.eye(d) if A0 is None else np.asarray(A0, dtype=np.float64)
        b = np.zeros(d) if b0 is None else self._vec(b0, d, "b0")
        if A.shape != (d, d) or not np.all(np.isfinite(A)):
            raise ValueError("A0 must be a finite square response matrix")
        return A, b

    def _h(self, q: Any) -> np.ndarray:
        if q is None:
            raise ValueError("posture context q must be supplied before the action")
        m = int(self.posture_dof)
        q = self._vec(q, m, "q")
        return np.r_[1.0, np.sin(q) / np.sqrt(m), np.cos(q) / np.sqrt(m)] / np.sqrt(2.0)

    def _features(self, u: np.ndarray, q: Any, y_prev: Any) -> np.ndarray:
        if self.variant == "diag":
            return np.column_stack([u, np.ones(self.dimension)])
        if self.variant == "affine":
            return np.r_[u, 1.0]
        if self.variant == "posture":
            return np.kron(self._h(q), np.r_[u, 1.0])
        if y_prev is None:
            raise ValueError("memory requires causal y_prev (zero at episode start)")
        return np.r_[u, self._vec(y_prev, self.dimension, "y_prev"), 1.0]

    def observe(self, u_executed: Any, y: Any, *, A0: Any = None,
                b0: Any = None, q: Any = None, y_prev: Any = None,
                episode_id: str | None = None) -> None:
        """Accumulate one actual transition without changing the deployed model."""
        u = self._vec(u_executed, self.dimension, "u_executed")
        y = self._vec(y, self.dimension, "y")
        A, b = self._nominal(A0, b0)
        phi = self._features(u, q, y_prev)
        residual = y - (A @ u + b)
        if episode_id is not None:
            if not isinstance(episode_id, str) or not episode_id:
                raise ValueError("episode_id must be a nonempty string")
            if episode_id in self.committed_episode_ids:
                raise ValueError("Episode already committed; refuse duplicate ingestion")
            if self.pending_samples and self._pending_episode_id != episode_id:
                raise ValueError("Commit the pending episode before changing its identity")
        elif self.pending_samples and self._pending_episode_id is not None:
            raise ValueError("Do not drop the pending episode identity")
        if not self.pending_samples:
            self._pending_episode_id = episode_id
        if self.variant == "diag":
            self._pending_gram += np.einsum("di,dj->dij", phi, phi)
            self._pending_cross += residual[:, None] * phi
        else:
            self._pending_gram += np.outer(phi, phi)
            self._pending_cross += np.outer(residual, phi)
        self.pending_samples += 1

    def _fit(self) -> None:
        if self.variant == "diag":
            coef = np.linalg.solve(self._gram, self._cross[..., None])[..., 0]
        else:
            coef = np.linalg.solve(self._gram, self._cross.T).T
        if not np.all(np.isfinite(coef)):
            raise FloatingPointError("Nonfinite fitted residual coefficients")
        self._coef = coef

    def commit_episode(self, episode_id: str | None = None) -> dict[str, Any]:
        """Commit pending sufficient statistics and refit once, without forgetting."""
        requested = episode_id if episode_id is not None else self._pending_episode_id
        if self.pending_samples == 0:
            return {
                "status": "already_committed" if requested in self.committed_episode_ids
                else "no_pending_samples",
                "committed_samples": self.committed_samples,
            }
        if episode_id is not None and episode_id != self._pending_episode_id:
            raise ValueError("Commit identity differs from the observed episode")
        # Fit the combined statistics before mutating the committed transaction.
        old_g, old_b = self._gram, self._cross
        old_coef = self._coef.copy()
        self._gram = old_g + self._pending_gram
        self._cross = old_b + self._pending_cross
        try:
            self._fit()
        except Exception:
            self._gram, self._cross, self._coef = old_g, old_b, old_coef
            raise
        n = self.pending_samples
        self.committed_samples += n
        if requested is not None:
            self.committed_episode_ids.append(requested)
        self.pending_samples = 0
        self._pending_episode_id = None
        self._pending_gram.fill(0.0)
        self._pending_cross.fill(0.0)
        return {"status": "committed", "new_samples": n,
                "committed_samples": self.committed_samples}

    def effective_affine(self, *, A0: Any = None, b0: Any = None,
                         q: Any = None, y_prev: Any = None
                         ) -> tuple[np.ndarray, np.ndarray]:
        """Return committed F,c such that predicted effect is F @ u + c."""
        A, b = self._nominal(A0, b0)
        d = self.dimension
        if self.variant == "diag":
            return A + np.diag(self._coef[:, 0]), b + self._coef[:, 1]
        if self.variant == "affine":
            return A + self._coef[:, :d], b + self._coef[:, -1]
        if self.variant == "posture":
            blocks = self._coef.reshape(d, 1 + 2 * int(self.posture_dof), d + 1)
            combined = np.einsum("dhf,h->df", blocks, self._h(q))
            return A + combined[:, :d], b + combined[:, -1]
        if y_prev is None:
            raise ValueError("memory requires caller-supplied causal y_prev")
        prev = self._vec(y_prev, d, "y_prev")
        return (A + self._coef[:, :d],
                b + self._coef[:, d:2*d] @ prev + self._coef[:, -1])

    def predict(self, u: Any, **context: Any) -> np.ndarray:
        u = self._vec(u, self.dimension, "u")
        F, c = self.effective_affine(**context)
        return F @ u + c

    def coverage_regularizer(self, *, q: Any = None, y_prev: Any = None) -> np.ndarray:
        """Return lambda P.T V^-1 P, a coverage penalty, not a confidence interval.

        phi(u,context)-phi(u_nom,context) = P @ (u-u_nom). Only committed
        statistics enter this matrix. y_prev is accepted for a uniform API;
        it affects the response offset, not this feature derivative.
        """
        d = self.dimension
        if self.variant == "diag":
            rhs = np.zeros((d, 2, 1))
            rhs[:, 0, 0] = 1.0
            return np.diag(self.ridge * np.linalg.solve(self._gram, rhs)[:, 0, 0])
        P = np.zeros((self.feature_dim, d))
        if self.variant == "posture":
            base = np.vstack([np.eye(d), np.zeros((1, d))])
            P = np.kron(self._h(q)[:, None], base)
        else:
            P[:d] = np.eye(d)
        R = self.ridge * (P.T @ np.linalg.solve(self._gram, P))
        R = 0.5 * (R + R.T)
        if not np.all(np.isfinite(R)) or np.linalg.eigvalsh(R)[0] < -1e-9:
            raise FloatingPointError("Invalid coverage regularizer")
        return R

    def correct(self, v_ref: Any, u_nom: Any, lower: Any, upper: Any,
                **context: Any) -> tuple[np.ndarray, dict[str, Any]]:
        """Minimize ||F u+c-v_ref||² + (u-u_nom).T R (u-u_nom) in a box.

        This uses bounded least squares, not clipping an unconstrained solution.
        Context values are all pre-action quantities. Caller owns history resets.
        """
        d = self.dimension
        lo = np.broadcast_to(np.asarray(lower, dtype=float), (d,)).copy()
        hi = np.broadcast_to(np.asarray(upper, dtype=float), (d,)).copy()
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
            raise ValueError("Bounds must be finite and ordered")
        nominal_input = self._vec(u_nom, d, "u_nom")
        nominal = np.clip(nominal_input, lo, hi)
        base_info = {
            "committed_samples": self.committed_samples,
            "pending_samples": self.pending_samples,
            "nominal_was_clipped": bool(np.any(nominal != nominal_input)),
        }
        if self.committed_samples == 0:
            return nominal, dict(base_info, status="nominal_zero_data")
        try:
            desired = self._vec(v_ref, d, "v_ref")
            F, c = self.effective_affine(**context)
            R = self.coverage_regularizer(q=context.get("q"), y_prev=context.get("y_prev"))
            R_used = R + self.SOLVER_EPS * np.eye(d)
            sqrt_R = np.linalg.cholesky(R_used).T
            matrix = np.vstack([F, sqrt_R])
            rhs = np.r_[desired - c, sqrt_R @ nominal]
            fixed = lo == hi
            action = nominal.copy()
            action[fixed] = lo[fixed]
            free = ~fixed
            solver_status = "all_coordinates_fixed"
            if np.any(free):
                reduced_rhs = rhs - matrix[:, fixed] @ action[fixed]
                result = lsq_linear(matrix[:, free], reduced_rhs,
                                    bounds=(lo[free], hi[free]), method="bvls",
                                    tol=1e-10, max_iter=1000)
                if not result.success or not np.all(np.isfinite(result.x)):
                    raise RuntimeError("Bounded least-squares solver did not converge")
                action[free] = result.x
                solver_status = str(result.status)
            if np.any(action < lo - 1e-9) or np.any(action > hi + 1e-9):
                raise FloatingPointError("Solver violated action bounds")
            # Remove insignificant bound roundoff; this is not the optimization.
            action = np.clip(action, lo, hi)
            initial_obj = float(np.sum((F @ nominal + c - desired) ** 2))
            final_obj = float(np.sum((F @ action + c - desired) ** 2)
                              + (action - nominal) @ R_used @ (action - nominal))
            if final_obj > initial_obj + 1e-8 * (1.0 + initial_obj):
                raise FloatingPointError("Correction increased its fitted objective")
            gradient = F.T @ (F @ action + c - desired) + R_used @ (action - nominal)
            projected_gradient = action - np.clip(action - gradient, lo, hi)
            return action, dict(
                base_info, status="corrected", solver_status=solver_status,
                objective_nominal=initial_obj, objective_corrected=final_obj,
                projected_gradient_inf=float(np.max(np.abs(projected_gradient))),
                coverage_regularizer=R.tolist(),
                predicted_effect=(F @ action + c).tolist(),
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            return nominal, dict(base_info, status="nominal_fallback",
                                 reason=f"{type(error).__name__}: {error}")

    def state_dict(self) -> dict[str, Any]:
        """JSON-serializable state; includes pending data for interrupted episodes."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "dimension": self.dimension, "variant": self.variant,
            "posture_dof": self.posture_dof, "ridge": self.ridge,
            "gram": self._gram.tolist(), "cross": self._cross.tolist(),
            "pending_gram": self._pending_gram.tolist(),
            "pending_cross": self._pending_cross.tolist(),
            "committed_samples": self.committed_samples,
            "pending_samples": self.pending_samples,
            "pending_episode_id": self._pending_episode_id,
            "committed_episode_ids": list(self.committed_episode_ids),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "ResponseModel":
        if state["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported state schema")
        model = cls(int(state["dimension"]), str(state["variant"]),
                    state["posture_dof"], float(state["ridge"]))
        for public, private in (
            ("gram", "_gram"), ("cross", "_cross"),
            ("pending_gram", "_pending_gram"), ("pending_cross", "_pending_cross"),
        ):
            value = np.asarray(state[public], dtype=np.float64)
            template = getattr(model, private)
            if value.shape != template.shape or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid checkpoint field {public}")
            setattr(model, private, value.copy())
        model.committed_samples = int(state["committed_samples"])
        model.pending_samples = int(state["pending_samples"])
        if model.committed_samples < 0 or model.pending_samples < 0:
            raise ValueError("Negative sample counters in checkpoint")
        model._pending_episode_id = state["pending_episode_id"]
        model.committed_episode_ids = list(state["committed_episode_ids"])
        if len(model.committed_episode_ids) != len(set(model.committed_episode_ids)):
            raise ValueError("Duplicate committed episode identities")
        model._fit()
        return model
