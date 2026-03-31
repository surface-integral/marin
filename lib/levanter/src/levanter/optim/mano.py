"""MANO optimizer config for Levanter.

This module implements:
- MANO: MAnifold-Normalized Optimizer

References:
- Paper: https://arxiv.org/pdf/2601.23000
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Protocol, TypeAlias

import jax
import jax.numpy as jnp
import optax
from optax import tree_utils as otu
from jaxtyping import Array, Float


from levanter.optim.config import OptimizerConfig
from levanter.optim.util import (
    CoefficientType,
    flatten_linear_layers,
    label_linear_like_module,
    unflatten_linear_layers,
)
from levanter.utils.jax_utils import leaf_key_paths

class ManoHybridState(NamedTuple):
    count: jax.Array
    mano_momentum: optax.Updates
    adam_mu: optax.Updates
    adam_nu: optax.Updates

def scale_by_mano_hybrid(
    mano_momentum_decay: float = 0.95,
    mano_weight_decay: float = 0.1,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
    adam_eps: float = 1e-8
) -> optax.GradientTransformation:
    """True Mano optimizer on 2D+ tensors, Adam on 1D tensors."""
    
    def init_fn(params):
        return ManoHybridState(
            count=jnp.zeros([], jnp.int32),
            mano_momentum=jax.tree_util.tree_map(lambda t: jnp.zeros_like(t), params),
            adam_mu=jax.tree_util.tree_map(lambda t: jnp.zeros_like(t), params),
            adam_nu=jax.tree_util.tree_map(lambda t: jnp.zeros_like(t), params)
        )

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("scale_by_mano_hybrid requires params to be passed.")
        
        count_inc = state.count + 1
        k = count_inc % 2 # Rotating Manifold: 0 or 1
        
        def apply_hybrid(g, p, m, mu, nu):
            # 1. Cast everything to FP32 for numerical stability
            g_fp32 = g.astype(jnp.float32)
            p_fp32 = p.astype(jnp.float32)
            
            if p.ndim >= 2:
                # === MANO MATH (For Linear Weights) ===
                m_fp32 = m.astype(jnp.float32)
                
                # Mt <- µ Mt-1 + gt
                m_new = m_fp32 * mano_momentum_decay + g_fp32
                
                # Handle potential >2D tensors by using the last two dims
                axis = k if p.ndim == 2 else (p.ndim - 2 + k)
                n_k = p.shape[axis]
                
                # Manifold Normalization: theta_hat <- theta / ||theta||_{2,k}
                theta_norm = jnp.linalg.norm(p_fp32, ord=2, axis=axis, keepdims=True)
                theta_hat = p_fp32 / (theta_norm + 1e-8)
                
                # Tangent Momentum: v <- M - theta_hat * <M, theta_hat>_k
                inner_product = jnp.sum(m_new * theta_hat, axis=axis, keepdims=True)
                v = m_new - theta_hat * inner_product
                
                # Manifold Normalization: v_hat <- v / ||v||_{2,k}
                v_norm = jnp.linalg.norm(v, ord=2, axis=axis, keepdims=True)
                v_hat = v / (v_norm + 1e-8)
                
                # Pre-scaled update step: 0.2 * sqrt(n_k) * v_hat
                update_step = 0.2 * jnp.sqrt(n_k) * v_hat + mano_weight_decay * p_fp32
                
                return update_step.astype(g.dtype), m_new.astype(m.dtype), mu, nu
            
            else:
                # === ADAM MATH (For Biases & LayerNorms) ===
                mu_fp32 = mu.astype(jnp.float32)
                nu_fp32 = nu.astype(jnp.float32)
                
                mu_new = adam_b1 * mu_fp32 + (1 - adam_b1) * g_fp32
                nu_new = adam_b2 * nu_fp32 + (1 - adam_b2) * jnp.square(g_fp32)
                
                mu_hat = mu_new / (1 - adam_b1 ** count_inc)
                nu_hat = nu_new / (1 - adam_b2 ** count_inc)
                
                update_step = mu_hat / (jnp.sqrt(nu_hat) + adam_eps)
                
                return update_step.astype(g.dtype), m, mu_new.astype(mu.dtype), nu_new.astype(nu.dtype)

        # Map the hybrid function across the entire PyTree
        results = jax.tree_util.tree_map(
            apply_hybrid, updates, params, 
            state.mano_momentum, state.adam_mu, state.adam_nu
        )
        
        # Unpack the returned PyTree into standard Optax state structures
        new_updates = jax.tree_util.tree_map(lambda x: x[0], results)
        new_m = jax.tree_util.tree_map(lambda x: x[1], results)
        new_mu = jax.tree_util.tree_map(lambda x: x[2], results)
        new_nu = jax.tree_util.tree_map(lambda x: x[3], results)
        
        return new_updates, ManoHybridState(
            count=count_inc, mano_momentum=new_m, adam_mu=new_mu, adam_nu=new_nu
        )
    
    return optax.GradientTransformation(init_fn, update_fn)

@OptimizerConfig.register_subclass("mano")      
@dataclass(frozen=True)       
class ManoConfig(OptimizerConfig):
    """
    MANO optimizer implementation.
    Automatically applies Manifold optimization to 2D matrices 
    and Adam-style adaptive moments to 1D vectors.
    """

    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    max_grad_norm: float | None = 1.0
    update_rms_clip: float | None = 1.0

    def build(self, num_train_steps):
        def _optimizer(learning_rate):
            components = []

            if self.max_grad_norm:
                components.append(optax.clip_by_global_norm(self.max_grad_norm))

            components.append(scale_by_mano_hybrid(
                mano_momentum_decay=0.95,
                mano_weight_decay=self.weight_decay,
                adam_b1=self.beta1,
                adam_b2=self.beta2,
                adam_eps=self.epsilon
            ))

            if self.update_rms_clip:
                components.append(optax.clip_by_block_rms(self.update_rms_clip))

            if self.weight_decay > 0:
                components.append(optax.add_decayed_weights(self.weight_decay, self.build_weight_decay_mask()))

            # The negative sign applies the update (subtracting the gradient)
            components.append(optax.scale(-learning_rate))
            return optax.chain(*components)

        return optax.inject_hyperparams(_optimizer)(learning_rate=self.lr_scheduler(num_train_steps))
