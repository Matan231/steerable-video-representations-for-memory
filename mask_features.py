# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Video-token feature forward adapted from GenCeption WanModel.__call__.

Uses the original model's modules and preserves auxiliary tokens within attention;
returns only internal video tokens before any perception output projection.
"""
import jax
import jax.numpy as jnp
from flax import nnx


def encode_features(self, hidden_states, timestep, encoder_hidden_states):
    encoder_hidden_states_image = None
    batch_size, _, num_frames, height, width = hidden_states.shape
    _, p_h, p_w = self.config.patch_size
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    # Transpose from [B, C, T, H, W] to [B, T, H, W, C] for patch embedding.
    hidden_states = jnp.transpose(hidden_states, (0, 2, 3, 4, 1))
    rotary_emb = self.rope(hidden_states)

    # Apply 3D patch embedding.
    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = jax.lax.collapse(hidden_states, 1, -1)
    video_token_num = hidden_states.shape[1]

    # ---- Prepare learnable tokens ----
    # Token1: 2D keypoints.
    learnable_token1 = self.learnable_token1_proj(
        jnp.zeros(self.token1_shape, dtype=jnp.float32)
    )
    if self.config.token1_num_frames_rope == 0:
      learnable_hw_rope1 = jnp.array(
          [[[[post_patch_height / 2, post_patch_width / 2]]]],
          dtype=jnp.float32,
      )
      token_rope_emb1 = self.token1_rope(
          latent_frames=num_frames,
          latent_height=height,
          latent_width=width,
          learnable_tokens=learnable_token1,
          learnable_hw_rope=learnable_hw_rope1,
      )
    else:
      token_rope_emb1 = self.token1_rope(
          latent_frames=num_frames,
          latent_height=height,
          latent_width=width,
          learnable_tokens=learnable_token1,
          learnable_hw_rope=self.learnable_hw_rope1,
      )

    # Token2: 3D keypoints.
    learnable_token2 = self.learnable_token2_proj(
        jnp.zeros(self.token2_shape, dtype=jnp.float32)
    )
    if self.config.token2_num_frames_rope == 0:
      learnable_hw_rope2 = jnp.array(
          [[[[post_patch_height / 2, post_patch_width / 2]]]],
          dtype=jnp.float32,
      )
      token_rope_emb2 = self.token2_rope(
          latent_frames=num_frames,
          latent_height=height,
          latent_width=width,
          learnable_tokens=learnable_token2,
          learnable_hw_rope=learnable_hw_rope2,
      )
    else:
      token_rope_emb2 = self.token2_rope(
          latent_frames=num_frames,
          latent_height=height,
          latent_width=width,
          learnable_tokens=learnable_token2,
          learnable_hw_rope=self.learnable_hw_rope2,
      )

    # Concatenate RoPE for video + token1 + token2.
    rotary_emb = jnp.concatenate(
        [rotary_emb, token_rope_emb1, token_rope_emb2], axis=2
    )

    # Flatten and repeat learnable tokens for the batch.
    learnable_token1 = jax.lax.collapse(learnable_token1, 1, -1)
    learnable_token1 = jnp.repeat(
        learnable_token1, repeats=batch_size, axis=0
    )

    learnable_token2 = jax.lax.collapse(learnable_token2, 1, -1)
    learnable_token2 = jnp.repeat(
        learnable_token2, repeats=batch_size, axis=0
    )

    # Concatenate video tokens + learnable tokens.
    hidden_states = jnp.concatenate(
        [hidden_states, learnable_token1, learnable_token2], axis=1
    )

    # ---- Condition embeddings ----
    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = (
        self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image
        )
    )
    timestep_proj = timestep_proj.reshape(timestep_proj.shape[0], 6, -1)

    if encoder_hidden_states_image is not None:
      raise NotImplementedError('Image-to-video is not yet implemented.')

    # ---- Transformer blocks via nnx.scan ----
    def scan_fn(carry, block):
      hidden_states, encoder_hidden_states, timestep_proj, rotary_emb = carry
      hidden_states = block(
          hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
      )
      return (hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

    initial_carry = (
        hidden_states,
        encoder_hidden_states,
        timestep_proj,
        rotary_emb,
    )
    final_carry = nnx.scan(
        scan_fn,
        length=self.num_layers,
        in_axes=(nnx.Carry, 0),
        out_axes=nnx.Carry,
    )(initial_carry, self.blocks)

    hidden_states = final_carry[0]
    return hidden_states[:, :video_token_num, :]
