"""Strict-sense Physics-Informed MLP for OCB prediction (colatitude form).

Implements the PINN-style loss of Raissi et al. (2019) adapted to the
Expanding-Contracting Polar Cap (ECPC) paradigm of Cowley & Lockwood
(1992) and Milan et al. (2007). In the ECPC picture the polar-cap flux
:math:`F_{\\text{PC}}` obeys, to leading order,

.. math::
    \\frac{d F_{\\text{PC}}}{dt} \\;=\\; \\Phi_{\\text{day}}
            \\;-\\; \\Phi_{\\text{night}}
            \\;\\approx\\; \\alpha \\cdot \\text{Newell}
            \\;-\\; \\beta \\cdot \\text{AE},

with :math:`\\alpha, \\beta \\ge 0`. We want to impose this on the OCB
observations, but the raw ``ocb_mlat`` target is hemisphere-signed
(+65..+78 deg in the north, -65..-78 deg in the south), which makes the
sign of ``d(ocb_mlat)/dt`` a bookkeeping artefact of the coordinate
convention rather than a physics statement. To isolate the physics we
train in **magnetic colatitude** instead:

.. math::
    \\theta \\;\\equiv\\; 90^{\\circ} - |\\mathrm{MLat}|
           \\;=\\; 90^{\\circ} - s \\cdot \\mathrm{MLat},

where :math:`s = \\pm 1` is the sector's hemisphere sign. In this
coordinate :math:`\\theta` is non-negative everywhere, increases as the
OCB moves equatorward (cap expands) and decreases as it moves poleward
(cap contracts). The ECPC residual then becomes hemisphere-invariant:

.. math::
    \\mathcal{L}_{\\text{ECPC}} \\;=\\;
        \\Big\\| \\frac{d\\,\\widehat{\\theta}}{dt}
                - (\\alpha \\cdot \\text{Newell}
                   - \\beta \\cdot \\text{AE})
        \\Big\\|_2^2,

with a single, physically interpretable :math:`(\\alpha, \\beta)` pair
across all sectors. A soft non-negativity penalty keeps both
coefficients in the physically admissible half-plane. The total loss is
:math:`\\mathcal{L}_{\\text{Huber}} + \\lambda\\,\\mathcal{L}_{\\text{ECPC}}`.

At ``predict`` time we re-attach the hemisphere sign so the external
RMSE metric is computed against raw ``ocb_mlat`` (same scale as every
other model in the pipeline):

.. math::
    \\widehat{\\mathrm{MLat}} \\;=\\; s \\cdot (90^{\\circ}
                                                 - \\widehat{\\theta}).

The module is GPU-ready: ``call`` and ``train_step`` are pure
TensorFlow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.losses import Huber
    from tensorflow.keras.optimizers import Adam
    _TF_AVAILABLE = True
except Exception:
    _TF_AVAILABLE = False


@dataclass
class ECPCConstrainedMLPConfig:
    feature_columns: Sequence[str] = field(default_factory=tuple)
    hidden_sizes: Sequence[int] = (128, 64, 32)
    lambda_physics: float = 1e-3
    batch_size: int = 1024
    epochs: int = 80
    learning_rate: float = 1e-3
    newell_feature: str = "Newell_Coupling"
    ae_feature: str = "5-M_AE_nT"
    random_state: int = 42
    # Hemisphere sign is supplied explicitly. +1 for the three Northern
    # sectors, -1 for the three Southern sectors. If not set, the fit
    # method infers it from ``sign(mean(y_train))``.
    hemisphere_sign: Optional[int] = None
    # Target coordinate used internally. "colatitude" trains on
    # theta = 90 - s*y and predicts back to signed MLat (default, and
    # the only physically interpretable choice). "raw" trains directly
    # on signed MLat (legacy behaviour; retained for ablation).
    target_coordinate: str = "colatitude"


class ECPCConstrainedMLP:
    """Keras MLP with a differentiable, hemisphere-invariant ECPC loss.

    Internally trains on magnetic colatitude :math:`\\theta = 90 - s\\,y`
    so that the learned :math:`(\\alpha, \\beta)` are directly
    comparable across hemispheres. Externally behaves like every other
    regressor in the pipeline: ``fit`` takes raw signed ``ocb_mlat``
    targets, ``predict`` returns raw signed ``ocb_mlat`` estimates.
    """

    def __init__(self, config: ECPCConstrainedMLPConfig):
        if not _TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for the PIML MLP.")
        self.config = config
        self.model_: Optional[tf.keras.Model] = None
        self.alpha_ = None
        self.beta_ = None
        self.hemisphere_sign_: Optional[int] = None
        self.history_: Optional[Dict[str, list]] = None

    def _build(self, n_features: int) -> tf.keras.Model:
        cfg = self.config
        inputs = Input(shape=(n_features,))
        x = inputs
        for h in cfg.hidden_sizes:
            x = Dense(h, activation="relu")(x)
        # Output layer has no activation; for target_coordinate="colatitude"
        # the learned range is ~10-25 deg (positive) and for "raw" it is
        # signed. Either way a linear head is the right choice.
        outputs = Dense(1, name="ocb_target")(x)
        model = Model(inputs=inputs, outputs=outputs, name="ECPC_MLP")
        return model

    def _infer_hemisphere(self, y: np.ndarray) -> int:
        cfg = self.config
        if cfg.hemisphere_sign in (-1, 1):
            return int(cfg.hemisphere_sign)
        mean_y = float(np.nanmean(y))
        # Default to +1 if the mean is exactly zero (shouldn't happen for
        # real OCB data).
        return -1 if mean_y < 0 else 1

    def _to_internal(self, y: np.ndarray, sign: int) -> np.ndarray:
        """Transform raw MLat target to the internal training coordinate."""
        if self.config.target_coordinate == "colatitude":
            # theta = 90 - s*y. s*y = |y| for per-sector data, so theta >= 0.
            return 90.0 - float(sign) * y
        return y

    def _to_external(self, y_internal: np.ndarray, sign: int) -> np.ndarray:
        """Inverse of ``_to_internal`` — go back to signed MLat."""
        if self.config.target_coordinate == "colatitude":
            return float(sign) * (90.0 - y_internal)
        return y_internal

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "ECPCConstrainedMLP":
        cfg = self.config
        feature_columns = list(cfg.feature_columns)
        if cfg.newell_feature not in feature_columns or cfg.ae_feature not in feature_columns:
            raise ValueError(
                f"ECPC MLP requires {cfg.newell_feature!r} and "
                f"{cfg.ae_feature!r} in feature_columns."
            )
        newell_idx = feature_columns.index(cfg.newell_feature)
        ae_idx = feature_columns.index(cfg.ae_feature)

        tf.random.set_seed(cfg.random_state)
        np.random.seed(cfg.random_state)

        self.hemisphere_sign_ = self._infer_hemisphere(y)

        self.model_ = self._build(X.shape[1])
        optimizer = Adam(learning_rate=cfg.learning_rate)
        huber = Huber(delta=1.0)

        alpha_var = tf.Variable(1.0, dtype=tf.float32, trainable=True, name="alpha")
        beta_var = tf.Variable(1.0, dtype=tf.float32, trainable=True, name="beta")

        X32 = X.astype(np.float32)
        y_internal = self._to_internal(y, self.hemisphere_sign_).astype(np.float32).reshape(-1, 1)
        newell = X32[:, newell_idx:newell_idx + 1]
        ae = X32[:, ae_idx:ae_idx + 1]

        ds = tf.data.Dataset.from_tensor_slices((X32, y_internal, newell, ae)) \
                            .shuffle(4096, seed=cfg.random_state) \
                            .batch(cfg.batch_size) \
                            .prefetch(tf.data.AUTOTUNE)

        history = {"loss": [], "data_loss": [], "physics_loss": [], "alpha": [], "beta": []}

        @tf.function
        def train_step(xb, yb, nb, aeb):
            with tf.GradientTape() as tape:
                y_pred = self.model_(xb, training=True)
                data_loss = huber(yb, y_pred)
                # Finite-difference surrogate of d(theta)/dt via adjacent
                # mini-batch samples. With colatitude targets the physics
                # loss has hemisphere-invariant signs: Newell (source)
                # drives +d(theta)/dt, AE (sink) drives -d(theta)/dt, so
                # both learned coefficients should converge to non-negative
                # values under the ECPC picture.
                if tf.shape(xb)[0] > 1:
                    d_target = y_pred[1:] - y_pred[:-1]
                    drive = alpha_var * nb[1:] - beta_var * aeb[1:]
                    phys_loss = tf.reduce_mean(tf.square(d_target - drive))
                else:
                    phys_loss = tf.constant(0.0, dtype=tf.float32)
                # Soft non-negativity penalty keeps (alpha, beta) in the
                # physically admissible half-plane.
                penalty = tf.nn.relu(-alpha_var) ** 2 + tf.nn.relu(-beta_var) ** 2
                total = data_loss + cfg.lambda_physics * phys_loss + 1e-2 * penalty
            variables = self.model_.trainable_variables + [alpha_var, beta_var]
            grads = tape.gradient(total, variables)
            optimizer.apply_gradients(zip(grads, variables))
            return total, data_loss, phys_loss

        for epoch in range(cfg.epochs):
            batch_losses = []
            for xb, yb, nb, aeb in ds:
                total, data_loss, phys_loss = train_step(xb, yb, nb, aeb)
                batch_losses.append((float(total), float(data_loss), float(phys_loss)))
            agg = np.mean(batch_losses, axis=0)
            history["loss"].append(float(agg[0]))
            history["data_loss"].append(float(agg[1]))
            history["physics_loss"].append(float(agg[2]))
            history["alpha"].append(float(alpha_var.numpy()))
            history["beta"].append(float(beta_var.numpy()))

        self.alpha_ = float(alpha_var.numpy())
        self.beta_ = float(beta_var.numpy())
        self.history_ = history
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PIML MLP is not fitted.")
        sign = int(self.hemisphere_sign_ or 1)
        X32 = np.asarray(X, dtype=np.float32)
        y_internal = self.model_.predict(X32, verbose=0).flatten()
        return self._to_external(y_internal, sign)

    @property
    def ecpc_coefficients_(self) -> Dict[str, float]:
        """Learned ECPC coefficients.

        When ``target_coordinate == "colatitude"`` these are the
        hemisphere-invariant, physically interpretable coefficients:
        ``alpha`` is the efficiency with which Newell coupling expands
        the polar cap and ``beta`` is the efficiency with which AE-indexed
        nightside activity closes it. Both should be non-negative under
        the ECPC picture. When ``target_coordinate == "raw"`` the
        coefficients depend on hemisphere sign and should be interpreted
        accordingly.
        """
        return {
            "alpha": float(self.alpha_ or 0.0),
            "beta": float(self.beta_ or 0.0),
            "hemisphere_sign": int(self.hemisphere_sign_ or 1),
            "target_coordinate": str(self.config.target_coordinate),
        }
