"""Hybrid contrastive learning network with feature self-attention.

    feature tokenisation -> scaled dot-product self-attention
    -> shared-weight (Siamese) encoder
    -> contrastive loss on pairs + classification head
    -> L_total = alpha * L_contrastive + beta * L_classification
    -> Adam with cosine-annealed learning rate

Implemented with hand-derived backpropagation over NumPy: no torch/TF runtime
is needed to train or serve the model, and the per-feature attention matrix
falls out of the forward pass as an explainability signal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + EPS)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class HybridConfig:
    """Hyper-parameters.

    Defaults are sized for the tabular UPI feature set.
    """

    n_features: int = 20
    token_dim: int = 16          # e - per-feature token embedding width
    hidden_dim: int = 128        # encoder hidden layer
    embed_dim: int = 64          # k - latent embedding size
    head_dim: int = 32           # classification head width
    margin: float = 1.5          # m in the contrastive loss
    alpha: float = 0.5           # weight of L_contrastive
    beta: float = 1.0            # weight of L_classification
    lr_max: float = 3e-3
    lr_min: float = 1e-5
    epochs: int = 60
    batch_size: int = 256
    weight_decay: float = 1e-5
    seed: int = 42
    use_attention: bool = True    # set False to train without attention
    normalize_embeddings: bool = True
    feature_names: list = field(default_factory=list)


class HybridContrastiveAttentionNet:
    """Siamese encoder with feature self-attention, trained with a hybrid
    contrastive + classification objective."""

    def __init__(self, config: HybridConfig):
        self.cfg = config
        rng = np.random.default_rng(config.seed)
        d, e = config.n_features, config.token_dim
        h1, k, hd = config.hidden_dim, config.embed_dim, config.head_dim

        def he(shape, fan_in):
            return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)

        self.P = {
            # feature tokenisation: scalar feature -> e-dim token
            "Wt": he((d, e), 1) * 0.5,
            "Bt": np.zeros((d, e)),
            # attention projections: query / key / value
            "Wq": he((e, e), e),
            "Wk": he((e, e), e),
            "Wv": he((e, e), e),
            # Siamese encoder f_theta
            "W1": he((d * e, h1), d * e),
            "b1": np.zeros(h1),
            "W2": he((h1, k), h1),
            "b2": np.zeros(k),
            # classification head on the learned embedding
            "W3": he((k, hd), k),
            "b3": np.zeros(hd),
            "W4": he((hd, 1), hd),
            "b4": np.zeros(1),
        }
        self._m = {key: np.zeros_like(v) for key, v in self.P.items()}
        self._v = {key: np.zeros_like(v) for key, v in self.P.items()}
        self._t = 0
        self.history = []

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def _forward(self, X, cache=True):
        P, cfg = self.P, self.cfg
        e = cfg.token_dim

        # (1) feature tokenisation -- every feature becomes a token
        T = X[:, :, None] * P["Wt"][None, :, :] + P["Bt"][None, :, :]   # B,d,e

        # (2) scaled dot-product self-attention across features
        if cfg.use_attention:
            Q = T @ P["Wq"]
            K = T @ P["Wk"]
            V = T @ P["Wv"]
            S = (Q @ K.transpose(0, 2, 1)) / np.sqrt(e)                 # B,d,d
            A = _softmax(S, axis=-1)
            O = A @ V
            Z = T + O                                                   # residual
        else:
            # ablation: bypass the attention block entirely
            d = cfg.n_features
            Q = K = V = T
            A = np.broadcast_to(np.eye(d) / d, (T.shape[0], d, d))
            Z = T

        # (3) Siamese encoder -> latent embedding h
        z = Z.reshape(Z.shape[0], -1)
        a1 = z @ P["W1"] + P["b1"]
        r1 = np.maximum(a1, 0.0)
        h = r1 @ P["W2"] + P["b2"]

        # (4) classification head
        a3 = h @ P["W3"] + P["b3"]
        r3 = np.maximum(a3, 0.0)
        logit = r3 @ P["W4"] + P["b4"]
        p = _sigmoid(logit).ravel()

        if not cache:
            return p, h, A
        return dict(X=X, T=T, Q=Q, K=K, V=V, A=A, Z=Z, z=z, a1=a1, r1=r1,
                    h=h, a3=a3, r3=r3, logit=logit, p=p)

    # ------------------------------------------------------------------
    # losses
    # ------------------------------------------------------------------
    def _contrastive(self, h, y, idx_a, idx_b):
        """Pull same-class embeddings together, push others apart.

        Embeddings are L2-normalised first (when configured). Without it, a
        256-dimensional embedding produces pair distances far larger than the
        margin, so ``max(0, m - d)`` is always zero: the repulsion term
        silently dies and only the attraction term acts, which drives the
        representation toward collapse. Normalising bounds the distance to
        [0, 2], which is the regime where a margin of 1.5 is
        meaningful.
        """
        m = self.cfg.margin

        if self.cfg.normalize_embeddings:
            norms = np.sqrt((h ** 2).sum(axis=1, keepdims=True)) + EPS
            u = h / norms
        else:
            norms = None
            u = h

        ua, ub = u[idx_a], u[idx_b]
        diff = ua - ub
        dist = np.sqrt((diff ** 2).sum(axis=1) + EPS)
        same = (y[idx_a] == y[idx_b]).astype(np.float64)

        loss = same * dist ** 2 + (1 - same) * np.maximum(0.0, m - dist) ** 2
        n = max(len(idx_a), 1)

        # gradient wrt the pair difference vector
        g = np.zeros_like(diff)
        pos = same > 0
        g[pos] = 2.0 * diff[pos]
        neg = (~pos) & (dist < m)
        if neg.any():
            coeff = (-2.0 * (m - dist[neg]) / dist[neg])[:, None]
            g[neg] = coeff * diff[neg]
        g /= n

        du = np.zeros_like(u)
        np.add.at(du, idx_a, g)
        np.add.at(du, idx_b, -g)

        if self.cfg.normalize_embeddings:
            # backprop through u = h / ||h||:  dh = (du - (du.u) u) / ||h||
            dh = (du - (du * u).sum(axis=1, keepdims=True) * u) / norms
        else:
            dh = du
        return loss.mean(), dh

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def _backward(self, ctx, y, idx_a, idx_b):
        P, cfg = self.P, self.cfg
        e = cfg.token_dim
        B = ctx["X"].shape[0]
        g = {key: np.zeros_like(v) for key, v in P.items()}

        # --- classification branch (binary cross-entropy) ---------------
        p = np.clip(ctx["p"], EPS, 1 - EPS)
        cls_loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        dlogit = (cfg.beta * (p - y) / B)[:, None]

        g["W4"] = ctx["r3"].T @ dlogit
        g["b4"] = dlogit.sum(0)
        da3 = (dlogit @ P["W4"].T) * (ctx["a3"] > 0)
        g["W3"] = ctx["h"].T @ da3
        g["b3"] = da3.sum(0)
        dh = da3 @ P["W3"].T

        # --- contrastive branch --------------------------------
        con_loss, dh_con = self._contrastive(ctx["h"], y, idx_a, idx_b)
        dh = dh + cfg.alpha * dh_con

        # --- shared encoder ----------------------------------------------
        g["W2"] = ctx["r1"].T @ dh
        g["b2"] = dh.sum(0)
        da1 = (dh @ P["W2"].T) * (ctx["a1"] > 0)
        g["W1"] = ctx["z"].T @ da1
        g["b1"] = da1.sum(0)
        dZ = (da1 @ P["W1"].T).reshape(ctx["Z"].shape)

        # --- attention block ----------------------------------------------
        dT = dZ.copy()                      # residual path
        if cfg.use_attention:
            dO = dZ
            A, V, Q, K, T = ctx["A"], ctx["V"], ctx["Q"], ctx["K"], ctx["T"]

            dA = dO @ V.transpose(0, 2, 1)
            dV = A.transpose(0, 2, 1) @ dO
            dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
            dS = dS / np.sqrt(e)
            dQ = dS @ K
            dK = dS.transpose(0, 2, 1) @ Q

            g["Wq"] = np.einsum("bde,bdf->ef", T, dQ)
            g["Wk"] = np.einsum("bde,bdf->ef", T, dK)
            g["Wv"] = np.einsum("bde,bdf->ef", T, dV)
            dT = dT + dQ @ P["Wq"].T + dK @ P["Wk"].T + dV @ P["Wv"].T

        # --- tokenisation ---------------------------------------------------
        g["Wt"] = np.einsum("bd,bde->de", ctx["X"], dT)
        g["Bt"] = dT.sum(0)

        total = cfg.beta * cls_loss + cfg.alpha * con_loss
        return g, total, cls_loss, con_loss

    # ------------------------------------------------------------------
    # optimisation
    # ------------------------------------------------------------------
    def _adam(self, grads, lr):
        b1, b2, eps = 0.9, 0.999, 1e-8
        self._t += 1
        for key, gk in grads.items():
            gk = gk + self.cfg.weight_decay * self.P[key]
            self._m[key] = b1 * self._m[key] + (1 - b1) * gk
            self._v[key] = b2 * self._v[key] + (1 - b2) * (gk ** 2)
            mh = self._m[key] / (1 - b1 ** self._t)
            vh = self._v[key] / (1 - b2 ** self._t)
            self.P[key] = self.P[key] - lr * mh / (np.sqrt(vh) + eps)

    def _cosine_lr(self, epoch):
        """Cosine annealing schedule."""
        cfg = self.cfg
        return cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (
            1 + np.cos(np.pi * epoch / max(cfg.epochs, 1))
        )

    def fit(self, X, y, X_val=None, y_val=None, verbose=True, patience=12):
        """Train the network.

        When a validation set is supplied the best-AUC weights are kept and
        restored at the end, so a late-training decline never ships.
        """
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)

        best_auc, best_params, best_epoch, stale = -1.0, None, 0, 0

        for epoch in range(cfg.epochs):
            lr = self._cosine_lr(epoch)
            order = rng.permutation(n)
            ep_loss = ep_cls = ep_con = 0.0
            nb = 0

            for start in range(0, n, cfg.batch_size):
                bidx = order[start:start + cfg.batch_size]
                if len(bidx) < 8:
                    continue
                xb, yb = X[bidx], y[bidx]

                # pair construction for contrastive learning
                half = len(bidx) // 2
                perm = rng.permutation(len(bidx))
                idx_a, idx_b = perm[:half], perm[half:2 * half]

                ctx = self._forward(xb)
                grads, loss, cls_l, con_l = self._backward(ctx, yb, idx_a, idx_b)
                self._adam(grads, lr)
                ep_loss += loss
                ep_cls += cls_l
                ep_con += con_l
                nb += 1

            rec = {"epoch": epoch + 1, "lr": float(lr),
                   "loss": float(ep_loss / max(nb, 1)),
                   "cls_loss": float(ep_cls / max(nb, 1)),
                   "con_loss": float(ep_con / max(nb, 1))}
            if X_val is not None:
                rec["val_auc"] = float(roc_auc(y_val, self.predict_proba(X_val)))
            self.history.append(rec)
            if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
                extra = ""
                if X_val is not None:
                    extra = "  val_auc={:.4f}".format(rec["val_auc"])
                print("  epoch {:3d}/{}  loss={:.4f} cls={:.4f} con={:.4f}{}".format(
                    epoch + 1, cfg.epochs, rec["loss"], rec["cls_loss"],
                    rec["con_loss"], extra))

            # --- early stopping on validation AUC ------------------------
            if X_val is not None:
                if rec["val_auc"] > best_auc + 1e-4:
                    best_auc = rec["val_auc"]
                    best_params = {k: v.copy() for k, v in self.P.items()}
                    best_epoch = epoch + 1
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        if verbose:
                            print(f"  early stop at epoch {epoch + 1} "
                                  f"(best val_auc={best_auc:.4f} @ epoch {best_epoch})")
                        break

        if best_params is not None:
            self.P = best_params
            self.best_epoch = best_epoch
            self.best_val_auc = best_auc
            if verbose:
                print(f"  restored best weights from epoch {best_epoch} "
                      f"(val_auc={best_auc:.4f})")
        return self

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        p, _, _ = self._forward(X, cache=False)
        return p

    def embed(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        _, h, _ = self._forward(X, cache=False)
        return h

    def attention_importance(self, X):
        """Per-feature importance = total attention mass each feature token
        receives, averaged over queries. Shape (B, d), rows sum to 1."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        _, _, A = self._forward(X, cache=False)
        imp = A.mean(axis=1)                       # B,d
        return imp / (imp.sum(axis=1, keepdims=True) + EPS)

    def explain(self, x, top_k=5):
        """Return the top-k features driving this prediction."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        imp = self.attention_importance(x)[0]
        names = self.cfg.feature_names or ["f%d" % i for i in range(len(imp))]
        order = np.argsort(imp)[::-1][:top_k]
        return [{"feature": names[i], "weight": float(imp[i]),
                 "value": float(x[0, i])} for i in order]

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, path):
        np.savez_compressed(
            path,
            config=json.dumps(asdict(self.cfg)),
            history=json.dumps(self.history),
            **self.P,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        cfg = HybridConfig(**json.loads(str(data["config"])))
        model = cls(cfg)
        for key in model.P:
            model.P[key] = data[key]
        model.history = json.loads(str(data["history"]))
        return model


# ---------------------------------------------------------------------------
# metrics used by the training script (kept dependency-free)
# ---------------------------------------------------------------------------
def roc_auc(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    n1 = int((y_true == 1).sum())
    n0 = int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
