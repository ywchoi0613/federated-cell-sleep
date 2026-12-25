"""LSTM training and prediction for the twelve cells.

Each training call starts a fresh optimizer. Explicit permutation seeds
control minibatch order. Aggregation accumulates in float64 before casting
back to the original dtype. FedRep keeps the output layer private.
"""
import numpy as np


def mix_seed(*parts):
    """Combine integer identifiers into a deterministic 32-bit seed."""
    h = 1469598103934665603
    for p in parts:
        h ^= int(p) & 0xFFFFFFFFFFFF
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return int(h % (2 ** 31 - 1))


class TorchLSTMBackend:
    name = "torch_lstm"

    def __init__(self, hidden=64, layers=2, seq_len=6, threads=1, optimizer="adam", **_):
        import torch

        self.torch = torch
        self.hidden = hidden
        self.layers = layers
        self.seq_len = seq_len
        self.optimizer = optimizer
        torch.set_num_threads(threads)

    def _net(self):
        torch = self.torch
        nn = torch.nn

        class LSTMNet(nn.Module):
            def __init__(self, hidden, layers):
                super().__init__()
                self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=layers,
                                    batch_first=True)
                self.fc = nn.Linear(hidden, 1)

            def forward(self, x):  # x: (B, seq_len)
                out, _ = self.lstm(x.unsqueeze(-1))
                return self.fc(out[:, -1, :]).squeeze(-1)

        return LSTMNet(self.hidden, self.layers)

    def _copy(self, net):
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    def init_state(self, seed):
        self.torch.manual_seed(int(seed))
        return self._copy(self._net())

    def train(self, state, X, y, epochs, batch_size, lr, order_seeds):
        torch = self.torch
        net = self._net()
        net.load_state_dict(state)
        net.train()
        if self.optimizer == "adam":  # Start a fresh optimizer for each call.
            opt = torch.optim.Adam(net.parameters(), lr=lr)
        elif self.optimizer == "sgd":
            opt = torch.optim.SGD(net.parameters(), lr=lr)
        else:
            raise ValueError("unknown optimizer: %s" % self.optimizer)
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        for e in range(epochs):
            perm = np.random.RandomState(order_seeds[e]).permutation(len(X))
            for s in range(0, len(X), batch_size):
                idx = torch.from_numpy(perm[s:s + batch_size])
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        return self._copy(net)

    head_keys = ("fc.weight", "fc.bias")

    def loss_grad(self, state, X, y):
        """Return minibatch MSE and gradients, reusing the network allocation."""
        torch = self.torch
        if getattr(self, "_gnet", None) is None:
            self._gnet = self._net()
            self._gnet.train()
        net = self._gnet
        with torch.no_grad():
            for name, p in net.named_parameters():
                p.copy_(state[name])
        net.zero_grad(set_to_none=True)
        out = net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
        loss = torch.nn.functional.mse_loss(out, torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)))
        loss.backward()
        return float(loss.item()), {name: p.grad.detach().clone() for name, p in net.named_parameters()}

    def predict(self, state, X):
        torch = self.torch
        net = self._net()
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            out = net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
        return out.numpy().astype(np.float64)

    def average(self, states, weights):
        wsum = float(sum(weights))
        out = {}
        for k in states[0]:
            acc = sum(float(wt) * s[k].double() for s, wt in zip(states, weights)) / wsum
            out[k] = acc.to(states[0][k].dtype)
        return out

    def save(self, obj, path):
        self.torch.save(obj, path)

    def load(self, path):
        try:
            return self.torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # Older PyTorch versions lack the weights_only parameter.
            return self.torch.load(path, map_location="cpu")

    def max_abs_diff(self, a, b):
        return max(float((a[k].double() - b[k].double()).abs().max()) for k in a)


def make_backend(cfg):
    m = cfg["model"]
    seq_len = int(m["closeness"]) + int(m["period"])
    if m["backend"] == "torch_lstm":
        return TorchLSTMBackend(hidden=m["hidden"], layers=m["layers"], seq_len=seq_len,
                                optimizer=m.get("optimizer", "adam"))
    raise ValueError("unknown backend: %s" % m["backend"])


def predict_cells(be, states, X, mn, mx):
    """Predict with each cell model and convert predictions back to fractions of C."""
    out = np.zeros((X.shape[0], X.shape[1]))
    for k, st in enumerate(states):
        p = be.predict(st, X[:, k])
        out[:, k] = np.maximum(0.0, p * (mx[k] - mn[k]) + mn[k])
    return out
