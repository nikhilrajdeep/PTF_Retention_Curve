"""
ivg_reference.py -- the original PyTorch code of the IVG models, used only by the tests.

InverseIVGPTF, ivg_theta and ivg_log10k are copied unchanged from the training
notebook (IVG_<inputs>_Optuna.ipynb, section 4).  Only the imports, the constants
from section 1, `FEATURES` as a per-model setting and the loader are added.
"""
import json
import math
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THETA_S_MIN, THETA_S_MAX = 0., 1.
N_MIN, N_MAX = 1., 10.
IVG_TAU = 0.5
KSAT_MIN, KSAT_MAX = 1.e-4, 1.e6
EPS = 1.0e-12
IVG_INIT_THETA_R = 0.007
IVG_INIT_THETA_S = 0.4073
IVG_INIT_ALPHA = 0.02413
IVG_INIT_N = 3.108
IVG_INIT_KSAT = 499.2
FEATURES = []                     # set by load_members before a network is built


# =============================================================================
# 4. DNN + IVG SWRC + IVG-MUALEM K(h)
#    NUMERICALLY STABLE LOG-SPACE IMPLEMENTATION
# =============================================================================

def _logit_from_fraction(value: float, low: float, high: float) -> float:
    """Inverse sigmoid for bounded output initialization."""
    p = (float(value) - float(low)) / (float(high) - float(low))
    p = min(max(p, 1.0e-5), 1.0 - 1.0e-5)
    return math.log(p / (1.0 - p))


class InverseIVGPTF(nn.Module):
    def __init__(
        self,
        hidden: int,
        layers: int,
        activation: str,
        dropout: float
    ):
        super().__init__()

        acts = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "silu": nn.SiLU,
            "sigmoid": nn.Sigmoid,
        }
        if activation not in acts:
            raise ValueError(
                f"Unknown activation={activation}. Available: {list(acts)}"
            )
        act = acts[activation]

        modules = []
        previous = len(FEATURES)
        for _ in range(layers):
            linear = nn.Linear(previous, hidden)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules += [linear, act()]
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
            previous = hidden

        self.encoder = nn.Sequential(*modules)

        # Five learned outputs. The first controls 20*theta_r/theta_s.
        self.head = nn.Linear(previous, 5)
        nn.init.xavier_uniform_(self.head.weight, gain=0.10)
        init_bias = [
            _logit_from_fraction(20*IVG_INIT_THETA_R/IVG_INIT_THETA_S,0.,1.),
            _logit_from_fraction(IVG_INIT_THETA_S,0.,1.),
            _logit_from_fraction(IVG_INIT_ALPHA,0.,1.),
            _logit_from_fraction(IVG_INIT_N, N_MIN, N_MAX),
            _logit_from_fraction(
                math.log10(IVG_INIT_KSAT),
                math.log10(KSAT_MIN),
                math.log10(KSAT_MAX)
            ),
        ]
        with torch.no_grad():
            self.head.bias.copy_(
                torch.tensor(init_bias, dtype=self.head.bias.dtype)
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw = self.head(self.encoder(x))

        # Strictly interior values, including at numerically saturated logits.
        eps = torch.finfo(raw.dtype).eps
        u = torch.sigmoid(raw[:,:4]).clamp(1.e-12,1.-2.*eps)
        theta_s = u[:,1:2]
        theta_r = (theta_s/20.)*u[:,0:1]
        alpha = u[:,2:3]
        log10_alpha = torch.log10(alpha)
        n = 1.+9.*u[:,3:4].clamp_min(eps)
        m = 1.0 - 1.0 / n

        log10_ksat = (
            math.log10(KSAT_MIN)
            + (math.log10(KSAT_MAX) - math.log10(KSAT_MIN))
            * torch.sigmoid(raw[:, 4:5])
        )
        ksat = torch.exp(log10_ksat * math.log(10.0))

        tau = torch.full_like(n, IVG_TAU)

        return {
            "theta_r": theta_r,
            "theta_s": theta_s,
            "alpha": alpha,
            "log10_alpha": log10_alpha,
            "n": n,
            "m": m,
            "log10_ksat": log10_ksat,
            "ksat": ksat,
            "tau": tau,
        }


# =============================================================================
# NUMERICALLY STABLE CONSTRAINED VG BUILDING BLOCKS
# =============================================================================
def _vg_log_components(
    alpha: torch.Tensor,
    n: torch.Tensor,
    pf: torch.Tensor
):
    """
    For h=10^pF cm and m=1-1/n, return:
        log(Se),
        log(1 - Se^(1/m)),
        m

    Se = [1 + (alpha*h)^n]^(-m)
    """
    log_alpha_h = torch.log(alpha.clamp_min(EPS)) + pf * math.log(10.0)
    x = n * log_alpha_h

    # u = Se^(1/m) = 1/(1+exp(x))
    log_u = F.logsigmoid(-x)
    log_one_minus_u = F.logsigmoid(x)

    m = (1.0 - 1.0 / n).clamp_min(1.0e-6)
    log_se = m * log_u
    return log_se, log_one_minus_u, m


def classical_vg_se(
    params: Dict[str, torch.Tensor],
    pf: torch.Tensor
) -> torch.Tensor:
    log_se, _, _ = _vg_log_components(params["alpha"], params["n"], pf)
    return torch.exp(log_se).clamp(EPS, 1.0)


def ivg_theta(params, pf):
    """Eq. 6 using positive suction in cm, with pF capped at 6.8."""
    p = pf.clamp_max(6.8)
    n, a = params["n"], params["alpha"]
    s, r = params["theta_s"], params["theta_r"]
    z = -(1.-1./n)*F.softplus(n*(a.log()+math.log(10.)*p))
    return (s+(s-r*math.log(10.)*(6.8-p))*torch.expm1(z)).clamp(0.,1.)


def ivg_log10k(params, pf):
    """IvG–Mualem, Eq. 9 with fixed tau=0.5. No inverse root solver in autograd.
    D=1-S grows with pF after clipping. Sum dD/h from the dry end,
    then add the partial cell between the requested head and next knot.
    Finite-grid approximation matches Fit_IVG.py. Double precision avoids
    cancellation of small wet-end increments. pF input shape [soils, heads].
    """
    n,a,r,s = [params[k].double() for k in ("n","alpha","theta_r","theta_s")]
    g = torch.linspace(-10.,6.8,421,dtype=n.dtype,device=n.device)[None,:]
    p = pf.double().clamp(-10.,6.8)
    p = torch.broadcast_tensors(n,p)[1]
    ln10 = math.log(10.)
    def deficit(t):
        z = -(1.-1./n)*F.softplus(n*(a.log()+ln10*t),threshold=40.)
        return ((s-r*ln10*(6.8-t))*(-torch.expm1(z))/(s-r)).clamp(0.,1.)
    d = deficit(g)
    area = torch.diff(d,dim=1)*torch.exp(-.5*ln10*(g[:,1:]+g[:,:-1]))
    area = torch.cat([area,(1.-d[:,-1:])*10.**-6.8],dim=1)
    tail = area.flip(1).cumsum(1).flip(1)
    j = ((p+10.)*25.).floor().long().add(1).clamp(1,420)
    x = deficit(p)
    num = tail.gather(1,j)+(d.gather(1,j)-x).clamp_min(0.)*torch.exp(-.5*ln10*(g[0,j]+p))
    ratio = (num/tail[:,:1].clamp_min(1.e-100)).clamp(1.e-30,1.)
    lk = params["log10_ksat"]+IVG_TAU*(1.-x).clamp_min(1.e-30).log10()+2.*ratio.log10()
    return lk.clamp_min(-60.).to(params["n"].dtype)


# =============================================================================
# Loader for the tests
# =============================================================================
def load_members(run_dir: Path):
    """-> (features, scaler, [networks]) of one exported IVG run."""
    global FEATURES
    run_dir = Path(run_dir)
    FEATURES = json.loads((run_dir / "model_config.json").read_text())["features"]
    cfg = json.loads((run_dir / "best_hyperparameters.json").read_text())["config"]
    nets = []
    for f in sorted((run_dir / "ensemble_models").glob("ivg_paper_member_*.pt")):
        net = InverseIVGPTF(int(cfg["hidden"]), int(cfg["layers"]),
                            str(cfg["activation"]), float(cfg["dropout"]))
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["state_dict"])
        nets.append(net.eval())
    return list(FEATURES), joblib.load(run_dir / "input_scaler.joblib"), nets


@torch.no_grad()
def predict_members(run_dir: Path, X, pf):
    """theta (M,N,P), log10K (M,N,P) and parameters {name: (M,N)}."""
    _, scaler, nets = load_members(run_dir)
    x = torch.tensor(scaler.transform(np.asarray(X, np.float32)), dtype=torch.float32)
    q = torch.tensor(np.asarray(pf), dtype=torch.float32).view(1, -1).expand(len(x), -1)
    out = [net(x) for net in nets]
    return (np.stack([ivg_theta(p, q).numpy() for p in out]),
            np.stack([ivg_log10k(p, q).numpy() for p in out]),
            {k: np.stack([p[k].numpy()[:, 0] for p in out]) for k in out[0]})
