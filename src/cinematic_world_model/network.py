"""Eight observed poses -> 59 recurrent blocks of 8. No access to future end states."""

import torch as T
from torch import nn
from torch.nn import functional as F

S = [12, 14, 0.55, 0.5, 0.12, 3.2, 40, 40, 40, 40] * 2 + [
    0.035,
    0.02,
    0.02,
    0.025,
    0.025,
]


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "split":
            self.fate = nn.Sequential(
                nn.Linear(4, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
        self.register_buffer("scale", T.tensor(S))
        self.register_buffer("event", T.tensor([250.0, 1000.0, 500.0]))
        self.register_buffer("cent", T.tensor([0.3875, 0.215, 30000.0, 15000.0, 0.5]))
        self.register_buffer("span", T.tensor([0.0065, 0.075, 11000.0, 4000.0, 0.5]))
        self.register_buffer("loc", T.tensor([25, 5, 1, 1, 1, 1, 70, 70, 70, 70.0]))
        t = T.arange(1, 60).float() / 59
        z = t[:, None] * T.arange(1, 9) * T.pi
        self.register_buffer("clock", T.cat([t[:, None], z.cos(), z.sin()], 1))
        self.embed = nn.Linear(24, 48)
        self.attn = (
            nn.MultiheadAttention(48, 4, batch_first=True) if mode != "flat" else None
        )
        self.encode = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 64))
        self.cell = nn.GRU(81, 160, batch_first=True)
        self.head = nn.Sequential(nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 224))

    def forward(self, h, p):
        # A and B, curb and roof material tokens. Ignore all interval force labels.
        n = len(h)
        if self.mode in ("factor", "split"):
            # Fork the world with no curb, then a curb but neutral roof, then all parameters.
            base = p.clone()
            base[:, 1:4] = self.cent[1:4]
            free = base.clone()
            free[:, 4] = 0
            p = T.cat([free, base, p])
            h = h.repeat(3, 1, 1)
        b = len(h)
        u = (p - self.cent) / self.span
        v = (h[:, -1, :20] - h[:, 0, :20]) / 7
        cars = T.cat([h[:, -1, :20].view(b, 2, 10) / self.loc, v.view(b, 2, 10)], -1)
        e = T.eye(4, device=p.device)[None].expand(b, -1, -1)
        a = T.cat(
            [cars, F.pad(u[:, 4:5, None], (0, 19)), F.pad(u[:, None, 1:4], (0, 17))], 1
        )
        a = T.cat([a[:, :, 0:19], F.pad(u[:, 0:1, None], (0, 0, 0, 3)), e], 2)
        if self.mode == "split":
            # Learn an outcome latent only from parameters, with a neutral prefix.
            aux = self.fate(u[2 * n :, :4])
            self.logit = aux
            a[2 * n :, 3, 4] = 4 * T.tanh(aux[:, 0] / 3)
        a = self.embed(a)
        if self.attn is not None:
            a = a + self.attn(a, a, a, need_weights=False)[0]
        code = self.encode(a.flatten(1))
        f = self.cell(
            T.cat(
                [code[:, None].expand(-1, 59, -1), self.clock[None].expand(b, -1, -1)],
                2,
            )
        )[0]
        o = self.head(f).reshape(b, 472, 28)
        # Correct inertial extrapolation by integrating learned velocity residuals.
        pose = h[:, 7:8, :20] + (
            v[:, None] + o[:, :, :20] * self.scale[:20] / 120
        ).cumsum(1)
        ev = o[:, :, 25:] - 3
        damage = F.relu(o[:, :, 20:25]) * self.scale[20:] / 10
        if self.mode in ("factor", "split"):
            free, trip, full = o.chunk(3)
            side = free[:, :, 25:26] - 3
            curb = trip[:, :, 26:27] - 3
            roof = trip[:, :, 27:] - 3
            curb = T.where(p[n : 2 * n, 4, None, None] > 0, curb, -20.0)
            touched = F.pad((curb > 0).float().cumsum(1)[:, :-1] > 0, (0, 0, 1, 0))
            roof = T.where(touched, roof, -20.0)
            landed = F.pad((roof > 0).float().cumsum(1)[:, :-1] > 0, (0, 0, 1, 0))
            # Integrate velocity from the applicable branch, not three absolute poses.
            pose = h[:n, 7:8, :20] + (
                v[:n, None]
                + T.cat(
                    [
                        T.where(
                            landed,
                            full[:, :, :10],
                            T.where(touched, trip[:, :, :10], free[:, :, :10]),
                        ),
                        free[:, :, 10:20],
                    ],
                    2,
                )
                * self.scale[:20]
                / 120
            ).cumsum(1)
            ev = T.cat([side, curb, T.where(landed, full[:, :, 27:] - 3, roof)], 2)
            damage = (
                F.softplus(T.cat([free[:, :, 20:21], full[:, :, 21:25]], 2) * 3 - 3)
                * self.scale[20:]
                / 10
            )
            h = h[:n]
        if self.mode in ("memory", "factor", "split"):
            hit = (ev > 0).to(o.dtype)
            gate = (hit - ev.sigmoid()).detach() + ev.sigmoid()
            gate = F.pad(gate[:, :-1], (0, 0, 1, 0))
            damage = damage * T.cat(
                [gate[:, :, :1], gate[:, :, 2:].expand(-1, -1, 4)], 2
            )
        return T.cat([pose, h[:, 7:8, 20:25] + damage.cumsum(1)], 2), ev
