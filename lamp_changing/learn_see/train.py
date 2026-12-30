"""A small network that finds the neck of the lamp in one picture of the left gripper camera.
train.py PICTURES OUT EPOCHS [WIDE]        train.py test PICTURES NETWORK

It says where the neck is as seen from the camera, how the lamp hangs, whether the neck is visible, and how sure it is. Two
things are kept for the test: the last gardens, and one kind of shade that it never sees while it learns. A few other
gardens only tell how far off it is, because on what it has learned from it seems better than it is.

If it is stopped, the same command goes on after the last finished epoch. It uses a graphics card if there is one."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

UNSEEN_KIND = 3  # the globe, see KINDS in pictures.py
TEST_GARDENS, CHECK_GARDENS = 0.12, 0.06  # the last ones, and those before them
VISIBLE = 50  # pixels of the neck
BATCH, RATE = 128, 2e-3


def load(folder):
    """pictures, labels, kinds of shades and numbers of the gardens"""
    files = [np.load(file) for file in sorted(Path(folder).rglob("*.npz"))]
    gardens = np.concatenate([[int(Path(z.fid.name).stem)] * len(z["ends"]) for z in files])
    pictures, k = torch.empty((len(gardens), 3, 120, 160), dtype=torch.uint8), 0
    for z in files:
        jpg, start = z["jpg"], 0
        for end in z["ends"]:
            picture = cv2.imdecode(jpg[start:end], cv2.IMREAD_COLOR)[..., ::-1].copy()
            pictures[k], start, k = torch.from_numpy(picture).permute(2, 0, 1), end, k + 1
    labels, kinds = (np.concatenate([z[n] for z in files]) for n in ("labels", "kinds"))
    return pictures, torch.from_numpy(labels), kinds, gardens


def split(kinds, gardens):
    """which pictures are for learning, for checking how sure it is, for the test, and for the test with the unseen shade"""
    names = np.unique(gardens)
    test, check = (names[int(len(names) * (1 - x))] for x in (TEST_GARDENS, TEST_GARDENS + CHECK_GARDENS))
    new, late = kinds == UNSEEN_KIND, gardens >= test
    parts = ~new & (gardens < check), ~new & (gardens >= check) & ~late, ~new & late, new & late
    return [torch.from_numpy(np.flatnonzero(x)) for x in parts]


def goals(labels):
    """what the network should say: direction (2) and distance of the neck, direction of the lamp (2)"""
    ahead = labels[:, 2].clamp(min=0.05)
    return torch.stack(
        [labels[:, 0] / ahead, labels[:, 1] / ahead, torch.log(ahead / 0.2), labels[:, 3], labels[:, 5]], 1
    )


def neck(says):
    """the place of the neck in m, as seen from the camera"""
    ahead = 0.2 * torch.exp(says[:, 2])
    return torch.stack([says[:, 0] * ahead, says[:, 1] * ahead, ahead], 1)


class See(nn.Module):
    def __init__(self, wide=24):
        super().__init__()

        def step(a, b, stride):
            return [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]

        w = wide
        self.body = nn.Sequential(
            *step(3, w, 2), *step(w, 2 * w, 2), *step(2 * w, 2 * w, 1), *step(2 * w, 4 * w, 2),
            *step(4 * w, 4 * w, 1), *step(4 * w, 4 * w, 1),
        )  # fmt: skip
        self.maps = nn.Conv2d(4 * w, 32, 1)  # each map looks for one thing, and tells where in the picture it is
        self.deep = nn.Sequential(*step(4 * w, 6 * w, 2), *step(6 * w, 6 * w, 2), nn.AdaptiveAvgPool2d((2, 3)))
        self.register_buffer("doubt", torch.zeros(5))  # how much less sure it should be than it believes, see be_honest
        self.head = nn.Sequential(nn.Linear(64 + 36 * w, 192), nn.ReLU(inplace=True), nn.Linear(192, 11))

    def forward(self, x):
        """5 values as in goals(), 5 logarithms of how far off they may be, and whether the neck is visible"""
        x = self.body(x.float() / 127.5 - 1)
        maps = self.maps(x)
        high, wide = maps.shape[2:]
        where = maps.flatten(2).softmax(2).view_as(maps)
        down = torch.linspace(-1, 1, high, device=x.device)
        side = torch.linspace(-1, 1, wide, device=x.device)
        places = torch.cat([(where.sum(2) * side).sum(2), (where.sum(3) * down).sum(2)], 1)
        out = self.head(torch.cat([places, self.deep(x).flatten(1)], 1))
        return out[:, :5], out[:, 5:10].clamp(-6, 2) + self.doubt, out[:, 10]


def loss(out, goal, visible):
    says, unsure, seen = out
    wrong = 0.5 * ((says - goal) / unsure.exp()) ** 2 + unsure
    wrong = wrong * unsure.detach().exp() ** 0.5  # otherwise it gives up on the difficult ones
    return (wrong.sum(1) * visible).sum() / visible.sum() + nn.functional.binary_cross_entropy_with_logits(
        seen, visible
    )


def run(net, pictures, which):
    net.eval()
    device = next(net.parameters()).device
    with torch.no_grad():
        parts = [net(pictures[i].to(device)) for i in which.split(512)]
    return [torch.cat([p[k] for p in parts]).cpu() for k in range(3)]


def be_honest(net, out, labels):
    """corrects how sure the network is, so that it is right in 68% of the pictures that it did not learn from"""
    visible = labels[:, 7] > VISIBLE
    off = torch.log((out[0] - goals(labels)).abs().clamp(min=1e-6)) - out[1]
    net.doubt += off[visible].quantile(0.68, dim=0).to(net.doubt.device)


def report(name, out, labels):
    """how far off is the camera, and how far the lidar in the same moments?"""
    says, unsure, seen = out
    true, visible = labels[:, :3], labels[:, 7] > VISIBLE
    camera, lidar = (1000 * (x - true) for x in (neck(says), labels[:, 8:11]))
    hidden = f"{(seen[~visible] > 0).float().mean():.0%} of {(~visible).sum()} hidden ones" if (~visible).any() else "-"
    print(
        f"{name}: {len(true)} pictures. Says visible: {(seen[visible] > 0).float().mean():.1%} right, wrongly for {hidden}"
    )
    for low, high in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.6)):
        i = visible & (labels[:, 15] >= low) & (labels[:, 15] < high) & labels[:, 8].isfinite()
        if i.sum() < 20:
            continue
        text = f"  hand to neck {100 * low:2.0f}-{100 * high:2.0f} cm ({i.sum():4d})"
        for who, x in (("camera", camera[i]), ("lidar", lidar[i])):
            far = x.norm(dim=1)
            side, up, ahead = x.abs().median(0).values
            text += f" | {who}: {far.median():5.1f} mm, worst 10% over {far.quantile(0.9):5.1f}"
            text += f" (sideways {side:.1f}, up {up:.1f}, ahead {ahead:.1f})"
        print(text)
    inside = ((says - goals(labels)).abs() < unsure.exp())[visible].float().mean(0)
    print("  within what it says it may be off (68% would be right):", " ".join(f"{x:.0%}" for x in inside), flush=True)


def mixed(x, y):
    """the same picture, but mirrored, brighter or darker, or with something in front of it"""
    n, device = len(x), x.device
    turned = torch.rand(n, device=device) < 0.5  # the gripper looks the same in a mirror
    x = torch.where(turned[:, None, None, None], x.flip(3), x).float()
    y = torch.where(turned[:, None], y * torch.tensor([-1.0, 1, 1, -1, 1], device=device), y)
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=device)) * (0.85 + 0.3 * torch.rand(n, 3, 1, 1, device=device))
    middle = 120 * torch.rand(n, 1, 1, device=device), 160 * torch.rand(n, 1, 1, device=device)
    half, there = 4 + 14 * torch.rand(n, 1, 1, device=device), torch.rand(n, 1, 1, device=device) < 0.3
    down, side = torch.arange(120, device=device)[None, :, None], torch.arange(160, device=device)[None, None]
    cover = there & ((down - middle[0]).abs() < half) & ((side - middle[1]).abs() < half)
    return torch.where(cover[:, None], 255 * torch.rand(n, 3, 1, 1, device=device), x).clamp(0, 255), y


def learn(pictures, labels, parts, out, epochs, wide):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net, which, check = See(wide).to(device, memory_format=torch.channels_last), parts[0], parts[1]
    half = device == "cpu" and torch.backends.cpu.get_cpu_capability() == "AVX512"  # twice as fast there
    goal, visible = goals(labels).to(device), (labels[:, 7] > VISIBLE).float().to(device)
    if device == "cuda":
        pictures = pictures.to(device)  # they fit on the card, and copying them would take most of the time
    count = len(which) // BATCH
    adam = torch.optim.AdamW(net.parameters(), RATE, weight_decay=1e-2)
    pace = torch.optim.lr_scheduler.OneCycleLR(adam, RATE, total_steps=epochs * count, pct_start=0.15)
    saved, first = Path(out).with_suffix(".unfinished.pt"), 0
    if saved.exists():
        old = torch.load(saved, map_location=device, weights_only=True)
        if (old["epochs"], old["wide"], old["count"]) == (epochs, wide, count):
            net.load_state_dict(old["net"]), adam.load_state_dict(old["adam"]), pace.load_state_dict(old["pace"])
            first = old["epoch"]
    weights = sum(p.numel() for p in net.parameters())
    print(f"{len(which)} pictures, {weights} weights, on {device}, starts after epoch {first}", flush=True)
    begin = time.time()
    for epoch in range(first, epochs):
        net.train()
        for i in which[torch.randperm(len(which))][: count * BATCH].split(BATCH):
            i = i.to(pictures.device)
            x, y = mixed(pictures[i].to(device), goal[i])
            with torch.autocast("cpu", torch.bfloat16, enabled=half):
                says = net(x.contiguous(memory_format=torch.channels_last))
            wrong = loss([part.float() for part in says], y, visible[i])
            adam.zero_grad()
            wrong.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            adam.step(), pace.step()
        says = run(net, pictures, check)[0]
        far = 1000 * (neck(says) - labels[check, :3]).norm(dim=1)[labels[check, 7] > VISIBLE]
        print(f"epoch {epoch + 1} of {epochs}, {time.time() - begin:.0f} s, {far.median():.1f} mm off", flush=True)
        state = dict(net=net.state_dict(), adam=adam.state_dict(), pace=pace.state_dict())
        torch.save(dict(**state, epoch=epoch + 1, epochs=epochs, wide=wide, count=count), f"{saved}.new")
        Path(f"{saved}.new").replace(saved)  # so that a stop while saving does no harm
    be_honest(net, run(net, pictures, check), labels[check])
    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, wide=wide), out)
    return net


def read(file):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    net = See(saved["wide"])
    net.load_state_dict(saved["net"])
    return net.eval()


if __name__ == "__main__":
    test = sys.argv[1] == "test"
    pictures, labels, kinds, gardens = load(sys.argv[2 if test else 1])
    parts = split(kinds, gardens)
    if test:
        net = read(sys.argv[3])
    else:
        net = learn(pictures, labels, parts, sys.argv[2], int(sys.argv[3]), int((sys.argv[4:] or [24])[0]))
    report("new gardens", run(net, pictures, parts[2]), labels[parts[2]])
    report("new gardens and a new kind of shade", run(net, pictures, parts[3]), labels[parts[3]])
