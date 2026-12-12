"""Watch a checkpoint play one full game against the heuristic bots and write an HTML replay.

Usage:
    ./py tools/watch_agent.py                                   # latest BC->PPO agent, seed 1
    ./py tools/watch_agent.py --seed 7 --checkpoint data/checkpoints/bc/bc.pt
    ./py tools/watch_agent.py --greedy                          # argmax play (diagnostic)

Writes data/replays/<checkpoint>_seed<N>.html and prints a one-line summary per round.
Seat 0 is the agent; the other 7 seats are full-strength heuristic bots (no idle rounds,
no league seats), the same lobby as the benchmark.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tft_rl.cli._common import ensure_patch_path, pick_device, resolve
from tft_rl.cli.train_ppo import build_trainer
from tft_rl.constants import (
    ACT_BUY, ACT_EQUIP, ACT_LEVEL, ACT_MOVE, ACT_PASS, ACT_PICK_AUG, ACT_REROLL_AUG, ACT_ROLL,
    ACT_SELL, BOARD_COLS, BOARD_ROWS, DST_BENCH,
)
from tft_rl.data_pipeline.feature_extractor import unflatten_obs
from tft_rl.sim.masking import DST_OWNED_OFFSET, ITEM_OFFSET, SHOP_OFFSET
from tft_rl.sim.micro_tft_env import sell_value
from tft_rl.sim.vec_env import _mask_dict, make_env


# --------------------------------------------------------------------------------------------
# State snapshots (plain dicts, so the HTML writer never touches the live env)
# --------------------------------------------------------------------------------------------
class Namer:
    def __init__(self, patch: Any) -> None:
        self.patch = patch
        self.trait_name = {t.api_name: t.name for t in patch.traits}
        self.trait_idx = {t.api_name: i for i, t in enumerate(patch.traits)}

    def champ(self, idx: int) -> str:
        return self.patch.champions[idx].name

    def cost(self, idx: int) -> int:
        return int(self.patch.champions[idx].cost)

    def item(self, idx: int) -> str:
        return self.patch.items[idx].name if idx >= 0 else ""

    def aug(self, idx: int) -> str:
        return self.patch.augments[idx].name if idx >= 0 else "?"

    def unit(self, u: Any) -> dict:
        return {"name": self.champ(u.champ_idx), "cost": self.cost(u.champ_idx), "star": u.star,
                "items": [self.item(i) for i in u.items]}

    def traits(self, p: Any) -> list[dict]:
        """Trait counts as the simulator computes them (every board unit counts, + emblems)."""
        counts: dict[int, int] = {}
        for _, u in p.board_units():
            for api in self.patch.champions[u.champ_idx].traits:
                if api in self.trait_idx:
                    t = self.trait_idx[api]
                    counts[t] = counts.get(t, 0) + 1
        for t, extra in p.extra_traits.items():
            if extra > 0:
                counts[t] = counts.get(t, 0) + int(extra)
        out = []
        for t, n in counts.items():
            bps = self.patch.traits[t].breakpoints
            reached = sum(1 for bp in bps if n >= bp)
            nxt = bps[reached] if reached < len(bps) else None
            out.append({"name": self.patch.traits[t].name, "count": n, "tier": reached,
                        "next": nxt, "bps": bps})
        out.sort(key=lambda d: (-d["tier"], -d["count"], d["name"]))
        return out


def snapshot_player(env: Any, nm: Namer, pid: int) -> dict:
    p = env.players[pid]
    if pid == 0:
        who = "Agent"
    else:
        bot = env.bots.get(pid)
        who = f"Bot {pid} · {bot.name}" if bot is not None else f"Bot {pid}"
    return {
        "pid": pid, "who": who, "hp": max(0.0, float(p.hp)), "alive": p.alive, "gold": p.gold,
        "level": p.level, "xp": p.xp, "xp_next": p.xp_to_next(), "streak": p.streak,
        "board": [{"hex": i, **nm.unit(u)} for i, u in p.board_units()],
        "bench": [nm.unit(u) for _, u in p.bench_units()],
        "items": [nm.item(i) for i in p.item_bench if i >= 0],
        "traits": nm.traits(p),
        "augments": [nm.aug(a) for a in p.augments],
        "placement": p.placement,
    }


def shop_of(env: Any, nm: Namer, pid: int = 0) -> list[dict | None]:
    return [None if s.empty else {"name": nm.champ(s.champ_idx), "cost": s.cost}
            for s in env.players[pid].shop]


def hex_label(h: int) -> str:
    return f"hàng {h // BOARD_COLS + 1}, cột {h % BOARD_COLS + 1}"


def unit_label(u: dict) -> str:
    return f"{u['name']} {u['star']}★"


def describe_before(env: Any, nm: Namer, action: tuple[int, int, int]) -> dict:
    """Human description of an action, read from the state *before* it is applied."""
    t, src, dst = action
    p = env.players[0]
    d: dict[str, Any] = {"type": t}
    if t == ACT_PASS:
        d["text"] = "Kết thúc lượt chuẩn bị"
    elif t == ACT_LEVEL:
        d["text"] = "Mua XP (−4 vàng)"
    elif t == ACT_ROLL:
        d["text"] = "Roll shop (−2 vàng)"
    elif t == ACT_BUY:
        slot = p.shop[src - SHOP_OFFSET]
        d["text"] = f"Mua {nm.champ(slot.champ_idx)} (−{slot.cost} vàng)"
        d["cost"] = slot.cost
    elif t == ACT_SELL:
        u = p.unit_by_index(src)
        d["text"] = f"Bán {unit_label(nm.unit(u))} (+{sell_value(nm.cost(u.champ_idx), u.star)} vàng)"
    elif t == ACT_MOVE:
        on_board, pos = p.owned_location(src)
        u = p.board[pos] if on_board else p.bench[pos]
        name = unit_label(nm.unit(u))
        if on_board and dst == DST_BENCH:
            d["text"] = f"Rút {name} về hàng chờ"
        elif on_board:
            other = p.board[dst]
            swap = f" (đổi chỗ với {nm.champ(other.champ_idx)})" if other is not None else ""
            d["text"] = f"Dời {name}: {hex_label(pos)} → {hex_label(dst)}{swap}"
        else:
            other = p.board[dst]
            swap = f", thay {nm.champ(other.champ_idx)} xuống hàng chờ" if other is not None else ""
            d["text"] = f"Đưa {name} lên sân ({hex_label(dst)}){swap}"
    elif t == ACT_EQUIP:
        item = p.item_bench[src - ITEM_OFFSET]
        u = p.unit_by_index(dst - DST_OWNED_OFFSET)
        d["text"] = f"Gắn {nm.item(item)} cho {unit_label(nm.unit(u))}"
    elif t in ACT_PICK_AUG:
        k = ACT_PICK_AUG.index(t)
        d["text"] = f"Chọn lõi: {nm.aug(p.aug_options[k])}"
        d["options"] = [nm.aug(a) for a in p.aug_options if a >= 0]
    elif t in ACT_REROLL_AUG:
        k = ACT_REROLL_AUG.index(t)
        d["old"] = nm.aug(p.aug_options[k])
        d["k"] = k
        d["text"] = f"Đổi lõi {d['old']}"
    return d


# --------------------------------------------------------------------------------------------
# Game loop
# --------------------------------------------------------------------------------------------
def play(ckpt: str, seed: int, device: str, greedy: bool) -> dict:
    cfg = resolve(argparse.Namespace(config="configs/default.yaml", overrides=[], device=device, seed=seed))
    dev = pick_device(device)
    trainer = build_trainer(cfg, dev, pretrained=False)
    trainer.load(ckpt)
    model = trainer.model.eval()
    env_cfg = cfg.env.model_copy(update={"league_fraction": 0.0, "n_envs": 1, "bot_idle_prob": 0.0})
    env = make_env(cfg.model_copy(update={"env": env_cfg}), ensure_patch_path(cfg),
                   trainer.surrogate_path, seed)
    nm = Namer(env.patch)

    # snapshot all 8 boards right before each combat (eliminations clear them afterwards)
    pre_combat: dict[str, Any] = {}
    orig_combat = env._resolve_combat

    def hooked_combat() -> dict:
        pre_combat["lobby"] = [snapshot_player(env, nm, pid) for pid in range(env.n_players)]
        return orig_combat()

    env._resolve_combat = hooked_combat  # type: ignore[method-assign]

    def new_round() -> dict:
        p = env.players[0]
        return {
            "label": f"{env.stage}-{env.round_in_stage}", "stage": env.stage,
            "start": {"hp": p.hp, "gold": p.gold, "level": p.level, "xp": p.xp,
                      "xp_next": p.xp_to_next(), "streak": p.streak},
            "shop": shop_of(env, nm),
            "aug_options": [nm.aug(a) for a in p.aug_options if a >= 0],
            "actions": [],
        }

    obs = env.obs_flat(0)
    hidden = torch.zeros(1, cfg.model.d_model, device=dev)
    is_new = True
    rounds: list[dict] = []
    cur = new_round()
    steps = 0
    while not env.done and steps < 20_000:
        masks = _mask_dict(env)
        with torch.no_grad():
            obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev)
                     for k, v in unflatten_obs(obs[None].astype(np.float32)).items()}
            a_t, a_s, a_d, logp, hidden, _v = model.act(
                obs_t, hidden, torch.tensor([float(is_new)], device=dev),
                torch.from_numpy(masks["type_mask"][None]).to(dev),
                torch.from_numpy(masks["src_mask"][None]).to(dev),
                torch.from_numpy(masks["dst_mask"][None]).to(dev),
                deterministic=greedy,
            )
        action = (int(a_t[0]), int(a_s[0]), int(a_d[0]))
        desc = describe_before(env, nm, action)
        desc["prob"] = float(torch.exp(logp[0].float()))
        gold_before = env.players[0].gold
        obs, _r, done, info = env.step(action)
        steps += 1
        p = env.players[0]
        round_ended = bool(info.get("is_new_round")) or done
        if not round_ended:  # the round's end applies income, so only report mid-round effects
            if action[0] == ACT_ROLL:
                desc["shop"] = shop_of(env, nm)
            if action[0] == ACT_LEVEL:
                desc["text"] += f" → cấp {p.level} ({p.xp}/{p.xp_to_next()} XP)"
            if action[0] in ACT_REROLL_AUG:
                desc["text"] += f" → {nm.aug(p.aug_options[desc['k']])}"
            desc["gold_after"] = p.gold
        else:
            desc["gold_after"] = gold_before
        if info.get("star_ups"):
            desc["text"] += "  ⭐ nâng sao!"
        cur["actions"].append(desc)
        if round_ended:
            cur["lobby"] = pre_combat.pop("lobby", None) or [
                snapshot_player(env, nm, pid) for pid in range(env.n_players)]
            cur["agent"] = cur["lobby"][0]
            win = info.get("combat_win")
            cur["combat"] = {"win": win, "hp_lost": float(info.get("hp_lost", 0.0))}
            cur["hp_after"] = [max(0.0, float(q.hp)) if q.alive or q.placement is None else 0.0
                               for q in env.players]
            cur["capped"] = env.cfg.max_actions_per_prep <= len(cur["actions"]) \
                and cur["actions"][-1]["type"] != ACT_PASS
            rounds.append(cur)
            if not done:
                cur = new_round()
        is_new = bool(info.get("is_new_round"))

    # players still alive when the agent is out have no placement yet: rank them by HP
    final = sorted(
        ({"who": snapshot_player(env, nm, q.player_id)["who"], "placement": q.placement,
          "hp": max(0.0, float(q.hp))} for q in env.players),
        key=lambda d: (d["placement"] or 0, -d["hp"]))
    return {
        "checkpoint": ckpt, "seed": seed, "mode": "greedy" if greedy else "sampled",
        "set": f"{env.patch.set_name} ({env.patch.patch})",
        "placement": env.players[0].placement, "rounds": rounds, "final": final,
        "players": [snapshot_player(env, nm, pid)["who"] for pid in range(env.n_players)],
    }


# --------------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------------
E = html.escape
COST_CLASS = {1: "c1", 2: "c2", 3: "c3", 4: "c4", 5: "c5"}


def chip(u: dict | None, small: bool = False) -> str:
    if u is None:
        return '<span class="chip empty">—</span>'
    stars = "★" * u.get("star", 0)
    items = "".join(f'<i class="it" title="{E(i)}">{E(i[:2])}</i>' for i in u.get("items", []))
    star_html = f'<b class="st s{u.get("star", 1)}">{stars}</b>' if stars else ""
    cost = f'<span class="cost">{u["cost"]}</span>'
    return (f'<span class="chip {COST_CLASS.get(u["cost"], "c1")}{" sm" if small else ""}" '
            f'title="{E(u["name"])} · {u["cost"]} vàng{(" · " + ", ".join(u.get("items", []))) if u.get("items") else ""}">'
            f'{star_html}{E(u["name"])}{cost}{items}</span>')


def board_html(pl: dict) -> str:
    by_hex = {u["hex"]: u for u in pl["board"]}
    rows = []
    for r in range(BOARD_ROWS):
        cells = []
        for q in range(BOARD_COLS):
            u = by_hex.get(r * BOARD_COLS + q)
            cells.append(f'<td>{chip(u, small=True) if u else ""}</td>')
        off = " off" if r % 2 else ""
        rows.append(f'<tr class="hexrow{off}"><th>{r + 1}</th>{"".join(cells)}</tr>')
    bench = " ".join(chip(u, small=True) for u in pl["bench"]) or '<span class="muted">trống</span>'
    items = ", ".join(E(i) for i in pl["items"]) or '<span class="muted">không</span>'
    return (f'<div class="boardwrap"><div class="side muted">↑ phía đối thủ</div>'
            f'<table class="board">{"".join(rows)}</table>'
            f'<div class="kv"><span class="k">Hàng chờ</span> {bench}</div>'
            f'<div class="kv"><span class="k">Đồ chưa gắn</span> {items}</div></div>')


def traits_html(traits: list[dict], limit: int = 99) -> str:
    out = []
    for t in traits[:limit]:
        if t["tier"] > 0:
            nxt = f"/{t['next']}" if t["next"] else " (tối đa)"
            out.append(f'<span class="trait on t{min(t["tier"], 3)}" title="mốc: {t["bps"]}">'
                       f'{E(t["name"])} {t["count"]}{nxt}</span>')
        else:
            out.append(f'<span class="trait" title="mốc: {t["bps"]}">{E(t["name"])} {t["count"]}/{t["bps"][0]}</span>')
    return " ".join(out) or '<span class="muted">chưa có</span>'


def shop_html(shop: list[dict | None]) -> str:
    return " ".join(chip(s) for s in shop)


def lobby_html(lobby: list[dict], hp_after: list[float]) -> str:
    rows = []
    for pl, hp2 in sorted(zip(lobby, hp_after), key=lambda z: -z[1]):
        if not pl["alive"]:
            continue
        cls = ' class="me"' if pl["pid"] == 0 else ""
        stars = sum(u["star"] for u in pl["board"])
        units = " ".join(chip(u, small=True) for u in sorted(pl["board"], key=lambda u: (-u["cost"], u["name"])))
        lost = pl["hp"] - hp2
        lost_s = f' <span class="neg">−{lost:.0f}</span>' if lost > 0 else ""
        rows.append(
            f'<tr{cls}><td>{E(pl["who"])}</td><td class="num">{hp2:.0f}{lost_s}</td><td class="num">{pl["level"]}</td>'
            f'<td class="num">{pl["gold"]}</td><td class="num">{len(pl["board"])} / {stars}★</td>'
            f'<td>{traits_html(pl["traits"], 4)}</td><td>{units}</td></tr>')
    return ('<table class="lobby"><thead><tr><th>Người chơi</th><th>Máu</th><th>Cấp</th><th>Vàng</th>'
            '<th>Tướng / sao</th><th>Tộc hệ chính</th><th>Đội hình</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def hp_chart(game: dict) -> str:
    rounds = game["rounds"]
    n = len(rounds)
    W, H, L, R, T, B = 900, 260, 40, 70, 14, 30
    pw, ph = W - L - R, H - T - B

    def x(i: int) -> float:
        return L + (pw * i / max(1, n - 1))

    def y(hp: float) -> float:
        return T + ph * (1 - hp / 100)

    series = []
    for pid in range(8):
        pts = [(x(i), y(r["hp_after"][pid])) for i, r in enumerate(rounds)]
        # stop the line once the player is out
        cut = next((i for i, r in enumerate(rounds) if r["hp_after"][pid] <= 0), None)
        if cut is not None:
            pts = pts[:cut + 1]
        series.append((pid, pts))
    grid = "".join(
        f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
        f'<text x="{L - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>'
        for v in (0, 25, 50, 75, 100))
    xt = "".join(
        f'<text x="{x(i):.1f}" y="{H - 8}" class="tick" text-anchor="middle">{r["label"]}</text>'
        for i, r in enumerate(rounds) if r["label"].endswith("-1"))
    lines = []
    for pid, pts in sorted(series, key=lambda s: s[0] == 0):  # agent drawn last (on top)
        d = " ".join(f"{'M' if k == 0 else 'L'}{px:.1f},{py:.1f}" for k, (px, py) in enumerate(pts))
        lines.append(f'<path d="{d}" class="{"agent" if pid == 0 else "bot"}"/>')
    ax, ay = series[0][1][-1]
    end_label = f'<text x="{ax + 8:.1f}" y="{ay + 4:.1f}" class="dlabel">Agent</text>'
    data = json.dumps({"labels": [r["label"] for r in rounds],
                       "hp": [r["hp_after"] for r in rounds], "who": game["players"]})
    return f'''
<div class="chartcard">
  <div class="charthead"><h2>Máu của 8 người chơi sau mỗi vòng</h2>
    <div class="legend"><span><i class="sw agent"></i>Agent</span><span><i class="sw bot"></i>7 bot</span></div></div>
  <div class="chartbox">
  <svg id="hp" viewBox="0 0 {W} {H}" role="img" aria-label="Biểu đồ máu theo vòng">
    {grid}<line x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="axis"/>{xt}
    {"".join(lines)}{end_label}
    <line id="cross" y1="{T}" y2="{T + ph}" class="cross" style="display:none"/>
    <rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="transparent" id="hit"/>
  </svg>
  <div id="tip" class="tip" style="display:none"></div>
  </div>
</div>
<script>
(() => {{
  const D = {data}; const n = D.labels.length;
  const svg = document.getElementById('hp'), hit = document.getElementById('hit'),
        cross = document.getElementById('cross'), tip = document.getElementById('tip');
  const L = {L}, pw = {pw};
  hit.addEventListener('mousemove', ev => {{
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const i = Math.max(0, Math.min(n - 1, Math.round((p.x - L) / pw * (n - 1))));
    const cx = L + pw * i / Math.max(1, n - 1);
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.style.display = '';
    const rows = D.hp[i].map((h, k) => [h, k]).sort((a, b) => b[0] - a[0])
      .map(([h, k]) => `<div class="${{k === 0 ? 'me' : ''}}"><span>${{D.who[k]}}</span><b>${{h > 0 ? Math.round(h) : 'bị loại'}}</b></div>`).join('');
    tip.innerHTML = `<div class="tiphead">Vòng ${{D.labels[i]}}</div>` + rows;
    tip.style.display = '';
    const box = svg.getBoundingClientRect(), sx = box.width / {W};
    let left = cx * sx + 14; if (left + 230 > box.width) left = cx * sx - 244;
    tip.style.left = left + 'px'; tip.style.top = '8px';
  }});
  hit.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; cross.style.display = 'none'; }});
}})();
</script>'''


def round_html(r: dict) -> str:
    s = r["start"]
    ag = r["agent"]
    c = r["combat"]
    if c["win"] is None:
        badge = '<span class="badge neutral">Vòng lính (không đấu người)</span>'
    elif c["win"]:
        badge = '<span class="badge win">✔ Thắng giao tranh</span>'
    else:
        badge = f'<span class="badge loss">✘ Thua giao tranh · −{c["hp_lost"]:.0f} máu</span>'
    streak = f"chuỗi thắng {s['streak']}" if s["streak"] > 0 else (
        f"chuỗi thua {-s['streak']}" if s["streak"] < 0 else "không chuỗi")
    acts = []
    actions: list[dict] = []
    for a in r["actions"]:  # after the agent passes it keeps answering PASS while bots finish
        if a["type"] == ACT_PASS and actions and actions[-1]["type"] == ACT_PASS:
            actions[-1]["n"] = actions[-1].get("n", 1) + 1
            continue
        actions.append(dict(a))
    for a in actions:
        if a.get("n", 1) > 1:
            a["text"] += f" (×{a['n']}, chờ bot xong lượt)"
        extra = ""
        if "shop" in a:
            extra = f'<div class="sub">shop mới: {shop_html(a["shop"])}</div>'
        if "options" in a and len(a["options"]) > 1:
            extra = f'<div class="sub muted">các lựa chọn: {E(" · ".join(a["options"]))}</div>'
        cls = "pass" if a["type"] == ACT_PASS else ""
        acts.append(f'<li class="{cls}"><span class="atext">{E(a["text"])}</span>'
                    f'<span class="meta">còn {a["gold_after"]} vàng · tự tin {"<1%" if a["prob"] < 0.005 else f"{a['prob']:.0%}"}</span>{extra}</li>')
    over = ""
    if len(ag["board"]) > ag["level"]:
        over = (f'<div class="warn">⚠ {len(ag["board"])} tướng trên sân nhưng chỉ cấp {ag["level"]}: '
                'lỗi simulator cho phép vượt giới hạn 1 tướng.</div>')
    capped = over + '<div class="warn">Hết giới hạn 20 hành động mỗi vòng, game tự chuyển vòng.</div>' if r.get("capped") else over
    aug = ""
    if r["aug_options"]:
        aug = f'<div class="kv"><span class="k">Lõi được chọn</span> {E(" · ".join(r["aug_options"]))}</div>'
    augs = ", ".join(E(a) for a in ag["augments"]) or '<span class="muted">chưa có</span>'
    return f'''
<section class="round" id="r{E(r["label"])}">
  <header><h3>Vòng {E(r["label"])}</h3>{badge}</header>
  <div class="stats">
    <span><b>{s["hp"]:.0f}</b> máu</span><span><b>{s["gold"]}</b> vàng đầu vòng</span>
    <span>cấp <b>{s["level"]}</b> ({s["xp"]}/{s["xp_next"]} XP)</span><span>{streak}</span>
  </div>
  <div class="grid2">
    <div>
      <div class="kv"><span class="k">Shop đầu vòng</span> {shop_html(r["shop"])}</div>
      {aug}
      <ol class="acts">{"".join(acts)}</ol>{capped}
    </div>
    <div>
      <div class="kv"><span class="k">Đội hình khi vào giao tranh</span> cấp {ag["level"]} · {len(ag["board"])} tướng · còn {ag["gold"]} vàng</div>
      {board_html(ag)}
      <div class="kv"><span class="k">Tộc hệ</span> {traits_html(ag["traits"])}</div>
      <div class="kv"><span class="k">Lõi</span> {augs}</div>
    </div>
  </div>
  <details><summary>Cả sảnh lúc giao tranh (8 người)</summary>{lobby_html(r["lobby"], r["hp_after"])}</details>
</section>'''


CSS = """
:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--agent:#338ced;
--good:#53c556;--bad:#eb6263;--c1:#7d7d7d;--c2:#11a84a;--c3:#2a7fe0;--c4:#b04fd8;--c5:#e6a92a}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:0}h3{font-size:16px;margin:0}
.muted{color:var(--ink2)}.num{text-align:right;font-variant-numeric:tabular-nums}
.summary{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 18px}
.tile{background:var(--surface);border-radius:10px;padding:10px 14px;min-width:120px}
.tile .v{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums}.tile .l{color:var(--ink2);font-size:12px}
.chartcard{background:var(--surface);border-radius:12px;padding:14px 16px;margin-bottom:18px}
.charthead{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.legend{display:flex;gap:14px;color:var(--ink2);font-size:12px}.sw{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.sw.agent{background:var(--agent)}.sw.bot{background:#6b6b6b}
.chartbox{position:relative}svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}.tick{fill:var(--ink2);font-size:11px}
path.bot{fill:none;stroke:#6b6b6b;stroke-width:1.5;opacity:.8}path.agent{fill:none;stroke:var(--agent);stroke-width:2.5}
.dlabel{fill:var(--ink);font-size:12px;font-weight:600}.cross{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}
.tip{position:absolute;background:#262626;border:1px solid #3a3a3a;border-radius:8px;padding:8px 10px;width:230px;font-size:12px;pointer-events:none;box-shadow:0 4px 16px #0008}
.tip div{display:flex;justify-content:space-between;gap:8px}.tip .me{color:var(--agent);font-weight:600}.tiphead{font-weight:700;margin-bottom:4px}
.nav{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 18px}.nav a{color:var(--ink);text-decoration:none;background:var(--surface);padding:3px 8px;border-radius:6px;font-size:12px;border-left:3px solid transparent}
.nav a.win{border-left-color:var(--good)}.nav a.loss{border-left-color:var(--bad)}
.round{background:var(--surface);border-radius:12px;padding:14px 16px;margin-bottom:14px}
.round header{display:flex;gap:12px;align-items:center;margin-bottom:6px}
.badge{font-size:12px;padding:2px 8px;border-radius:999px;background:#2a2a2a}.badge.win{color:var(--good)}.badge.loss{color:var(--bad)}.badge.neutral{color:var(--ink2)}
.stats{display:flex;flex-wrap:wrap;gap:16px;color:var(--ink2);margin-bottom:10px}.stats b{color:var(--ink)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.kv{margin:6px 0}.k{display:inline-block;color:var(--ink2);font-size:12px;margin-right:6px}
.acts{margin:8px 0 0;padding-left:22px}.acts li{margin:3px 0}.acts li.pass{color:var(--ink2)}
.atext{margin-right:8px}.meta{color:var(--ink2);font-size:11px}.sub{margin:3px 0 4px;font-size:12px}
.warn{color:#fbb315;font-size:12px;margin-top:6px}
.chip{display:inline-flex;align-items:center;gap:4px;border-radius:6px;padding:2px 6px;margin:1px;font-size:12px;background:#262626;border-left:3px solid var(--c1);white-space:nowrap}
.chip.sm{font-size:11px;padding:1px 4px}.chip.empty{color:var(--ink2);border-left-color:transparent}
.chip.c1{border-left-color:var(--c1)}.chip.c2{border-left-color:var(--c2)}.chip.c3{border-left-color:var(--c3)}.chip.c4{border-left-color:var(--c4)}.chip.c5{border-left-color:var(--c5)}
.cost{color:var(--ink2);font-size:10px}.st{font-size:10px;color:#c9c9c9}.st.s2{color:#cfd8e3}.st.s3{color:#e6a92a}
.it{font-style:normal;font-size:9px;background:#3a3a3a;border-radius:3px;padding:0 3px;color:#ddd}
.board{border-collapse:separate;border-spacing:3px;margin:4px 0}.board th{color:var(--ink2);font-size:10px;font-weight:400;padding-right:4px}
.board td{width:76px;height:30px;background:#222;border-radius:6px;text-align:center;vertical-align:middle}
.hexrow.off td:first-of-type{margin-left:20px}.hexrow.off th{padding-right:18px}
.side{font-size:11px}
.trait{display:inline-block;font-size:12px;padding:1px 6px;border-radius:5px;margin:1px;background:#222;color:var(--ink2)}
.trait.on{color:var(--ink);background:#2c2c2c}.trait.t1{box-shadow:inset 3px 0 0 #a0714f}.trait.t2{box-shadow:inset 3px 0 0 #b8c2cc}.trait.t3{box-shadow:inset 3px 0 0 #e6a92a}
details{margin-top:10px}summary{cursor:pointer;color:var(--ink2)}
.lobby{width:100%;border-collapse:collapse;margin-top:8px;font-size:12px}.lobby th,.lobby td{padding:5px 6px;border-bottom:1px solid #2a2a2a;text-align:left;vertical-align:top}
.lobby th{color:var(--ink2);font-weight:500}.lobby tr.me td:first-child{color:var(--agent);font-weight:700}.neg{color:var(--bad);font-size:11px}
.final{width:auto}.final td{padding:3px 10px}
"""


def write_html(game: dict, path: Path) -> None:
    rounds = game["rounds"]
    last = rounds[-1]["agent"]
    wins = sum(1 for r in rounds if r["combat"]["win"])
    fights = sum(1 for r in rounds if r["combat"]["win"] is not None)
    nav = " ".join(
        f'<a href="#r{E(r["label"])}" class="{"" if r["combat"]["win"] is None else ("win" if r["combat"]["win"] else "loss")}">{E(r["label"])}</a>'
        for r in rounds)
    def final_row(f: dict) -> str:
        me = "me" if f["who"] == "Agent" else ""
        place = f"#{f['placement']}" if f["placement"] else "còn sống"
        hp = "" if f["placement"] else f"{f['hp']:.0f} máu"
        return f'<tr class="{me}"><td class="num">{place}</td><td>{E(f["who"])}</td><td class="num muted">{hp}</td></tr>'

    final_rows = "".join(final_row(f) for f in game["final"])
    peak_board = max(rounds, key=lambda r: len(r["agent"]["board"]))["agent"]
    page = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent TFT · seed {game["seed"]} · hạng {game["placement"]}</title><style>{CSS}</style></head>
<body><main>
<h1>Agent chơi một ván TFT giả lập</h1>
<div class="muted">{E(game["set"])} · checkpoint {E(game["checkpoint"])} · seed {game["seed"]} · chế độ {game["mode"]} · ghế 0 = agent, 7 ghế còn lại = bot heuristic</div>
<div class="summary">
  <div class="tile"><div class="v">#{game["placement"]}</div><div class="l">hạng cuối / 8</div></div>
  <div class="tile"><div class="v">{len(rounds)}</div><div class="l">số vòng sống sót</div></div>
  <div class="tile"><div class="v">{wins}/{fights}</div><div class="l">giao tranh thắng</div></div>
  <div class="tile"><div class="v">{last["level"]}</div><div class="l">cấp cuối</div></div>
  <div class="tile"><div class="v">{rounds[-1]["hp_after"][0]:.0f}</div><div class="l">máu cuối</div></div>
</div>
{hp_chart(game)}
<div class="grid2">
<div class="chartcard"><h2>Đội hình mạnh nhất của agent</h2>{board_html(peak_board)}
<div class="kv"><span class="k">Tộc hệ</span> {traits_html(peak_board["traits"])}</div>
<div class="kv"><span class="k">Lõi</span> {", ".join(E(a) for a in peak_board["augments"]) or "—"}</div></div>
<div class="chartcard"><h2>Bảng xếp hạng cuối</h2><table class="lobby final">{final_rows}</table></div>
</div>
<h2 style="margin:6px 0 8px">Từng vòng</h2>
<div class="nav">{nav}</div>
{"".join(round_html(r) for r in rounds)}
<p class="muted">Ghi chú: "tự tin" là xác suất model chọn đúng hành động đó (model bốc thăm theo xác suất).
Tộc hệ được đếm như simulator đang đếm: mỗi tướng trên sân đều tính, kể cả trùng tên.
Mỗi vòng agent có tối đa 20 hành động.</p>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def print_summary(game: dict) -> None:
    for r in game["rounds"]:
        ag, c = r["agent"], r["combat"]
        res = "  —  " if c["win"] is None else ("THẮNG" if c["win"] else f"thua -{c['hp_lost']:.0f}")
        acts = [a["text"].split(" (")[0] for a in r["actions"] if a["type"] != ACT_PASS]
        print(f"{r['label']:>4} | máu {r['start']['hp']:5.0f} vàng {r['start']['gold']:3d} cấp {ag['level']} "
              f"| {len(ag['board'])} tướng | {res:9s} | {len(acts)} hđ: {'; '.join(acts)[:110]}")
    print(f"\nHạng cuối: #{game['placement']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="data/checkpoints/ppo_bc/latest.pt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", default=None, help="default: data/replays/<checkpoint>_seed<N>.html")
    a = ap.parse_args()
    game = play(a.checkpoint, a.seed, a.device, a.greedy)
    stem = Path(a.checkpoint).parent.name + "_" + Path(a.checkpoint).stem
    out = Path(a.out or f"data/replays/{stem}_seed{a.seed}{'_greedy' if a.greedy else ''}.html")
    write_html(game, out)
    print_summary(game)
    print(f"Replay: {out.resolve()}")


if __name__ == "__main__":
    main()
