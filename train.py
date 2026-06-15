"""BC warm-start + masked PPO over a symbolic proof env (prop or pa domain).

Reward is solve minus a per-step cost, so PPO is pushed toward shorter proofs;
the pa domain can add potential-based shaping (--shaping) for cold start.
Training runs entirely on the symbolic env (no Lean in the loop); use the
domain's verify to confirm learned proofs in Lean afterwards. CPU-pinned.
"""
from __future__ import annotations

import argparse
import os
import random

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from domains import DOMAINS, get_domain
from policy import ActorCritic
from solver import bc_dataset, solve
from search import solve_rate, solve_breakdown, replay_tactics


def save_ckpt(policy, path, max_hyps, hidden):
    torch.save({"state_dict": policy.state_dict(), "max_hyps": max_hyps, "hidden": hidden}, path)


def optimal_len(env, gp):
    """BFS-optimal proof length; problems that carry a stored proof (PA gated
    tiers) report it directly, and a stored () (max tier) skips the BFS."""
    actions = getattr(gp, "actions", None)
    if actions is None:
        actions = solve(env, gp)
    return len(actions) if actions else None


def evaluate(policy, problems, env, desc="eval"):
    solved, lengths = 0, []
    for gp in tqdm(problems, desc=desc, leave=False):
        obs = env.reset(gp)
        for _ in range(env.max_steps):
            mask = env.action_mask()
            mt = torch.tensor(mask).unsqueeze(0)
            if not mt.any():
                break
            with torch.no_grad():
                logits, _ = policy(torch.tensor(env.featurize(obs)).unsqueeze(0), mt)
            _, _, term, trunc, _ = env.step(int(logits.argmax(-1)))
            obs = env._obs()
            if term:
                solved += 1
                lengths.append(env.steps)
                break
            if trunc:
                break
    return solved / len(problems), (sum(lengths) / len(lengths) if lengths else float("nan"))


def evaluate_sampled(policy, problems, env, k, rng, desc="eval-sampled"):
    solved, lengths = 0, []
    for gp in tqdm(problems, desc=desc, leave=False):
        best = None
        for _ in range(k):
            obs = env.reset(gp)
            for _ in range(env.max_steps):
                mask = env.action_mask()
                mt = torch.tensor(mask).unsqueeze(0)
                if not mt.any():
                    break
                a, _, _ = policy.act(torch.tensor(env.featurize(obs)).unsqueeze(0), mt)
                _, _, term, trunc, _ = env.step(int(a))
                obs = env._obs()
                if term:
                    best = env.steps if best is None else min(best, env.steps)
                    break
                if trunc:
                    break
        if best is not None:
            solved += 1
            lengths.append(best)
    return solved / len(problems), (sum(lengths) / len(lengths) if lengths else float("nan"))


def bc_train(policy, data, epochs=20, lr=1e-3, bs=128):
    opt = torch.optim.Adam(policy.parameters(), lr)
    feats = torch.tensor(np.stack([d[0] for d in data]))
    masks = torch.tensor([list(d[1]) for d in data])
    acts = torch.tensor([d[2] for d in data])
    for ep in tqdm(range(epochs), desc="BC epochs"):
        perm = torch.randperm(len(acts))
        for i in tqdm(range(0, len(acts), bs), desc=f"BC ep {ep}", leave=False):
            idx = perm[i:i + bs]
            logits, _ = policy(feats[idx], masks[idx])
            loss = F.cross_entropy(logits, acts[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def collect(policy, problems, env, rng, n_episodes, gamma=0.99, lam=0.95):
    feats, masks, acts, logps, rets, advs = [], [], [], [], [], []
    n_solved = 0
    for _ in range(n_episodes):
        obs = env.reset(rng.choice(problems))
        ef, em, ea, elp, ev, er = [], [], [], [], [], []
        solved = False
        while True:
            mask = env.action_mask()
            mt = torch.tensor(mask).unsqueeze(0)
            if not mt.any():
                break
            feat = env.featurize(obs)
            a, lp, v = policy.act(torch.tensor(feat).unsqueeze(0), mt)
            _, r, term, trunc, _ = env.step(int(a))
            ef.append(feat); em.append(mask); ea.append(int(a))
            elp.append(float(lp)); ev.append(float(v)); er.append(r)
            obs = env._obs()
            if term:
                solved = True
                break
            if trunc:
                break
        n_solved += solved
        adv = 0.0
        ea_adv = [0.0] * len(er)
        for t in reversed(range(len(er))):
            next_v = ev[t + 1] if t + 1 < len(ev) else 0.0
            delta = er[t] + gamma * next_v - ev[t]
            adv = delta + gamma * lam * adv
            ea_adv[t] = adv
        feats += ef; masks += em; acts += ea; logps += elp
        advs += ea_adv; rets += [ea_adv[t] + ev[t] for t in range(len(er))]
    return (np.stack(feats), masks, acts, logps, rets, advs,
            n_solved / max(1, n_episodes))


def ppo_update(policy, opt, batch, epochs=4, clip=0.2, c_v=0.5, c_e=0.01, bs=256):
    feats = torch.tensor(batch[0])
    masks = torch.tensor(batch[1])
    acts = torch.tensor(batch[2])
    old_lp = torch.tensor(batch[3], dtype=torch.float32)
    rets = torch.tensor(batch[4], dtype=torch.float32)
    advs = torch.tensor(batch[5], dtype=torch.float32)
    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    n = len(acts)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            lp, ent, v = policy.evaluate_actions(feats[idx], masks[idx], acts[idx])
            ratio = torch.exp(lp - old_lp[idx])
            s1 = ratio * advs[idx]
            s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * advs[idx]
            loss = -torch.min(s1, s2).mean() + c_v * (rets[idx] - v).pow(2).mean() - c_e * ent.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def split_budget(total, k):
    """Split `total` epochs/iterations across k tiers as evenly as possible
    (remainder to the earlier tiers), so the budget is constant whether or not
    curriculum staging is used."""
    return [total // k + (1 if i < total % k else 0) for i in range(k)]


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--domain", choices=list(DOMAINS), default="prop")
    dom = get_domain(pre.parse_known_args()[0].domain)

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_eval", type=int, default=100)
    ap.add_argument("--bc_epochs", type=int, default=20)
    ap.add_argument("--ppo_iters", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--eval_k", type=int, default=16)
    ap.add_argument("--search_budget", type=int, default=300,
                    help="node-expansion budget for policy-guided search eval")
    ap.add_argument("--save_dir", type=str, default=None)
    ap.add_argument("--dump_max_breakdown", action="store_true",
                    help="after PPO, print per-test-problem guided-search solve "
                         "status and induction depth (single vs nested)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shaping", type=float, default=0.0,
                    help="potential-based bonus per closed subgoal (pa only)")
    ap.add_argument("--no_bc", action="store_true",
                    help="skip behavior cloning; train PPO from reward only "
                         "(for the strict end-to-end Peano experiment)")
    ap.add_argument("--warm_start", action="store_true",
                    help="run PPO continuing from the BC-trained weights; "
                         "without it PPO starts from a fresh model")
    ap.add_argument("--curriculum_learning", action="store_true",
                    help="train each method on the selected tiers in difficulty "
                         "order (easiest first) instead of on the pooled mix; the "
                         "epoch/iteration budget is split evenly across tiers")
    for split in ("train", "test"):
        for lvl in dom.levels:
            ap.add_argument(f"--{split}_{lvl}", action="store_true",
                            help=f"include {lvl} problems in the {split} set")
    args = ap.parse_args()

    train_levels = [l for l in dom.levels if getattr(args, f"train_{l}")] or list(dom.default_levels)
    test_levels = [l for l in dom.levels if getattr(args, f"test_{l}")] or list(dom.default_levels)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    env = dom.make_env(shaping=args.shaping)
    train_by_level = dom.sample_by_level(args.n_train, random.Random(args.seed), train_levels)
    train = [gp for lvl in train_levels for gp in train_by_level[lvl]]
    test_by_level = dom.sample_by_level(args.n_eval, random.Random(args.seed + 1), test_levels)
    test = [gp for lvl in test_levels for gp in test_by_level[lvl]]
    opt_lens = [n for gp in test if (n := optimal_len(env, gp)) is not None]
    print(f"domain={dom.name} train={len(train)} ({'+'.join(train_levels)}) "
          f"test={len(test)} ({'+'.join(test_levels)}) "
          f"optimal mean len={np.mean(opt_lens):.2f} (over {len(opt_lens)} BFS-solvable)")

    policy = ActorCritic(env.feature_dim(), env.n_actions, hidden=args.hidden)
    print("untrained  : solve=%.2f len=%.2f" % evaluate(policy, test, env))

    if not args.no_bc:
        data_by_level = {lvl: bc_dataset(train_by_level[lvl], env) for lvl in train_levels}
        n_demos = sum(len(d) for d in data_by_level.values())
        print(f"BC demonstrations: {n_demos} (obs, action) pairs")
        if args.curriculum_learning:
            stages = [(l, e) for l, e in
                      zip(train_levels, split_budget(args.bc_epochs, len(train_levels)))
                      if data_by_level[l]]
            for lvl, ep in stages:
                bc_train(policy, data_by_level[lvl], epochs=ep)
                print(f"after BC[{lvl}] ({ep} ep): solve=%.2f len=%.2f"
                      % evaluate(policy, test, env))
        elif n_demos:
            pooled = [d for lvl in train_levels for d in data_by_level[lvl]]
            bc_train(policy, pooled, epochs=args.bc_epochs)
        print("after BC   : solve=%.2f len=%.2f" % evaluate(policy, test, env))
        print("after BC (search): solve=%.2f len=%.2f exps=%.1f"
              % solve_rate(policy, test, env, node_budget=args.search_budget))
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            save_ckpt(policy, os.path.join(args.save_dir, "bc.pt"), env.max_hyps, args.hidden)
        if not args.warm_start:
            # PPO from scratch: discard BC weights, train a fresh model.
            policy = ActorCritic(env.feature_dim(), env.n_actions, hidden=args.hidden)
            print("PPO from scratch (no warm start)")

    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    if args.curriculum_learning:
        ppo_stages = list(zip(train_levels, split_budget(args.ppo_iters, len(train_levels))))
    else:
        ppo_stages = [(None, args.ppo_iters)]
    it = 0
    for lvl, n_it in ppo_stages:
        pool = train_by_level[lvl] if lvl is not None else train
        tag = f"PPO[{lvl}]" if lvl is not None else "PPO"
        for _ in tqdm(range(n_it), desc=tag):
            batch = collect(policy, pool, env, rng, args.episodes)
            ppo_update(policy, opt, batch)
            it += 1
            if it % 10 == 0:
                sr, ml = evaluate(policy, test, env, desc="PPO eval")
                label = f"[{lvl}] " if lvl is not None else ""
                tqdm.write(f"PPO iter {it:3d} {label}: train_solve={batch[6]:.2f}  test_solve={sr:.2f} len={ml:.2f}")
    print("after PPO  : solve=%.2f len=%.2f" % evaluate(policy, test, env))
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        save_ckpt(policy, os.path.join(args.save_dir, "ppo.pt"), env.max_hyps, args.hidden)
    print("after PPO (search): solve=%.2f len=%.2f exps=%.1f"
          % solve_rate(policy, test, env, node_budget=args.search_budget))
    print("best-of-%d  : solve=%.2f len=%.2f" % (
        (args.eval_k,) + evaluate_sampled(policy, test, env, args.eval_k, rng, desc="best-of-k eval")))

    if args.dump_max_breakdown:
        rows = solve_breakdown(policy, test, env, node_budget=args.search_budget)
        n_single = n_nested = n_unsolved = 0
        print(f"\n=== guided-search breakdown over {len(rows)} test problems "
              f"(budget={args.search_budget}) ===")
        for gp, actions, exps in rows:
            if actions is None:
                n_unsolved += 1
                tag, nind = "UNSOLVED", "-"
            else:
                tacs = replay_tactics(env, gp, actions)
                nind = sum(t.startswith("induction") for t in tacs)
                if nind <= 1:
                    n_single += 1; tag = "single"
                else:
                    n_nested += 1; tag = f"nested({nind})"
            length = ("%d" % len(actions)) if actions else "--"
            print(f"  {tag:11s} len={length:>3}  {gp.signature.lstrip(': ')}")
        solved = n_single + n_nested
        print(f"  --> solved {solved}/{len(rows)}: "
              f"{n_single} single-induction, {n_nested} nested-induction; "
              f"{n_unsolved} unsolved")


if __name__ == "__main__":
    main()
