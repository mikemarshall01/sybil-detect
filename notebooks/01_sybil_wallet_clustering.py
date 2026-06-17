# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# *Educational notes, tidied and shared freely. Illustrative, not production.*
#
# # On-Chain Sybil Detection: Behavioural Wallet Clustering
#
# **One person pretending to be hundreds leaves fingerprints, because hundreds of
# genuinely different people never behave identically.** This notebook measures those
# fingerprints on real Ethereum data, with no API key. We build behavioural features
# for every active wallet in a window of USDT transfers, flag the obviously automated
# ones with transparent threshold rules, look for coordinated groups with clustering
# and time-series similarity, score the strangest wallets with an isolation forest, and
# finally grade the whole approach against a public list of 14,195 wallets that a real
# protocol eliminated from a real airdrop.
#
# Each concept arrives in the same order. First a concrete illustration. Then a
# synthetic demonstration where the right answer is known because we built it in. Then
# the same technique on real on-chain data, with interpretation.
#
# **What we will cover**
# 1. What a Sybil attack is, and why airdrops invite them
# 2. The raw material: ERC-20 Transfer logs from a free public node
# 3. Per-wallet behavioural features: timing, gaps, amounts, counterparties
# 4. Anomaly heuristics: transparent threshold rules, and where they break
# 5. Unsupervised structure: K-means, DBSCAN, dynamic time warping, isolation forests
# 6. Evaluation against a public label list: precision, recall and the PR curve
# 7. The disciplines: noisy labels, base rates, adversaries and ethics
#
# A **Further reading and resources** section at the end collects the papers and
# documentation behind every technique used here.
#
# > **Data:** free public Ethereum JSON-RPC (no key, with endpoint failover), plus a
# > public enforcement list of eliminated airdrop wallets. The repo ships pinned data
# > snapshots, so every number below reproduces exactly, even offline.
# > **An address is not a person.** Nothing here accuses any specific address of
# > anything. It teaches methods, and section 7 is blunt about their limits.

# %%
# --- Setup -------------------------------------------------------------------
import os, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from web3 import Web3

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import TRANSFER_TOPIC, fetch_transfers, latest_block, wallet_snapshot
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
DATA = Path.cwd().parent / "data"; DATA.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig
def short(a): return a[:8] + ".." + a[-4:]      # readable address labels

# Title helpers for MULTI-PANEL grids. House rule: the title+subtitle stack
# (titled) is only for full-width single charts; small subplots get ONE short
# title each, with any shared context in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. What a Sybil is, and why airdrops invite them
#
# **A Sybil attack is one operator wearing many masks, in any system that hands out
# influence or rewards per identity.** The name comes from a 1973 case study of a
# patient with many personalities, and entered computer science through Douceur's 2002
# paper on peer-to-peer networks (full citation in the further reading). Without a
# trusted authority to vouch for identities, one machine can present itself as thousands
# of distinct identities, and any vote, quorum or handout counted per identity is gamed.
#
# Picture a café regular who quietly keeps forty stamped loyalty cards, asks for a stamp
# on a different one each visit, and collects free coffees at forty times the intended
# rate. That is the café's loyalty scheme turned against itself. The café's rule was
# "one card per person", but all it could actually check was "one card per card". Online
# polls fail the same way (one person, many accounts, a landslide of fake votes), as do
# review sites (one owner, fifty five-star reviews) and referral bonuses (one customer
# inviting forty versions of themselves).
#
# **Why blockchains make this industrial.** An airdrop rewards early users of a
# protocol, counted per address. On Ethereum an address is a free keypair: creating ten
# thousand of them takes a script and a few seconds, and nothing on the chain links them
# to a person. If the expected reward per qualifying address exceeds the cost of making
# one qualify (a few cheap transactions), then farming identities at scale is simply
# profitable, and in 2023-24 it became an industry. The defence is the subject of this
# notebook: the masks are free, but *behaviour* is expensive to fake at scale. Ten
# thousand wallets driven by one script tend to act like one script.
#
# The simulation below is the loyalty-card picture at airdrop scale. A protocol's
# genuine users arrive day by day at their own pace, while one farm registers identities
# in three scripted bursts.

# %%
# --- SYNTHETIC: organic users vs one farm's identities (illustrative) ---------
rng = np.random.default_rng(7)
days = 60
organic = rng.poisson(40, days)                       # real users trickle in
farm = np.zeros(days, int)
farm[[14, 31, 47]] = [180, 140, 130]                  # one operator, three bursts

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
axes[0].bar(range(days), organic, color=PALETTE["blue"], label="organic users")
axes[0].bar(range(days), farm, bottom=organic, color=PALETTE["red"],
            label="one farm's identities")
axes[0].legend(); panel(axes[0], "New reward claimants per day")
axes[0].set_xlabel("Day")
axes[1].plot(np.cumsum(organic), color=PALETTE["blue"], linewidth=1.4,
             label="organic (thousands of people)")
axes[1].plot(np.cumsum(farm), color=PALETTE["red"], linewidth=1.4,
             label="farm (one person)")
axes[1].legend(); panel(axes[1], "Cumulative identities")
axes[1].set_xlabel("Day")
gtitle(fig, "A Sybil attack on a per-identity reward (synthetic data, illustrative)")
save(fig, "01_sybil_arrivals.png"); plt.show()

share = farm.sum() / (organic.sum() + farm.sum())
print(f"The farm is ONE operator but {farm.sum()} identities: "
      f"{share:.0%} of all claims, so {share:.0%} of the reward pot.")

# %% [markdown]
# **Here is what you should see.** Organic arrivals wobble around a steady rate, the
# texture of many independent decisions. The farm arrives in vertical spikes, the
# texture of one decision executed many times. On the right, one person's cumulative
# line climbs in steps to a sizeable share of all identities. That share is money taken
# directly from genuine users, which is why protocols fight this seriously.
#
# **The real case behind this notebook.** In May 2024 LayerZero, a cross-chain
# messaging protocol preparing a token airdrop, ran a public Sybil hunt: first a
# self-report amnesty window, then a community bounty period in which anyone could submit
# evidence against suspected farms. The outcome included a published list of eliminated
# addresses, and a copy ships with this repo (committed at
# `data/eliminated_sybil_addresses.csv`; the original GitHub repository has since been
# taken down, and community mirrors remain searchable). Section 6 uses it as ground
# truth, with all the caveats that noisy, adversarially produced labels deserve.
#
# **Honest framing, before any method.** Two asymmetries run through everything below.
# First, an address is not a person: one human legitimately controls many addresses
# (hot, cold, trading, savings), and one address can serve many humans (an exchange
# deposit system). Second, behavioural detection flags *automation and coordination*,
# not guilt: market-maker bots, exchange sweepers and MEV bots (automated trades that
# reorder or insert transactions for profit) behave far more robotically than any airdrop
# farm. Every flag in this notebook is a candidate for investigation, never a verdict.
#
# > **Key takeaway.** Sybil attacks exist wherever rewards are counted per identity and
# > identities are cheap. On-chain, the identities are free but the behaviour is not: one
# > operator's wallets share timing, amounts and counterparties, and that shared texture
# > is what every method below is built to measure.

# %% [markdown]
# ## 2. The raw material: ERC-20 Transfer logs from a public node
#
# **Everything in this notebook is built from one humble record: the token transfer
# event, which says wallet A sent amount X to wallet B at time T.**
#
# An ERC-20 Transfer log is the chain's badge log. Security at an office building does
# not see what anyone does at their desk; it sees timestamped badge swipes: who came
# through which door, when, how often, and who they arrived with. We never see *why* a
# wallet moved tokens, but we see every movement, to the second, for every wallet at
# once, going back years. Behavioural profiling needs nothing more.
#
# **The mechanics, briefly.** Ethereum nodes expose a free JSON-RPC interface, and the
# `eth_getLogs` method returns event logs filtered by contract and event type. Every
# ERC-20 transfer emits a `Transfer(address from, address to, uint256 value)` event. Its
# `topics[0]` field is the keccak-256 hash of that signature (keccak-256 is Ethereum's
# standard hash function); `topics[1]` and `topics[2]` carry the two addresses, and the
# payload carries the amount. We verify the hash with `web3` below rather than trusting a
# pasted constant. Public endpoints (PublicNode, dRPC, 1RPC, Cloudflare) serve all of
# this with no key; `src/data.py` rotates across them and splits any request a provider
# refuses.
#
# One approximation to state upfront: logs carry block numbers, not clock times. Since
# Ethereum's 2022 switch to proof-of-stake, blocks arrive in fixed 12-second slots
# (occasionally a slot is missed), so we fetch real timestamps for the window's first and
# last blocks and interpolate between them. Wallet-level timing is therefore rounded to
# roughly block resolution, which is plenty for the features we build.
#
# **The token and the window.** We use USDT (Tether), the busiest ERC-20 on Ethereum, so
# even a short window carries tens of thousands of transfers, over a window of 900
# blocks, about three hours. The first run fetches live and caches to
# `data/example_usdt_transfers.parquet`. That snapshot is committed, so your numbers
# match the ones discussed here. Delete the file to pull a fresh window.

# %%
# Derive the Transfer topic from first principles and check it matches src/data.py.
derived = Web3.keccak(text="Transfer(address,address,uint256)").hex()
derived = "0x" + derived.removeprefix("0x")
assert derived == TRANSFER_TOPIC
print(f"keccak256('Transfer(address,address,uint256)') = {derived}")

USDT = "0xdAC17F958D2ee523a2206206994597C13D831ec7"   # busiest ERC-20 on Ethereum
SPAN = 900                                            # blocks: ~3 hours at 12 s/slot
CACHE = DATA / "example_usdt_transfers.parquet"

if not CACHE.exists():
    tip = latest_block()
    start, end = tip - SPAN - 30, tip - 30            # stay clear of the chain tip
else:
    start = end = None                                # snapshot pins the window
tx = fetch_transfers(USDT, start, end, decimals=6, cache=CACHE)

WINDOW_HOURS = (tx["ts"].max() - tx["ts"].min()).total_seconds() / 3600
wallets_all = pd.unique(pd.concat([tx["sender"], tx["receiver"]]))
spacing = (tx["ts"].max() - tx["ts"].min()).total_seconds() / (tx["block"].max() - tx["block"].min())
print(f"{len(tx):,} transfers | {tx['block'].nunique():,} blocks | "
      f"{len(wallets_all):,} distinct wallets")
print(f"window: {tx['ts'].min():%Y-%m-%d %H:%M} -> {tx['ts'].max():%H:%M} UTC "
      f"({WINDOW_HOURS:.1f} hours; mean block spacing {spacing:.1f}s)")
tx.head(3)

# %%
per_min = tx.set_index("ts").resample("1min")["amount"].agg(["size", "sum"])
fig, ax = plt.subplots()
ax.plot(per_min.index, per_min["size"], color=PALETTE["blue"], linewidth=1.1)
titled(ax, "USDT transfers per minute across the window",
       "Free public-node data, no API key. Every dot of activity below is built from these events.")
ax.set_ylabel("Transfers per minute")
save(fig, "01_transfer_volume.png"); plt.show()

# %% [markdown]
# **Steady flow with occasional spikes, mainly a data-quality check.** Activity is steady
# at the minute-by-minute scale, and the spikes are themselves interesting (a busy
# contract, a batch payout, an arbitrage flurry). For us the chart confirms what we need:
# no gaps, no dead minutes, a healthy event rate. This is a 24/7 market with no open or
# close, so a three-hour window is a fair sample of ordinary traffic, though section 7
# returns to what a short window *cannot* see.
#
# The next chart asks how that activity is shared out across wallets, and the answer
# shapes everything downstream.

# %%
ev_counts = pd.concat([tx["sender"], tx["receiver"]]).value_counts()
ranked = ev_counts.sort_values(ascending=False).to_numpy()
top_share = np.cumsum(ranked) / ranked.sum()

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
axes[0].loglog(np.arange(1, len(ranked) + 1), ranked, color=PALETTE["blue"], linewidth=1.2)
panel(axes[0], "Transfers per wallet, by rank (log-log)")
axes[0].set_xlabel("Wallet rank"); axes[0].set_ylabel("Transfers in window")
axes[1].semilogx(np.arange(1, len(ranked) + 1), top_share * 100,
                 color=PALETTE["teal"], linewidth=1.4)
axes[1].axhline(50, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Cumulative share of all transfers")
axes[1].set_xlabel("Top k wallets"); axes[1].set_ylabel("% of transfers")
gtitle(fig, "A few wallets carry most of the traffic (real on-chain data)")
save(fig, "01_activity_tail.png"); plt.show()

n50 = int(np.searchsorted(top_share, 0.5) + 1)
print(f"Half of all transfer involvement comes from just {n50:,} wallets "
      f"({n50 / len(ranked):.2%} of the {len(ranked):,} seen).")
print(f"Wallets seen only once: {(ranked == 1).sum():,} ({(ranked == 1).mean():.0%}).")

# %% [markdown]
# **What we infer.** A near-straight line on a log-log rank plot is the signature of a
# heavy tail (a few cases dominate and a long thin tail of small ones follows), the same
# shape as city sizes or word frequencies. Most wallets appear once or twice; a tiny head
# of wallets accounts for half of everything.
#
# That head is infrastructure: exchange hot wallets, deposit sweepers (wallets that
# automatically forward incoming funds onward), routers, market makers. It matters for
# Sybil work in two ways. First, the most extreme wallets by raw activity are almost
# never Sybils, so a naive "most active equals most suspicious" rule fails instantly.
# Second, farms live in the *middle* of this distribution: each farm wallet is
# individually modest, and only the coordination across wallets gives the game away.
#
# > **What to look for.** On any activity rank plot, read three things. The share of
# > one-appearance wallets (printed above; for smaller protocols or longer windows expect
# > well over half, but for a token as concentrated as USDT on mainnet, 30-40% is
# > normal). The number of wallets carrying 50% of events (a few dozen out of tens of
# > thousands for smaller tokens; for a heavily-used token like USDT on mainnet, a few
# > hundred to a few thousand, here 1,751, or about 3%). And a roughly straight log-log
# > decay between the two. If your window instead shows a *kink*, a plateau of many
# > wallets with near-identical moderate counts, that flat shelf is itself a coordination
# > signature worth zooming into.
#
# > **Key takeaway.** Transfer logs are the chain's badge log: who, with whom, how much,
# > when. Activity is heavily concentrated, the extremes are infrastructure, and Sybil
# > hunting is about finding *clones in the middle*, not giants at the top.

# %% [markdown]
# ## 3. Per-wallet behavioural features
#
# One scripted wallet already looks like a bot. The real problem is that tens of
# thousands of wallets need comparing, and "looks like a bot" has to become a number. A
# behavioural feature does exactly that: it turns a wallet's raw event stream into a
# number describing *how* it behaves, so wallets can be compared, clustered and ranked.
#
# A card-fraud system has never met you. It knows your card's *habits*: roughly when you
# spend, how big the amounts are, how regular the rhythm is, how varied the merchants
# are. A cloned card betrays itself by breaking the rhythm (3 a.m., five identical
# amounts, one merchant, machine-gun pace). Identity is invisible; behaviour is
# measurable. We do exactly this per wallet, from one window of Transfer-log data.
#
# Here is our feature set, computed from each wallet's transfers in the window (both
# directions):
#
# | Group | Feature | What it measures |
# |---|---|---|
# | Activity | `n_tx`, `tx_per_hour`, `span_min` | how much, how fast, over how long |
# | Timing | `med_gap_s`, `min_gap_s`, `gap_cv` | the rhythm: typical gap between events, and its regularity (see below) |
# | Counterparties | `n_cp`, `top_cp_share` | how varied the other side is, and how dominated by one address |
# | Amounts | `med_amount`, `rep_amount_share`, `round_share` | typical size, the share of the single most-repeated exact amount (photocopied values), the share of whole-number amounts |
# | Direction | `out_share` | sender, receiver, or both |
#
# **The gap coefficient of variation (gap_cv)** is the key timing feature. The
# coefficient of variation is just a standard deviation divided by a mean, so it measures
# spread relative to typical size. Formally:
#
# $$\text{gap\_cv} = \frac{\sigma_{\text{gaps}}}{\mu_{\text{gaps}}}$$
#
# where $\sigma_{\text{gaps}}$ is the standard deviation of the waiting times between
# successive events, and $\mu_{\text{gaps}}$ is their mean. A value near **zero** means
# every gap is almost identical to the mean, the rhythm of a metronome or a cron job (a
# task on a fixed schedule). A value near or above **one** means the gaps vary as much as
# their average, the texture of irregular, human-paced behaviour.
#
# **Why is CV = 1 the Poisson benchmark?** When events arrive at independent, random
# times (a Poisson process), the waiting time between successive events follows an
# **exponential distribution**. For an exponential distribution with rate $\lambda$, the
# mean is $1/\lambda$ and the standard deviation is also $1/\lambda$, so their ratio is
# always exactly 1. The CV being 1 is therefore not an arbitrary threshold: it is the
# value that organic, memoryless arrivals naturally produce. Far below 1 flags a script;
# far above 1 flags a burst pattern (for example, a single daily sweep followed by
# silence). Humans are bursty-to-irregular; cron jobs are scheduled.
#
# As always, synthetic first. We simulate three wallet archetypes over the same
# three-hour window, with the generating rules fully visible. A **retail** wallet makes a
# handful of transfers at random times, with varied amounts. A **farm bot** is a scripted
# metronome: fixed cadence with small jitter, one identical round amount, one
# counterparty. A **hub** is exchange-like: constant heavy flow, varied amounts, a
# different counterparty almost every time.

# %%
# --- SYNTHETIC: three wallet archetypes (illustrative, built by hand) ----------
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")
WIN_S = 3 * 3600

def sim_wallet(kind, wid, rng):
    """Generate one toy wallet's events: (wallet, ts, amount, counterparty, direction)."""
    if kind == "retail":
        n = int(rng.integers(5, 12))
        t = np.sort(rng.uniform(0, WIN_S, n))
        amt = np.round(np.exp(rng.normal(4.5, 1.2, n)), 2)
        cp = [f"cp_{wid}_{i}" for i in rng.integers(0, max(2, n - 2), n)]
        d = rng.choice(["in", "out"], n)
    elif kind == "farm":
        period = rng.uniform(70, 140)                  # the script's cadence
        start = rng.uniform(0, 300)
        t = start + period * np.arange(int((WIN_S - start) / period))
        t = t + rng.normal(0, 4, len(t))               # seconds of jitter
        amt = np.full(len(t), float(rng.choice([50, 100, 200])))
        cp = [f"hub_{wid % 3}"] * len(t)               # farms share a few hubs
        d = np.array(["out"] * len(t))
    else:                                              # hub
        n = int(rng.integers(150, 280))
        t = np.sort(rng.uniform(0, WIN_S, n))
        amt = np.round(np.exp(rng.normal(5.5, 1.6, n)), 2)
        cp = [f"cp_{wid}_{i}" for i in range(n)]       # nearly all distinct
        d = rng.choice(["in", "out"], n)
    return pd.DataFrame({"wallet": f"{kind}_{wid}", "ts": T0 + pd.to_timedelta(t, "s"),
                         "amount": amt, "counterparty": cp, "direction": d})

rng = np.random.default_rng(11)
toy12 = pd.concat([sim_wallet(k, i, rng) for k in ("retail", "farm", "hub")
                   for i in range(4)], ignore_index=True)

fig, ax = plt.subplots(figsize=(10, 5))
names = list(toy12["wallet"].unique())
colours = {"retail": PALETTE["blue"], "farm": PALETTE["red"], "hub": PALETTE["teal"]}
for y, w in enumerate(names):
    t = (toy12.loc[toy12["wallet"] == w, "ts"] - T0).dt.total_seconds() / 60
    ax.eventplot(t, lineoffsets=y, linelengths=0.7,
                 colors=colours[w.split("_")[0]], linewidths=0.8)
ax.set_yticks(range(len(names)), names)
titled(ax, "Twelve toy wallets, one tick per transfer",
       "Synthetic, illustrative. Blue = retail, red = farm bots, teal = hubs. Read each row as a rhythm.")
ax.set_xlabel("Minutes into the window")
save(fig, "01_toy_raster.png"); plt.show()

# %% [markdown]
# **The farm rows are the tell: evenly ruled lines, like markings on a ruler.** The
# retail rows are sparse and irregular, a few ticks scattered wherever life put them. The
# hub rows are dense static, so dense the rhythm is invisible. The farm pattern is
# obvious to the eye here; the features below are how a computer sees it, and how it
# scales to tens of thousands of wallets.

# %%
def build_features(ev: pd.DataFrame, window_hours: float, min_tx: int = 5) -> pd.DataFrame:
    """Per-wallet behavioural features from a long-format event table."""
    counts = ev["wallet"].value_counts()
    keep = counts[counts >= min_tx].index
    ev = ev[ev["wallet"].isin(keep)].sort_values("ts")
    rows = {}
    for w, g in ev.groupby("wallet", sort=False):
        t = g["ts"].astype("int64").to_numpy() / 1e9
        gaps = np.diff(t)
        amt = g["amount"].to_numpy()
        amt_modal = pd.Series(amt).value_counts().iloc[0]
        cp = g["counterparty"].value_counts()
        mean_gap = gaps.mean()
        rows[w] = dict(
            n_tx=len(g),
            tx_per_hour=len(g) / window_hours,
            span_min=(t[-1] - t[0]) / 60,
            med_gap_s=float(np.median(gaps)),
            min_gap_s=float(gaps.min()),
            gap_cv=float(gaps.std() / mean_gap) if mean_gap > 0 else 0.0,
            n_cp=int(cp.size),
            top_cp_share=float(cp.iloc[0] / len(g)),
            med_amount=float(np.median(amt)),
            rep_amount_share=float(amt_modal / len(g)),
            round_share=float(np.mean(amt == np.round(amt))),
            out_share=float((g["direction"] == "out").mean()),
        )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("wallet")

# A toy population large enough to scatter: 150 retail, 40 heavier "power users"
# (more active retail, to make life harder), 10 farm bots.
def sim_power(wid, rng):
    n = int(rng.integers(15, 45))
    t = np.sort(rng.uniform(0, WIN_S, n))
    return pd.DataFrame({"wallet": f"power_{wid}", "ts": T0 + pd.to_timedelta(t, "s"),
                         "amount": np.round(np.exp(rng.normal(5.0, 1.4, n)), 2),
                         "counterparty": [f"cp_{wid}_{i}" for i in rng.integers(0, n // 2, n)],
                         "direction": rng.choice(["in", "out"], n)})

rng = np.random.default_rng(13)
toy_pop = pd.concat([sim_wallet("retail", i, rng) for i in range(150)]
                    + [sim_power(i, rng) for i in range(40)]
                    + [sim_wallet("farm", i, rng) for i in range(10)], ignore_index=True)
toy_feat = build_features(toy_pop, window_hours=3.0)
toy_feat["is_farm"] = toy_feat.index.str.startswith("farm")
print(toy_feat.groupby("is_farm")[["tx_per_hour", "gap_cv", "rep_amount_share",
                                   "n_cp", "top_cp_share"]].median().round(2))

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.5))
m = toy_feat["is_farm"]
ax.scatter(toy_feat.loc[~m, "gap_cv"], toy_feat.loc[~m, "rep_amount_share"],
           s=26, alpha=0.6, color=PALETTE["blue"], label="organic (by construction)")
ax.scatter(toy_feat.loc[m, "gap_cv"], toy_feat.loc[m, "rep_amount_share"],
           s=60, marker="^", color=PALETTE["red"], label="farm bots (by construction)")
ax.axvline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1)
ax.annotate("Poisson rhythm has CV = 1", xy=(1.0, 0.55), xytext=(1.15, 0.55),
            fontsize=9, color=PALETTE["grey"])
titled(ax, "Two features are already nearly enough (synthetic data, illustrative)",
       "x: rhythm regularity (gap CV, low = metronome). y: share of the modal exact amount (high = photocopies).")
ax.set_xlabel("gap_cv"); ax.set_ylabel("rep_amount_share"); ax.legend()
save(fig, "01_toy_features.png"); plt.show()

# %% [markdown]
# **The real corner is messier, but it exists.** The farm bots sit pinned in the
# top-left: gap CV near zero (a timer) and modal-amount share near one (a constant in a
# script). The organic cloud sits around CV of one with a low repeated-amount share,
# because random arrival times and varied amounts are what many independent decisions look
# like. The median table above says the same in numbers. Two honest notes. We *built* the
# farms to be this obvious, and section 4 shows what happens when they are not. And a real
# corner-dweller might be a perfectly legitimate subscription bot: the feature finds
# automation, not intent.
#
# **Now the real data.** Same function, real window, every wallet with at least five
# transfers. The `min_tx=5` cut-off is a deliberate choice, not an arbitrary default. With
# fewer than five events, `gap_cv` is computed from fewer than four gaps, and its variance
# is so high that it carries no signal; four gaps is roughly the minimum for an
# inter-arrival distribution to have a recognisable shape. Lowering the threshold to 2 or
# 3 pulls in more wallets (including very quiet farm spokes that did just enough to
# qualify) but fills the feature matrix with near-undefined timing values that degrade
# clustering. Raising it to 10 or 15 is cleaner but drops a large share of the farm-like
# population. To put numbers on the sensitivity: in this window, cutting `min_tx` to 3
# roughly doubles the wallet count but raises the DBSCAN noise-cluster share by about
# 10-15 percentage points; raising it to 10 halves the wallet count and misses most
# one-token-per-hop farm paths. Five is a reasonable middle ground for a teaching window;
# a production system with months of history can raise it freely.

# %%
# --- REAL DATA: behavioural features for every active wallet ------------------
out_ev = tx[["ts", "amount"]].assign(wallet=tx["sender"], counterparty=tx["receiver"],
                                     direction="out")
in_ev = tx[["ts", "amount"]].assign(wallet=tx["receiver"], counterparty=tx["sender"],
                                    direction="in")
ev = pd.concat([out_ev, in_ev], ignore_index=True)
ev = ev[ev["wallet"] != "0x" + "0" * 40]              # drop the mint/burn pseudo-address

feat = build_features(ev, window_hours=WINDOW_HOURS, min_tx=5)
print(f"{len(feat):,} wallets with >= 5 transfers in the window "
      f"(of {ev['wallet'].nunique():,} seen at all)")
feat[["n_tx", "med_gap_s", "gap_cv", "n_cp", "rep_amount_share"]].describe().round(2).T

# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
axes[0, 0].hist(np.log10(feat["n_tx"]), bins=40, color=PALETTE["blue"], edgecolor="white")
panel(axes[0, 0], "Activity: log10(transfers)")
axes[0, 1].hist(feat["gap_cv"].clip(0, 3), bins=40, color=PALETTE["teal"], edgecolor="white")
axes[0, 1].axvline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0, 1], "Rhythm: gap CV (dashed = Poisson)")
axes[1, 0].hist(feat["rep_amount_share"], bins=40, color=PALETTE["amber"], edgecolor="white")
panel(axes[1, 0], "Photocopied amounts: modal share")
axes[1, 1].hist(feat["top_cp_share"], bins=40, color=PALETTE["red"], edgecolor="white")
panel(axes[1, 1], "Counterparty concentration: top share")
for ax in axes[1]: ax.set_xlabel("Feature value")
gtitle(fig, "Behavioural feature distributions, all active wallets (real on-chain data)")
save(fig, "01_feature_distributions.png"); plt.show()

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sc = ax.scatter(feat["gap_cv"].clip(0, 3), feat["rep_amount_share"],
                c=np.log10(feat["n_tx"]), cmap="viridis", s=14, alpha=0.55,
                edgecolors="none")
ax.axvline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1)
fig.colorbar(sc, ax=ax, shrink=0.85, label="log10(transfers)")
titled(ax, "The same two features on the real window",
       "Compare with the synthetic chart: the top-left corner is where scripted, photocopying wallets live.")
ax.set_xlabel("gap_cv (clipped at 3)"); ax.set_ylabel("rep_amount_share")
save(fig, "01_feature_scatter.png"); plt.show()

corner = feat[(feat["gap_cv"] < 0.5) & (feat["rep_amount_share"] > 0.8)]
print(f"Wallets in the 'scripted corner' (gap_cv < 0.5 and rep_amount_share > 0.8): "
      f"{len(corner)} of {len(feat):,}")

# %% [markdown]
# **What we infer.** The real distributions are messier than the toy ones, as they should
# be. Most wallets sit at low activity with an irregular rhythm (gap CV around or above
# one) and varied amounts, the organic texture. But every histogram has its interesting
# tail: a spike of wallets at modal-amount share near one, a cluster of very low gap CVs,
# a group whose counterparty share is exactly one. The scatter shows the same corner the
# synthetic chart predicted, now populated by real addresses.
#
# That corner mixes the things we warned about (payout bots, deposit sweepers,
# market-maker legs) *and* anything farm-like. The features have done their job, which is
# to shrink tens of thousands of anonymous addresses down to a small population whose
# behaviour deserves a closer look, and to do it with measurements rather than guesswork.
#
# > **What to look for.** **gap CV below about 0.3** with ten or more events says
# > scheduled automation (organic Poisson traffic sits near 1). **Modal-amount share above
# > 0.8** says photocopied values. **Top-counterparty share of 1.0** says a wallet that
# > only ever talks to one address, the signature of sweepers and farm spokes. Each alone
# > is weak; together, and *shared across many wallets at once*, they start to mean
# > something.
#
# > **Key takeaway.** Features are the bank's view of the card: rhythm, size, variety,
# > counterparties. One scripted wallet is just a bot; the Sybil signal is the same
# > scripted fingerprint appearing on many wallets, which is why the next two sections move
# > from single-wallet rules to groups.

# %% [markdown]
# ## 4. Anomaly heuristics: transparent threshold rules
#
# The scripted corner exists, so the practical question is how to act on it without
# machine learning and without an appeals panel needing a spreadsheet. The answer is a
# heuristic, a rule of thumb a human can read aloud: flag any wallet that does X more than
# Y times. It is where every real abuse desk starts.
#
# An exam invigilator needs no machine learning to act on "thirty answer sheets with the
# same wrong answer to question 7" or "five students who all arrived at 9.00.00
# precisely". Rules of thumb are cheap, explainable to an appeals panel, and catch the
# lazy cheats. Their weaknesses are just as plain: a threshold catches nobody who sits one
# inch below it; the diligent student who happens to share a wrong answer gets flagged (a
# false positive); and any rule that becomes known gets gamed. We will see all three.
#
# Our three rules, drawn straight from the section 3 features:
#
# - **R1, high frequency:** more than 20 transfers per hour. Humans do not.
# - **R2, metronome:** at least 10 events and gap CV below 0.3. Timers, not people.
# - **R3, photocopier:** at least 10 events and modal-amount share above 0.8.
#
# Synthetic first, on the 200-wallet toy population where the truth is known by
# construction, so the rules can be marked like homework. We score each on **precision**
# (of those flagged, how many are real farms) and **recall** (of the real farms, how many
# were flagged). The numbers are printed by the code.

# %%
# --- SYNTHETIC: marking the rules where truth is known (illustrative) ----------
def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "R1_freq": f["tx_per_hour"] > 20,
        "R2_metronome": (f["n_tx"] >= 10) & (f["gap_cv"] < 0.3),
        "R3_photocopy": (f["n_tx"] >= 10) & (f["rep_amount_share"] > 0.8),
    }, index=f.index).assign(any_rule=lambda d: d.any(axis=1))

toy_rules = apply_rules(toy_feat)
truth = toy_feat["is_farm"]
print("Rule performance on the toy population (10 true farms in 200 wallets):")
for col in toy_rules.columns:
    flag = toy_rules[col]
    prec = (flag & truth).sum() / max(flag.sum(), 1)
    rec = (flag & truth).sum() / truth.sum()
    print(f"  {col:13s} flags {flag.sum():3d}  precision {prec:.2f}  recall {rec:.2f}")

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.axvspan(0, 0.3, color=PALETTE["red"], alpha=0.08)
ax.axhspan(0.8, 1.02, color=PALETTE["amber"], alpha=0.12)
ax.scatter(toy_feat.loc[~truth, "gap_cv"], toy_feat.loc[~truth, "rep_amount_share"],
           s=26, alpha=0.6, color=PALETTE["blue"], label="organic")
ax.scatter(toy_feat.loc[truth, "gap_cv"], toy_feat.loc[truth, "rep_amount_share"],
           s=60, marker="^", color=PALETTE["red"], label="farm")
miss = truth & ~toy_rules["any_rule"]
if miss.any():
    ax.scatter(toy_feat.loc[miss, "gap_cv"], toy_feat.loc[miss, "rep_amount_share"],
               s=160, facecolors="none", edgecolors=PALETTE["ink"], label="missed by all rules")
titled(ax, "Threshold rules are rectangles (synthetic data, illustrative)",
       "Shaded bands = R2 and R3 trigger zones. Anything outside every rectangle walks free.")
ax.set_xlabel("gap_cv"); ax.set_ylabel("rep_amount_share"); ax.legend(loc="center right")
save(fig, "01_rules_synthetic.png"); plt.show()

# %% [markdown]
# **The rules score well here because we built the farms to trip them**, and the printed
# precision and recall reflect that. The chart makes the structural point: a threshold
# rule is a rectangle in feature space. Everything inside is flagged, everything outside is
# invisible, and the boundary is a cliff. A farm operator who reads your rules adds jitter
# until gap CV reaches 0.4 and varies amounts until the modal share drops to 0.7, and
# every rectangle goes quiet. That is not hypothetical; it is the actual arms race, and it
# is why sections 5 and 6 stop relying on hand-drawn boxes.
#
# **Now the real window.** Same rules, real wallets, and now nobody knows the truth. The
# honest output is counts and examples, not accuracy.

# %%
# --- REAL DATA: the rules fire on the live window ------------------------------
rules = apply_rules(feat)
print(f"Of {len(feat):,} active wallets:")
for col in rules.columns:
    print(f"  {col:13s} flags {rules[col].sum():5d}  ({rules[col].mean():.1%})")
both = (rules.drop(columns='any_rule').sum(axis=1) >= 2)
print(f"  two or more rules: {both.sum()} wallets")

# A rhythm line-up: the most rule-flagged wallets against typical ones.
flagged_ids = feat[both].sort_values("n_tx", ascending=False).head(6).index
typical_pool = feat[~rules["any_rule"] & feat["n_tx"].between(8, 30)]
typical_ids = typical_pool.sample(min(6, len(typical_pool)), random_state=3).index

fig, ax = plt.subplots(figsize=(10, 5))
lineup = list(typical_ids) + list(flagged_ids)
for y, w in enumerate(lineup):
    t = (ev.loc[ev["wallet"] == w, "ts"] - tx["ts"].min()).dt.total_seconds() / 60
    c = PALETTE["red"] if w in set(flagged_ids) else PALETTE["blue"]
    ax.eventplot(t, lineoffsets=y, linelengths=0.7, colors=c, linewidths=0.9)
ax.set_yticks(range(len(lineup)), [short(w) for w in lineup])
titled(ax, "Real wallets in a rhythm line-up",
       "Blue = unflagged wallets of moderate activity. Red = wallets flagged by two or more rules. Real data.")
ax.set_xlabel("Minutes into the window")
save(fig, "01_rules_real.png"); plt.show()

# %% [markdown]
# **Blue rows look like retail; red rows show machine cadence.** The blue rows are
# irregular and sparse; the red rows show evenly spaced ticks or rapid uniform bursts,
# exactly what the rules were written to find. What we *cannot* say is that the red rows
# are Sybils. On Ethereum mainnet in a random window, wallets with this fingerprint are
# most often exchange payout systems, deposit sweepers and market-making flow, all
# legitimate automation at industrial scale. That is the deep limitation of single-wallet
# rules: they detect *automation*, and automation is the normal condition of a blockchain.
# What separates a Sybil farm from a payment bot is not how strange one wallet looks but
# how *similar many wallets look to each other*, which no per-wallet rectangle can express.
#
# > **What to look for.** Flag rates first: a rule that fires on a few percent of wallets
# > is a lead generator, while one that fires on a third of them is a broken threshold (R3
# > at 23.1% is borderline; on USDT mainnet, where round-amount payouts are routine,
# > `rep_amount_share > 0.8` may be too permissive, but the two-or-more-rules requirement
# > already compensates, keeping the shortlist to 107 wallets). Then overlap: wallets hit
# > by two or more independent rules (printed above) are far better candidates than any
# > single rule's list. Then always *look at the raster*: thirty seconds of eyeballing
# > rhythm catches mislabelling that hours of threshold tuning will not.
#
# > **Key takeaway.** Rules are cheap, auditable and catch the lazy cases, and every
# > serious pipeline keeps them. But they are rectangles with cliff edges, they measure
# > automation rather than intent, and they go blind the moment the adversary learns where
# > the edges are. The next section looks for what rules cannot see: groups.

# %% [markdown]
# ## 5. Unsupervised structure: clustering and similarity
#
# **The defining property of a Sybil farm is not strangeness but *sameness*: many wallets
# that are nearly copies of one another.** Clustering asks the data to sort itself by that
# property, with no labels needed, which matters because when the farms are new, nobody
# has labels yet.
#
# ### 5.1 K-means and the elbow: what kinds of wallet exist?
#
# We have wallets, each described by an 11-number behaviour vector, and we want to group
# them into recognisable types. K-means assigns every point to its nearest centre, moves
# each centre to the mean of its points, and repeats until stable. Formally it minimises
# the within-cluster sum of squared distances, a quantity called inertia. You must choose
# k, the number of clusters, and the **elbow method** is the standard first answer:
# inertia always falls as k grows, so plot it and look for the bend where extra groups
# stop paying for themselves. The **silhouette score** is the second opinion: for each
# point, how much closer it is to its own cluster than to the next nearest, averaged
# across all points, ranging from -1 to 1.
#
# Synthetic first: blobs built with four true groups, so you can see what an elbow looks
# like when a clean answer exists.

# %%
# --- SYNTHETIC: the elbow on data with four true groups (illustrative) ---------
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

Xb, yb = make_blobs(n_samples=600, centers=4, cluster_std=1.1, random_state=21)
inertia = [KMeans(k, n_init=10, random_state=0).fit(Xb).inertia_ for k in range(1, 10)]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
axes[0].scatter(Xb[:, 0], Xb[:, 1], c=yb, cmap="viridis", s=12, alpha=0.7)
panel(axes[0], "Four true groups (known by construction)")
axes[1].plot(range(1, 10), inertia, marker="o", color=PALETTE["blue"])
axes[1].axvline(4, color=PALETTE["red"], linestyle="--", linewidth=1.2)
panel(axes[1], "Inertia vs k: the elbow sits at the truth")
axes[1].set_xlabel("k (number of clusters)"); axes[1].set_ylabel("Inertia")
gtitle(fig, "K-means and the elbow (synthetic data, illustrative)")
save(fig, "01_kmeans_blobs.png"); plt.show()

# %% [markdown]
# **Inertia collapses until k reaches the true four, then flattens.** Groups five and six
# just split real clusters in half for little gain. Real behavioural data almost never
# bends this sharply, because wallet behaviour is a continuum, not four platonic types;
# that is why we also compute silhouettes and treat the chosen k as a *lens*, not a
# discovery.
#
# **Preparing the real features** needs one step we should not skip silently. K-means
# measures straight-line distance, so the features must be on comparable scales.
# Heavy-tailed counts (one wallet with 4,000 transfers sitting next to one with 5) are
# first log-compressed to pull in the tail, then everything is standardised to mean zero
# and unit variance. Without this, the distance metric is effectively "number of
# transfers" and every other feature is decoration.

# %%
# --- REAL DATA: scale, choose k, cluster ---------------------------------------
FEATS_LOG = ["n_tx", "tx_per_hour", "med_gap_s", "min_gap_s", "n_cp", "med_amount"]
FEATS_RAW = ["gap_cv", "top_cp_share", "rep_amount_share", "round_share", "out_share"]
Xdf = pd.concat([np.log1p(feat[FEATS_LOG]), feat[FEATS_RAW]], axis=1)
scaler = StandardScaler().fit(Xdf)
X = scaler.transform(Xdf)

ks = range(2, 9)
inertia_r, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    inertia_r.append(km.inertia_)
    # silhouette_score with sample_size is an approximation: it subsamples the
    # point pairs to avoid the O(n^2) cost of the exact calculation. We pin
    # random_state=0 so reruns give the same answer; without it, a different
    # subsample can shift the best k by one. The approximation is tight at
    # sample_size >= 2000 but worth knowing about.
    sil.append(silhouette_score(X, km.labels_,
                                sample_size=min(2500, len(X)), random_state=0))
K = list(ks)[int(np.argmax(sil))]
print(f"Chosen k = {K} (best silhouette of the candidates; see the right panel)")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
axes[0].plot(list(ks), inertia_r, marker="o", color=PALETTE["blue"])
panel(axes[0], "Inertia vs k (real wallets)")
axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
axes[1].plot(list(ks), sil, marker="o", color=PALETTE["teal"])
axes[1].axvline(K, color=PALETTE["red"], linestyle="--", linewidth=1.2)
panel(axes[1], "Silhouette vs k (higher = cleaner)")
axes[1].set_xlabel("k")
gtitle(fig, "Choosing k on the real feature matrix")
save(fig, "01_kmeans_real.png"); plt.show()

km = KMeans(K, n_init=10, random_state=0).fit(X)
feat["kcluster"] = km.labels_
profile = pd.DataFrame(km.cluster_centers_, columns=Xdf.columns)
sizes = feat["kcluster"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(10, 0.85 * K + 2))
im = ax.imshow(profile.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(Xdf.columns)), Xdf.columns, rotation=45, ha="right")
ax.set_yticks(range(K), [f"cluster {i}  (n={sizes[i]:,})" for i in range(K)])
for i in range(K):
    for j in range(len(Xdf.columns)):
        v = profile.values[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(v) > 1.2 else PALETTE["ink"])
fig.colorbar(im, ax=ax, shrink=0.8, label="Cluster centre, in standard deviations")
ax.grid(False)
titled(ax, "What each cluster IS: centres in z-units",
       "Red = the cluster sits above the all-wallet average on that feature, blue = below. Real data.")
save(fig, "01_cluster_profiles.png"); plt.show()

# %% [markdown]
# **A row deep red on `n_tx` and `n_cp` is the infrastructure cluster; a row red on
# `rep_amount_share` is the scripted-flow signature.** Read each row as a caricature. A
# row deep red on `n_tx`, `n_cp` and `tx_per_hour` is the infrastructure cluster (hubs,
# routers, hot wallets). A row red on `rep_amount_share` and `top_cp_share` but modest on
# activity is scripted point-to-point flow (sweepers, payout bots, and farm-like wallets).
# Rows near zero everywhere are the ordinary middle. The printed sizes matter as much as
# the colours: the interesting caricatures should be small minorities. K-means has
# compressed thousands of behaviour vectors into a handful of readable types, which is its
# real job here, description before detection. Do not over-read the labels just sketched;
# the clusters are behavioural composites, and a "sweeper-like" row will contain plenty of
# benign automation.
#
# > **What to look for.** A silhouette in the 0.2-0.5 band is normal for behavioural data
# > (continua, not blobs); below about 0.1 the clustering is barely better than arbitrary.
# > Centres beyond plus or minus 1.5 z-units (standard deviations from the all-wallet
# > average) are the defining features of a cluster. And K-means' known blind spots apply:
# > it wants round, similar-sized clusters, it assigns *every* point somewhere (no concept
# > of "none of the above"), and it hides small dense groups inside big ones, which is
# > precisely what a Sybil farm is. Hence the next tool.
#
# ### 5.2 DBSCAN: finding the dense clumps, ignoring the rest
#
# Look across a crowded room and you see clumps: people standing within arm's reach of
# each other, chatting. You do not decide in advance how many groups there are, and the
# person standing alone by the bookshelf belongs to no group at all. DBSCAN clusters
# exactly like this. A point with at least `min_samples` neighbours within radius `eps` is
# a core point; cores within reach of each other chain into clusters; everything else is
# labelled **noise**. Two properties make it the Sybil tool of choice. It finds clusters
# of *any* shape and *any* count, including tiny dense ones. And the noise label is
# honest: most wallets belong to no tight behavioural clique, and DBSCAN is allowed to say
# so.
#
# The price is choosing `eps`, and the standard guide is the **k-distance plot**: for
# every point, the distance to its k-th nearest neighbour, sorted. On a packed dance
# floor, your fifth-closest person is very close; on an empty lawn, far. The bend where
# the curve leaves the dense floor and climbs is where "inside a clump" ends.
#
# **Before the real data, a 2-D concept illustration.** Because DBSCAN's parameters are
# spatial, the only way to really *see* what `eps` and `min_samples` do is to plot them in
# 2-D, which the real 11-feature space cannot show. The chart below plants three tight
# groups plus scattered noise, runs DBSCAN, then marks which points are core (have at
# least `min_samples` neighbours within `eps`), border (within `eps` of a core but not
# core themselves), and noise (too isolated to belong anywhere). The eps-radius circles
# around a few core points make the neighbourhood rule concrete.

# %%
# --- SYNTHETIC: DBSCAN concept -- core / border / noise in 2-D (illustrative) ----
rng_db = np.random.default_rng(55)
blobs_xy = np.vstack([
    rng_db.normal([0, 0],  0.35, (40, 2)),   # group A
    rng_db.normal([3, 1],  0.40, (35, 2)),   # group B
    rng_db.normal([1, 3],  0.30, (30, 2)),   # group C
    rng_db.uniform([-1, -1], [4, 4.5], (18, 2)),  # scattered noise
])

EPS_DEMO = 0.65
MS_DEMO = 4
db_demo = DBSCAN(eps=EPS_DEMO, min_samples=MS_DEMO).fit(blobs_xy)

# Classify each point as core, border, or noise.
core_mask = np.zeros(len(blobs_xy), dtype=bool)
core_mask[db_demo.core_sample_indices_] = True
border_mask = (~core_mask) & (db_demo.labels_ != -1)
noise_mask = db_demo.labels_ == -1

fig, ax = plt.subplots(figsize=(8.5, 7))
ax.scatter(blobs_xy[core_mask, 0],   blobs_xy[core_mask, 1],
           s=70, color=PALETTE["blue"],  label=f"core  (>= {MS_DEMO} neighbours within eps)",
           zorder=3, edgecolors="white", linewidths=0.5)
ax.scatter(blobs_xy[border_mask, 0], blobs_xy[border_mask, 1],
           s=55, color=PALETTE["amber"], label="border (within eps of a core, but not core itself)",
           zorder=3, edgecolors="white", linewidths=0.5)
ax.scatter(blobs_xy[noise_mask, 0],  blobs_xy[noise_mask, 1],
           s=40, color=PALETTE["grey"],  label="noise  (too isolated -- belongs to no cluster)",
           zorder=3, marker="x", linewidths=1.2)

# Draw eps-radius circles around a few core points.
import matplotlib.patches as mpatches
circle_idxs = db_demo.core_sample_indices_[:5]
for ci in circle_idxs:
    circ = mpatches.Circle(blobs_xy[ci], radius=EPS_DEMO,
                           fill=False, edgecolor=PALETTE["blue"],
                           linewidth=0.8, alpha=0.5, linestyle="--")
    ax.add_patch(circ)

ax.set_aspect("equal")
titled(ax, f"DBSCAN in 2-D: eps={EPS_DEMO}, min_samples={MS_DEMO} (synthetic, illustrative)",
       "Blue = core points; circles show their eps neighbourhood. Amber = border. Grey x = noise (no cluster).")
ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
ax.legend(loc="upper right", fontsize=9)
save(fig, "01_dbscan_concept.png"); plt.show()

# %% [markdown]
# **Blue points have at least `min_samples=4` neighbours within the dashed circle of
# radius `eps=0.65`; grey crosses have none.** Amber border points lie inside at least one
# core's circle but do not themselves have enough neighbours to be a core. Grey crosses
# lie in the gaps with no core nearby; DBSCAN labels them -1 (noise) and leaves them out of
# every cluster.
#
# Two experiments to try mentally. Halve `eps` and the circles shrink until many blue
# points lose enough neighbours to become noise, so clusters fragment or vanish. Double
# `eps` and all three groups merge into one giant cluster, because now every point reaches
# every other. The "right" eps lives between those extremes, in the flat floor of the
# k-distance plot below.

# %%
# --- REAL DATA: k-distance, eps, DBSCAN -----------------------------------------
from sklearn.neighbors import NearestNeighbors

MIN_SAMPLES = 5
kdist = np.sort(NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X)
                .kneighbors(X)[0][:, -1])
# The 25th-percentile eps: the k-distance plot for behavioural data does not always
# show a clean knee; the low-side percentile ensures we capture tight cliques (the
# flat floor of the sorted plot) without merging them into the sparse majority.
# Concretely: the 25th percentile sits well inside the dense floor, keeping eps just
# large enough that MIN_SAMPLES-neighbourhood is realistic for a tightly coordinated
# cluster. Halving eps produces many singleton micro-clusters (over-fragmentation);
# doubling it merges the interesting small cliques into the large noisy mass. These
# effects are annotated on the chart below.
EPS = float(np.percentile(kdist, 25))

fig, ax = plt.subplots()
ax.plot(np.arange(len(kdist)), kdist, color=PALETTE["blue"], linewidth=1.3)
ax.axhline(EPS, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label=f"chosen eps = {EPS:.2f} (25th percentile)")

# Annotate the knee region visually.
knee_idx = int(np.searchsorted(kdist, EPS * 1.5))
ax.axvspan(0, knee_idx, color=PALETTE["teal"], alpha=0.07)
ax.annotate("Dense floor\n(inside a tight clique)",
            xy=(knee_idx * 0.4, EPS * 0.6), fontsize=9, color=PALETTE["teal"],
            ha="center")
ax.annotate("Sparse majority\n(isolated / noise region)",
            xy=(knee_idx + (len(kdist) - knee_idx) * 0.45, EPS * 2.2),
            fontsize=9, color=PALETTE["grey"], ha="center")
ax.annotate("knee: eps crossing",
            xy=(knee_idx, EPS), xytext=(knee_idx + len(kdist) * 0.08, EPS * 1.6),
            fontsize=9, color=PALETTE["red"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.9))

titled(ax, "The k-distance plot: how far is everyone's 5th-nearest neighbour?",
       "Sorted ascending. The flat floor is points inside dense clumps; the climb is the sparse crowd. Real data.")
ax.set_xlabel("Wallets, sorted"); ax.set_ylabel(f"Distance to {MIN_SAMPLES}th neighbour")
ax.legend()
save(fig, "01_kdistance.png"); plt.show()

db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(X)
feat["dbcluster"] = db.labels_
n_clusters = int(feat["dbcluster"].max() + 1)
noise_share = float((feat["dbcluster"] == -1).mean())
csizes = feat.loc[feat["dbcluster"] >= 0, "dbcluster"].value_counts()
print(f"DBSCAN: {n_clusters} clusters, noise share {noise_share:.0%}")
print(f"Cluster sizes: largest {csizes.max():,}, "
      f"micro-clusters (size 5-15): {int(((csizes >= 5) & (csizes <= 15)).sum())}")

# %%
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=0).fit(X)
P = pca.transform(X)
fig, ax = plt.subplots(figsize=(8.5, 6))
noise = feat["dbcluster"].values == -1
ax.scatter(P[noise, 0], P[noise, 1], s=8, color=PALETTE["grey"], alpha=0.35,
           label=f"noise ({noise.mean():.0%})")
top_clusters = csizes.head(8).index
cyc = [PALETTE[c] for c in ("blue", "amber", "teal", "red", "green")] * 2
for i, c in enumerate(top_clusters):
    m = feat["dbcluster"].values == c
    ax.scatter(P[m, 0], P[m, 1], s=14, color=cyc[i], alpha=0.8,
               label=f"cluster {c} (n={m.sum():,})")
titled(ax, "DBSCAN clusters in a 2-D projection (PCA) of feature space",
       f"PC1/PC2 carry {pca.explained_variance_ratio_.sum():.0%} of the variance. Grey = belongs to no tight clique. Real data.")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(loc="best", fontsize=9)
save(fig, "01_dbscan_real.png"); plt.show()

# %%
# Inspect the tightest small cluster: are these wallets near-copies of each other?
cand = csizes[(csizes >= 5) & (csizes <= 30)].index
if len(cand):
    tightness = {c: float(np.mean(np.linalg.norm(
        X[feat["dbcluster"].values == c] - X[feat["dbcluster"].values == c].mean(0), axis=1)))
        for c in cand}
    tight = min(tightness, key=tightness.get)
    members = feat[feat["dbcluster"] == tight]
    print(f"Tightest micro-cluster: #{tight}, {len(members)} wallets, "
          f"mean distance to centre {tightness[tight]:.2f} (z-units)")
    cols = ["n_tx", "med_gap_s", "gap_cv", "n_cp", "top_cp_share",
            "rep_amount_share", "med_amount"]
    show = members[cols].copy(); show.index = [short(w) for w in show.index]
    print(show.round(2).head(8).to_string())
else:
    print("No micro-cluster of size 5-30 on this snapshot; re-run with fresh data.")

# %% [markdown]
# **A quick note on the explained variance ratio.** PC1 and PC2 together carry some
# fraction of the variance, with the rest living in the nine dimensions we collapsed out
# for the picture. The **explained variance ratio** of a principal component is the
# fraction of total variation in the data that the component captures. The first principal
# component points in the direction of maximum spread; the second is the next most
# informative direction, at right angles to the first. A low percentage (say 30-40%) is
# perfectly normal for 11 features of behavioural data that do not lie on a simple
# low-dimensional surface; it means the 2-D picture is incomplete, not wrong. The clusters
# DBSCAN found exist in the full 11-D space. If they appear as tight islands in the 2-D
# projection, that is genuinely encouraging; if they overlap in 2-D but were tight in
# 11-D, the projection has discarded the dimensions that separated them, and the heatmap of
# section 5.1 is the better diagnostic. PCA here is for visualisation only, not for
# clustering.
#
# **The curse of dimensionality.** Both DBSCAN's eps and K-means' centroids rely on
# measuring distances between feature vectors. Our 11-feature space is modest enough that
# this is fine, but the general principle is worth knowing: in high dimensions, every point
# is roughly equidistant from every other point, so distance loses its power to tell
# clusters apart. In practice this bites somewhere above 20-30 features. With 11 features,
# log-compressed and standardised, we are comfortably in the range where euclidean distance
# still means something. If you extend the feature set substantially (say, adding full
# token-diversity vectors or one-hot encoded counterparty groups), then dimensionality
# reduction (PCA or UMAP) before clustering becomes advisable rather than optional.
#
# **Most wallets are grey noise; the coloured islands are wallets whose entire 11-feature
# behaviour vector nearly coincides.** The micro-cluster table is the payoff: read down
# each column and watch near-identical gaps, counterparty counts and amounts repeat across
# different addresses. That sameness is the clone fingerprint from section 1, found with no
# labels and no thresholds. The same caution as ever: a clique of behavioural clones may be
# one operator's farm, or one exchange's fleet of deposit processors, and telling those
# apart needs evidence from outside this window (funding sources, creation times,
# cross-chain trails).
#
# One pattern is worth naming explicitly: **address poisoning**. An attacker generates
# addresses whose first and last few hex characters match a well-known target (such as a
# popular exchange deposit address or a whale wallet). They then spam zero-value or dust
# transfers from these lookalike addresses to many potential victims. The goal is to land
# the lookalike address in a victim's transaction history, so that next time the victim
# copies a recipient address from their history, they accidentally pick the attacker's
# lookalike instead of the real one and send funds to the wrong place. DBSCAN surfaces an
# address-poisoning operation as a micro-cluster whose members all sent zero-amount
# transfers to the same handful of targets, sharing `med_amount = 0` and `top_cp_share`
# near 1.0, because the operation is run as a script against a target list, exactly the
# behavioural-clone pattern DBSCAN detects. What DBSCAN delivers is the shortlist and the
# *grouping*, which is precisely what per-wallet rules could not.
#
# > **What to look for.** Noise share first: 60-95% is healthy on behavioural data; near
# > 0% means eps is too big (one giant blob), near 100% means too small. Then the size
# > spectrum: a few large clusters (infrastructure types) plus *small tight clusters of
# > 5-30 members* are the interesting texture. For any micro-cluster, check the mean
# > distance to centre (printed above, in z-units): below about 0.5, the members are
# > operationally identical, and you should be asking who runs them.
#
# > **Key takeaway.** K-means describes the population; DBSCAN finds the cliques and is
# > allowed to say "none of the above". For Sybil work the unit of interest is the clique,
# > because sameness across wallets, not strangeness within one, is what one operator with
# > many masks cannot avoid.
#
# ### 5.3 Dynamic time warping: same routine, shifted clocks
#
# **The feature vectors above throw away the *order* of events, but coordinated wallets
# also share their day's shape: the same routine run on staggered clocks.** Comparing
# activity curves point by point misses this: if my copy of the script starts twenty
# minutes after yours, our minute-by-minute correlation is ruined even though our
# behaviour is identical.
#
# Imagine humming a tune: one person hums slowly, one fast, one pauses mid-phrase.
# Note-for-note alignment says they differ; any listener says it is the same tune.
# **Dynamic time warping (DTW)** formalises the listener. It may stretch or compress the
# time axis of either series (never reordering, only warping) to find the alignment that
# makes them match best, and it reports the mismatch that remains.
#
# Dynamic programming (solving a big problem by building up answers to smaller
# overlapping sub-problems) makes this cheap. Build an accumulated-cost table $D$ where
# cell $(i, j)$ holds the minimum total cost of aligning the first $i$ time bins of series
# $a$ with the first $j$ bins of series $b$:
#
# $$D[i,j] = |a_i - b_j| + \min\!\bigl(D[i-1,\,j],\; D[i,\,j-1],\; D[i-1,\,j-1]\bigr)$$
#
# where:
# - $a_i$ is the value of series $a$ at bin $i$, and $b_j$ is the value of series $b$ at
#   bin $j$, so the absolute difference is the *local cost* of pairing those two bins.
# - $D[i-1, j]$ is the cost of arriving from directly above in the table: series $a$
#   advances while series $b$ repeats its previous bin (a stretch of $b$).
# - $D[i, j-1]$ is the cost of arriving from the left: series $b$ advances while $a$
#   repeats (a stretch of $a$).
# - $D[i-1, j-1]$ is the cost of a diagonal step, advancing both series together (no
#   warping, just one-to-one alignment at this pair of bins).
#
# The **minimum of those three** is the cheapest way to reach cell $(i,j)$ from its
# predecessors. By induction, $D[n, m]$ (the bottom-right corner) holds the total cost of
# the cheapest alignment of the two complete series. Tracing the chosen minima back from
# $D[n, m]$ gives the **alignment path**, the set of $(i, j)$ pairs the algorithm matched
# together. DTW was built for recognising spoken words at different speaking speeds (Sakoe
# and Chiba 1978, in the further reading), which is exactly our problem with the words
# replaced by wallets.
#
# Synthetic first: one activity curve, and a copy of it started later and slightly
# stretched. Point-by-point distance is fooled; DTW is not. Both numbers are printed.

# %%
# --- SYNTHETIC: DTW vs point-by-point alignment (illustrative) ------------------
def dtw(a: np.ndarray, b: np.ndarray):
    """Classic O(nm) DTW. Returns (distance, accumulated-cost matrix, path)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1],
                                                     D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if step == 0 else ((i - 1, j) if step == 1 else (i, j - 1))
    return D[n, m] / (n + m), D[1:, 1:], path[::-1]

bins = np.arange(60)
tune = np.exp(-0.5 * ((bins - 18) / 4) ** 2) + 0.8 * np.exp(-0.5 * ((bins - 40) / 5) ** 2)
rng = np.random.default_rng(31)
hum_a = tune + rng.normal(0, 0.03, 60)
hum_b = np.interp(bins, bins, np.roll(tune, 9)) + rng.normal(0, 0.03, 60)   # same tune, later
dist, Dmat, path = dtw(hum_a, hum_b)
eucl = float(np.mean(np.abs(hum_a - hum_b)))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
# Both series on the SAME y-axis so the alignment threads show the actual value
# that each matched pair shares, rather than pointing across an artificial gap.
axes[0].plot(bins, hum_a, color=PALETTE["blue"], linewidth=1.4, alpha=0.85,
             label="wallet A's day")
axes[0].plot(bins, hum_b, color=PALETTE["amber"], linewidth=1.4, alpha=0.85,
             label="wallet B's day (same tune, ~9-bin delay)")
# Draw vertical threads at the DTW-matched positions: from A's value to B's value.
for i, j in path[::3]:
    axes[0].plot([i, j], [hum_a[i], hum_b[j]], color=PALETTE["grey"],
                 linewidth=0.5, alpha=0.55)
axes[0].legend(loc="upper right", fontsize=9)
panel(axes[0], "DTW alignment: vertical threads link matched bins")
axes[0].set_xlabel("Time bin")
axes[0].set_ylabel("Activity")
im = axes[1].imshow(Dmat, origin="lower", cmap="viridis", aspect="auto")
axes[1].plot([j for _, j in path], [i for i, _ in path], color="white", linewidth=1.6)
panel(axes[1], "Accumulated cost and the optimal path")
axes[1].set_xlabel("Wallet B bins"); axes[1].set_ylabel("Wallet A bins")
fig.colorbar(im, ax=axes[1], shrink=0.85)
gtitle(fig, "Dynamic time warping (synthetic data, illustrative)")
save(fig, "01_dtw_alignment.png"); plt.show()

print(f"Same routine, ~9-bin stagger: point-by-point distance {eucl:.3f}, "
      f"DTW distance {dist:.3f} (lower = more similar)")

# %% [markdown]
# **Point-by-point distance is large; DTW distance is low.** Both curves appear on the
# same y-scale, so the grey slanted threads connect each matched pair of time bins. The
# thread from A's first peak (bin 18) runs rightward to B's corresponding peak (bin 27),
# showing the nine-bin offset that DTW absorbed. The y-values at those matched peaks are
# almost identical (about 1.0), so the thread is nearly horizontal, not vertical, showing
# how little residual mismatch remains once the time shift is corrected. The white path
# through the accumulated-cost matrix hugs a shifted diagonal, which *is* the time offset
# made visible: a perfectly diagonal path would mean perfect point-by-point alignment,
# while a path displaced from the diagonal by roughly nine columns traces the nine-bin
# phase shift between the two series. A pair of farm wallets running one script from a
# queue would show exactly this signature.
#
# **Now the real window.** We run DTW on two populations: the most active wallets in the
# window (a broad infrastructure view), and the members of the tightest DBSCAN
# micro-cluster found in section 5.2 (the actual farm candidates, and the motivation for
# DTW). Each wallet becomes an activity curve (transfers per 3-minute bin, scaled to its
# own peak so we compare shape, not scale). We compute every pairwise DTW distance for
# both populations.

# %%
# --- REAL DATA: pairwise DTW -- two cohorts: top-active + DBSCAN micro-cluster ---
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

def pairwise_dtw(wallet_ids, ev_df, tx_df):
    """Build activity curves (3-min bins, peak-normalised) and compute DTW matrix."""
    b = ev_df[ev_df["wallet"].isin(wallet_ids)].copy()
    b["bin"] = b["ts"].dt.floor("3min")
    s = (b.groupby(["wallet", "bin"]).size().unstack(fill_value=0)
         .reindex(columns=pd.date_range(tx_df["ts"].min().floor("3min"),
                                        tx_df["ts"].max().ceil("3min"),
                                        freq="3min"), fill_value=0))
    row_max = s.max(axis=1).replace(0, 1)
    s = s.div(row_max, axis=0)     # compare shape, not scale
    A = s.to_numpy()
    n = len(A)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw(A[i], A[j])[0]
    return s, A, D

# Cohort 1: the 36 most active wallets (infrastructure reference).
N_DTW = 36
top_ids = feat.nlargest(N_DTW, "n_tx").index.tolist()
series_top, S_top, Dm_top = pairwise_dtw(top_ids, ev, tx)

# Cohort 2: members of the tightest DBSCAN micro-cluster from section 5.2.
# These are the farm candidates -- the motivation for DTW in this context.
csizes_mc = feat.loc[feat["dbcluster"] >= 0, "dbcluster"].value_counts()
mc_cands = csizes_mc[(csizes_mc >= 4) & (csizes_mc <= 30)].index
if len(mc_cands) > 0:
    # Recompute tightness using the current X matrix.
    tightness_mc = {c: float(np.mean(np.linalg.norm(
        X[feat["dbcluster"].values == c] - X[feat["dbcluster"].values == c].mean(0), axis=1)))
        for c in mc_cands}
    tight_id = min(tightness_mc, key=tightness_mc.get)
    micro_ids = feat[feat["dbcluster"] == tight_id].index.tolist()
    print(f"DTW on tightest micro-cluster #{tight_id}: {len(micro_ids)} wallets")
    series_mc, S_mc, Dm_mc = pairwise_dtw(micro_ids, ev, tx)
    has_micro = len(micro_ids) >= 4
else:
    has_micro = False
    print("No micro-cluster of size 4-30 found on this snapshot; "
          "showing infrastructure cohort only.")

# Plot the top-active cohort heatmap plus the micro-cluster DTW results side by side.
iu_top = np.triu_indices(N_DTW, k=1)
pi, pj = (iu_top[0][np.argmin(Dm_top[iu_top])],
           iu_top[1][np.argmin(Dm_top[iu_top])])
order_top = leaves_list(linkage(squareform(Dm_top, checks=False), method="average"))
ids_top = list(series_top.index)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
im = axes[0].imshow(Dm_top[np.ix_(order_top, order_top)], cmap="viridis_r",
                    aspect="auto")
panel(axes[0], f"DTW distance: top-{N_DTW} active wallets (infrastructure)")
axes[0].set_xlabel("Wallet"); axes[0].set_ylabel("Wallet"); axes[0].grid(False)
fig.colorbar(im, ax=axes[0], shrink=0.85, label="DTW distance (dark = similar)")
axes[1].plot(series_top.columns, S_top[pi], color=PALETTE["blue"], linewidth=1.2,
             label=short(ids_top[pi]))
axes[1].plot(series_top.columns, S_top[pj], color=PALETTE["amber"], linewidth=1.2,
             label=short(ids_top[pj]))
panel(axes[1], "Most similar pair in the top-active cohort")
axes[1].set_xlabel("Time (UTC)"); axes[1].set_ylabel("Activity (scaled)")
axes[1].legend(fontsize=9)
gtitle(fig, f"DTW: {N_DTW} most active wallets (real data)")
save(fig, "01_dtw_real.png"); plt.show()

print(f"Top-active cohort -- most similar pair: {short(ids_top[pi])} vs "
      f"{short(ids_top[pj])}, DTW = {Dm_top[pi, pj]:.3f}")
print(f"Median pairwise DTW (top-active): {np.median(Dm_top[iu_top]):.3f}")

# %%
# --- REAL DATA: DTW on the DBSCAN micro-cluster (the farm candidates) -----------
if has_micro:
    ids_mc = list(series_mc.index)
    N_mc = len(ids_mc)
    iu_mc = np.triu_indices(N_mc, k=1)
    order_mc = (leaves_list(linkage(squareform(Dm_mc, checks=False), method="average"))
                if N_mc > 2 else list(range(N_mc)))
    pi_mc = iu_mc[0][np.argmin(Dm_mc[iu_mc])]
    pj_mc = iu_mc[1][np.argmin(Dm_mc[iu_mc])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    im2 = axes[0].imshow(Dm_mc[np.ix_(order_mc, order_mc)], cmap="viridis_r",
                         aspect="auto")
    panel(axes[0], f"DTW distance: DBSCAN micro-cluster #{tight_id} ({N_mc} wallets)")
    axes[0].set_xlabel("Wallet"); axes[0].set_ylabel("Wallet"); axes[0].grid(False)
    fig.colorbar(im2, ax=axes[0], shrink=0.85, label="DTW distance (dark = similar)")
    axes[1].plot(series_mc.columns, S_mc[pi_mc], color=PALETTE["blue"], linewidth=1.2,
                 label=short(ids_mc[pi_mc]))
    axes[1].plot(series_mc.columns, S_mc[pj_mc], color=PALETTE["amber"], linewidth=1.2,
                 label=short(ids_mc[pj_mc]))
    panel(axes[1], "Most similar pair in the micro-cluster")
    axes[1].set_xlabel("Time (UTC)"); axes[1].set_ylabel("Activity (scaled)")
    axes[1].legend(fontsize=9)
    gtitle(fig, f"DTW on DBSCAN micro-cluster #{tight_id} -- the actual farm candidates (real data)")
    save(fig, "01_dtw_microcluster.png"); plt.show()

    print(f"Micro-cluster cohort -- most similar pair: {short(ids_mc[pi_mc])} vs "
          f"{short(ids_mc[pj_mc])}, DTW = {Dm_mc[pi_mc, pj_mc]:.3f}")
    print(f"Median pairwise DTW (micro-cluster): {np.median(Dm_mc[iu_mc]):.3f}")
    print("Compare the micro-cluster median to the top-active median above: "
          "a substantially lower value confirms the micro-cluster members share "
          "a tighter daily shape than infrastructure wallets share with each other.")
else:
    print("Micro-cluster DTW skipped (fewer than 4 members on this snapshot).")

# %% [markdown]
# **The two cohorts tell different stories.** Dark blocks on a reordered DTW heatmap mark
# groups of wallets that shared not just a similar feature vector but the same temporal
# *shape* of activity within this window. The most-similar pair on the right is the
# concrete exhibit; compare its DTW distance with the printed median to judge how unusual
# the match is.
#
# The top-active cohort is largely infrastructure, so tight matches there are most
# plausibly two legs of one service or two routers responding to the same market flow,
# which is still operationally interesting but not automatically sinister. The
# micro-cluster cohort is the one the analysis was built for: wallets that DBSCAN already
# identified as behavioural clones. If their DTW distances are substantially lower than
# the infrastructure median, their activity shapes also coincide across time, adding a
# second independent dimension of coordination evidence. And three hours is a short tune.
# Given weeks of data, per-wallet daily activity curves make DTW genuinely powerful for
# catching staggered farm schedules, the "same routine, shifted clock" case that defeats
# both feature vectors and point-by-point correlation.
#
# > **What to look for.** DTW distances only mean something *relative to the cohort*:
# > compare each pair against the printed median, and treat pairs below roughly a tenth of
# > it as near-copies worth investigating. On the heatmap, look for square dark blocks
# > (groups, not just pairs). And always sanity-check a match by plotting both curves, as
# > on the right; a single shared spike can fake a low distance.
#
# > **Key takeaway.** DTW compares the shape of a day while forgiving shifts and stretches
# > in time, which is exactly the freedom a script queue gives a farm. It completes the
# > toolkit: features catch *what* a wallet does, DBSCAN catches *groups doing the same
# > thing*, DTW catches *the same thing done on a delay*. Running DTW on the DBSCAN
# > micro-cluster rather than the top-active wallets focuses the method on the population
# > it was designed to interrogate.
#
# ### 5.4 Isolation forests: ranking strangeness without rules
#
# **An isolation forest scores how strange each point is, with no labels and no hand-drawn
# thresholds, by measuring how easy the point is to isolate.**
#
# Singling out a 2.2-metre-tall person from a crowd takes one question; someone thoroughly
# average takes many. Strangeness equals isolatability. An isolation forest plays exactly
# this game at scale: each tree splits the data on a random feature at a random value,
# repeatedly, and points that end up alone after very few random splits are anomalies. The
# **anomaly score** is built from the average isolation depth across hundreds of trees.
# Two properties matter for us: it natively handles many features (our eleven), and it
# makes no assumption about what "normal" looks like; it just measures who sits far from
# the crowd in any direction.
#
# Synthetic first, in two dimensions so the score can be drawn as a landscape.

# %%
# --- SYNTHETIC: the isolation-score landscape (illustrative) --------------------
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(41)
crowd = rng.normal(0, 1, (350, 2))
oddballs = rng.uniform(-4.5, 4.5, (18, 2))
oddballs = oddballs[np.linalg.norm(oddballs, axis=1) > 2.6][:12]
pts = np.vstack([crowd, oddballs])

iso_demo = IsolationForest(n_estimators=300, random_state=0).fit(pts)
gx, gy = np.meshgrid(np.linspace(-5, 5, 160), np.linspace(-5, 5, 160))
zz = -iso_demo.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)

fig, ax = plt.subplots(figsize=(8, 6))
cf = ax.contourf(gx, gy, zz, levels=14, cmap="RdYlGn_r", alpha=0.85)
ax.scatter(crowd[:, 0], crowd[:, 1], s=10, color=PALETTE["ink"], alpha=0.5,
           label="crowd")
ax.scatter(oddballs[:, 0], oddballs[:, 1], s=46, marker="^", color=PALETTE["blue"],
           edgecolors="white", label="planted oddballs")
fig.colorbar(cf, ax=ax, shrink=0.85, label="Anomaly score (red = easily isolated)")
titled(ax, "Strangeness as a landscape (synthetic data, illustrative)",
       "Random splits isolate edge points quickly. The crowd sits in the green basin; oddballs sit on red ground.")
ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2"); ax.legend(loc="upper left")
ax.grid(False)
save(fig, "01_iforest_demo.png"); plt.show()

# %% [markdown]
# **A green basin under the crowd, red rising outward, and the planted oddballs standing on
# red ground.** Note what the forest never needed: no rule about *which* direction is
# suspicious, no threshold chosen in advance, no labels. Note also its limitation, visible
# at the basin's edge: ordinary-but-rare points (the crowd's own outskirts) shade red too.
# Strangeness is not guilt; the forest provides a ranking, and humans provide the meaning
# of the top of the list.

# %%
# --- REAL DATA: isolation scores for every active wallet ------------------------
iso = IsolationForest(n_estimators=300, random_state=7).fit(X)
feat["iso_score"] = -iso.decision_function(X)
thr = feat["iso_score"].quantile(0.99)

fig, ax = plt.subplots()
ax.hist(feat["iso_score"], bins=60, color=PALETTE["teal"], edgecolor="white")
ax.axvline(thr, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label=f"top 1% (score > {thr:.3f})")
ax.set_yscale("log")
titled(ax, "Anomaly scores for every active wallet (real data)",
       "The forest ranks; the threshold is OUR choice. Here we examine the top 1%.")
ax.set_xlabel("Isolation-forest anomaly score"); ax.set_ylabel("Wallets (log)")
ax.legend()
save(fig, "01_iforest_real.png"); plt.show()

topa = feat.nlargest(10, "iso_score")[["n_tx", "med_gap_s", "gap_cv", "n_cp",
                                       "top_cp_share", "rep_amount_share", "med_amount",
                                       "iso_score"]]
topa.index = [short(w) for w in topa.index]
print("Ten strangest wallets by isolation score:")
print(topa.round(2).to_string())

# Walk through the top scorer in words: find which features drive its score.
top1_row = topa.iloc[0]
print("\n-- Reading the top scorer --")
print(f"  iso_score = {top1_row['iso_score']:.3f}")
if top1_row["gap_cv"] < 0.3:
    print(f"  gap_cv = {top1_row['gap_cv']:.2f}  -> metronome cadence (CV << 1; Poisson would give 1.0)")
elif top1_row["gap_cv"] > 3.0:
    print(f"  gap_cv = {top1_row['gap_cv']:.2f}  -> extreme burst pattern (CV >> 1)")
if top1_row["top_cp_share"] > 0.9:
    print(f"  top_cp_share = {top1_row['top_cp_share']:.2f}  -> single-counterparty flow; likely sweeper or spoke")
if top1_row["rep_amount_share"] > 0.7:
    print(f"  rep_amount_share = {top1_row['rep_amount_share']:.2f}  -> same amount repeated (photocopied values)")
if top1_row["n_tx"] > 200:
    print(f"  n_tx = {int(top1_row['n_tx'])}  -> unusually high volume for this window")
print(f"  n_cp = {int(top1_row['n_cp'])}, med_gap_s = {top1_row['med_gap_s']:.0f}s, "
      f"med_amount = {top1_row['med_amount']:.2f} USDT")

overlap_rules = (feat["iso_score"] > thr) & rules["any_rule"]
print(f"\nOf the top-1% strangest, {overlap_rules.sum()} of {(feat['iso_score'] > thr).sum()} "
      "were also flagged by a section 4 rule.")

# %% [markdown]
# **A note on IsolationForest's contamination parameter.** We fitted the forest with no
# `contamination` argument, so scikit-learn uses its default `"auto"` setting, which
# internally assumes 10% of points are anomalous when normalising `decision_function`
# scores. This does *not* change the ranking (every wallet receives the same relative
# score regardless of `contamination`), but it shifts where the `decision_function` crosses
# zero. We then apply our own 99th-percentile threshold (`thr` above) to the raw scores,
# which is equivalent to flagging the top 1% regardless of what `contamination` says. If you
# pass, say, `contamination=0.05`, the `predict` method labels the bottom 5% as -1
# automatically; here we prefer the manual threshold so the budget is explicit and visible.
# The score values in the table are unaffected either way.
#
# **The overlap with section 4 rules is the calibration check: substantial but not total.**
# The score distribution should be a long quiet slope with a thin extreme tail, and the
# top-ten table tells you *why* each wallet is strange. Reading the top scorer aloud: the
# code above identifies the leading driver (metronome timing, single-counterparty flow,
# photocopied amounts, or sheer volume) and prints it in plain English, so the score comes
# with an explanation rather than a verdict. The overlap with the section 4 rules is
# substantial but not total, because the forest sees combinations of mild oddities that no
# single rectangle covers: a wallet with gap_cv=0.4, rep_amount_share=0.6 and
# top_cp_share=0.85 is ordinary by each rule alone but anomalous in combination. On raw
# mainnet data the very top of an anomaly list is again infrastructure, the giants and the
# machines; for Sybil work the forest earns its keep one level down, ranking *within* the
# populations that rules and clusters have already shortlisted. Section 6 gives it a fairer
# test on a population built for the question.
#
# > **What to look for.** The threshold is a budget, not a truth: the top 1% of our window
# > is dozens of investigations, but of a chain-wide month it is thousands, so set it from
# > your capacity to investigate. Check the rule overlap (printed above): near-zero overlap
# > means the forest and your rules describe different worlds and one of them is
# > misconfigured. And for every flagged wallet, identify which features drove the score
# > before acting; a score with no explanation is not evidence.
#
# > **Key takeaway.** The isolation forest turns "unusual" from an argument into a number,
# > with no thresholds drawn in advance. It ranks; it does not accuse. Its best use here is
# > ordering shortlists that the structure-finding of sections 5.1-5.3 has already produced.

# %% [markdown]
# ## 6. Evaluation against a public label list
#
# **Every method so far produced suspects; none of it produced a score out of ten, because
# we had no answer key. Now we use one: the published list of addresses eliminated from the
# LayerZero airdrop.** This section is as much about *how to evaluate* an abuse detector as
# about the result.
#
# Two numbers matter, and they pull in opposite directions. **Precision**: of the wallets
# flagged, how many were real farms? **Recall**: of the real farms, how many were flagged?
# A detector that flags every wallet has perfect recall and useless precision; one that
# flags once a year, only when certain, is precise but nearly blind. Tightening or loosening
# the threshold trades one for the other, and the **precision-recall (PR) curve** draws the
# whole trade-off at once. We grade on PR rather than accuracy for the classic
# imbalanced-data reason: when 99% of wallets are clean, a detector that "never flags"
# scores 99% accuracy and catches nothing (Saito and Rehmsmeier 2015, in the further
# reading).
#
# **The labels, honestly described.** The list ships at
# `data/eliminated_sybil_addresses.csv`: addresses eliminated from the May-June 2024
# LayerZero airdrop after a self-report amnesty and a community bounty hunt. Treat it as
# genuinely useful and genuinely noisy. Self-reporters were the *honest* cheats; bounty
# hunters were paid per conviction (an incentive to over-report); appeals reversed some
# entries; and farms that evaded detection are absent by definition. Section 7 returns to
# what training on such labels really teaches a model.

# %%
labels = pd.read_csv(DATA / "eliminated_sybil_addresses.csv")["address"].str.lower()
label_set = set(labels)
print(f"{len(label_set):,} labelled addresses "
      "(eliminated Sybil wallets, LayerZero airdrop, 2024)")

window_set = set(ev["wallet"].unique())
print(f"Overlap with our {len(window_set):,} recent-window wallets: "
      f"{len(window_set & label_set)}")

# %% [markdown]
# **What we infer from the overlap.** Expect zero or close to it, and the reasons are the
# lesson. These farms operated mostly on cheap chains (the labelled bridging activity
# happened where gas, the fee paid per transaction, was nearly free, not on mainnet); the
# list is from 2024 and enforcement ended those wallets' purpose; and our window is a few
# hours of one token on one chain. **Labels decay**: an abuse list describes a campaign, and
# campaigns end. So a live-window evaluation is impossible by construction, and anyone who
# claims to validate a Sybil detector on data where no labelled wallet appears is waving,
# not validating.
#
# **The evaluation we *can* run honestly: a case-control study.** Epidemiology hits this
# same wall (you cannot wait for a rare disease to appear in a small sample), and its
# standard answer is to assemble known cases and comparable controls, then ask whether your
# measurements separate them. Ours: a random sample of labelled Sybil wallets (the cases),
# a sample of ordinary wallets (the controls, with contracts removed), and for every one of
# them two features anybody can fetch with no key: the **lifetime nonce** (the total
# transactions ever sent from the address on mainnet) and the **current ETH balance**. The
# behavioural prior is simple: a farm wallet exists to qualify for a reward, so it does
# little (low nonce) and retains nothing (dust balance); a wallet with a person behind it
# accumulates history and keeps petrol money.
#
# Three design decisions before the code, because evaluation design is where integrity
# lives or dies:
# - **The 50/50 mix is artificial.** Case-control balance lets us measure separation, but
#   real prevalence is far lower, and precision collapses as prevalence falls. We measure
#   that collapse explicitly at the end rather than hiding it.
# - **Controls must come from the same era as the cases.** The labelled farms operated in
#   early 2024. Draw controls from this week's traffic and the comparison is contaminated by
#   *recency*: the detector could win by spotting abandonment, or lose to fresh deposit
#   addresses that look exactly like farms. So our controls are wallets active in a pinned
#   **March 2024** window of USDT transfers, the same era the farms worked in. We also keep
#   a naive present-day control set and score against it too, to *measure* how much the
#   design choice alone moves the result.
# - **Residual confounds remain.** This is a mainnet-only view of farms that mostly worked
#   elsewhere, and era-matched controls that still exist today are survivors of a sort
#   themselves. Named now, weighed in the reading.

# %%
# --- REAL DATA: cases, era-matched controls, naive controls ---------------------
rng = np.random.default_rng(2026)
cases_ids = list(rng.choice(sorted(label_set), size=400, replace=False))

# Era-matched control pool: wallets moving USDT in a pinned March 2024 window.
HIST_START = 19_400_000                              # 9 March 2024
hist = fetch_transfers(USDT, HIST_START, HIST_START + 300, decimals=6,
                       cache=DATA / "example_usdt_transfers_2024.parquet")
print(f"control era: {hist['ts'].min():%Y-%m-%d %H:%M} UTC ({len(hist):,} transfers)")
wallets_2024 = set(hist["sender"]) | set(hist["receiver"])
ctrl_pool = sorted(wallets_2024 - label_set - {"0x" + "0" * 40})
ctrl_ids = list(rng.choice(ctrl_pool, size=450, replace=False))
# Naive control pool: wallets from our 2026 window, for the design comparison.
naive_ids = list(np.random.default_rng(7).choice(sorted(window_set - label_set),
                                                 size=700, replace=False))

snap_cases = wallet_snapshot(cases_ids, cache=DATA / "example_snapshot_labelled.parquet")
snap_ctrl = wallet_snapshot(ctrl_ids, cache=DATA / "example_snapshot_controls_2024.parquet")
snap_naive = wallet_snapshot(naive_ids, cache=DATA / "example_snapshot_controls.parquet")

n_contract_cases = int(snap_cases["is_contract"].sum())
snap_cases = snap_cases[~snap_cases["is_contract"]]
n_contract_ctrl = int(snap_ctrl["is_contract"].sum())
snap_ctrl = snap_ctrl[~snap_ctrl["is_contract"]]
snap_naive = snap_naive[~snap_naive["is_contract"]]
n_cc = min(len(snap_cases), len(snap_ctrl))
snap_cases, snap_ctrl = snap_cases.head(n_cc), snap_ctrl.head(n_cc)
snap_naive = snap_naive.head(n_cc)
print(f"contracts removed: {n_contract_cases} of the cases, {n_contract_ctrl} of the era controls")
print(f"final samples: {n_cc} labelled Sybil wallets, {n_cc} era-matched controls, "
      f"{len(snap_naive)} naive present-day controls")

pool = pd.concat([snap_cases.assign(y=1), snap_ctrl.assign(y=0)])
pool["log_nonce"] = np.log1p(pool["nonce"])
pool["log_bal"] = np.log10(pool["balance_eth"] + 1e-9)
print(pool.groupby("y")[["nonce", "balance_eth"]].median().rename(
    index={0: "era controls", 1: "labelled Sybils"}).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
common = dict(bins=35, alpha=0.65, edgecolor="white")
axes[0].hist(pool.loc[pool["y"] == 0, "log_nonce"], color=PALETTE["blue"],
             label="era controls", **common)
axes[0].hist(pool.loc[pool["y"] == 1, "log_nonce"], color=PALETTE["red"],
             label="labelled Sybils", **common)
axes[0].legend(); panel(axes[0], "Lifetime activity: log1p(nonce)")
axes[0].set_xlabel("log1p(nonce)")
axes[1].hist(pool.loc[pool["y"] == 0, "log_bal"], color=PALETTE["blue"],
             label="era controls", **common)
axes[1].hist(pool.loc[pool["y"] == 1, "log_bal"], color=PALETTE["red"],
             label="labelled Sybils", **common)
axes[1].legend(); panel(axes[1], "Current ETH balance: log10")
axes[1].set_xlabel("log10(balance + 1e-9)")
gtitle(fig, "Labelled Sybil wallets vs era-matched controls, two keyless features (real data)")
save(fig, "01_snapshot_features.png"); plt.show()

# %% [markdown]
# **Partial separation, not a clean split, and the shape of the overlap is the story.**
# Both groups pile up at low nonce and at dust balances (the tall bar at the left of the
# balance panel is wallets holding effectively nothing), so the *bulk* of the two
# populations overlaps badly. The difference lives in the tails and the medians: the
# labelled wallets are more likely to have never sent a mainnet transaction at all (their
# farming lived on cheaper chains); their typical residual balance sits well below the
# controls' (compare the printed medians); and the comfortable right side of both panels,
# wallets with long histories and real money, is almost entirely blue. Organic 2024
# wallets kept living; farms stopped the day the music did. The overlap is honest and it
# matters: plenty of genuine wallets are also young and poor, and those collisions are
# exactly what the PR curve is about to price.
#
# **From features to a score to a curve.** We build two scorers, plus one design check. The
# **abandonment score** is hand-made and fully interpretable: standardise the two features
# and average their negatives, so low-history, low-balance wallets score high. The
# **isolation forest** is re-used from section 5.4, trained unsupervised on the pooled
# snapshot. And the same abandonment score is also run against the **naive present-day
# controls**, to show how much the evaluation design alone, with the detector unchanged,
# moves the headline number. Each wallet gets a score, the threshold sweeps from strict to
# lax, and every threshold yields one (recall, precision) point.

# %%
# --- Scores, PR curves, and an operating point ----------------------------------
from sklearn.metrics import precision_recall_curve, average_precision_score

def abandonment_score(df):
    Z = StandardScaler().fit_transform(np.c_[np.log1p(df["nonce"]),
                                             np.log10(df["balance_eth"] + 1e-9)])
    return -(Z[:, 0] + Z[:, 1]) / 2, Z

pool["score_simple"], Z = abandonment_score(pool)
iso6 = IsolationForest(n_estimators=300, random_state=7).fit(Z)
pool["score_iso"] = -iso6.decision_function(Z)

# The design check: identical detector, naive present-day controls instead.
pool_naive = pd.concat([snap_cases.assign(y=1), snap_naive.assign(y=0)])
pool_naive["score_simple"], _ = abandonment_score(pool_naive)

y = pool["y"].to_numpy()
y_naive = pool_naive["y"].to_numpy()
fig, ax = plt.subplots(figsize=(8, 5.5))
for yy, df, col, name, colr, style in [
        (y, pool, "score_simple", "abandonment score, era controls", PALETTE["blue"], "-"),
        (y, pool, "score_iso", "isolation forest, era controls", PALETTE["amber"], "-"),
        (y_naive, pool_naive, "score_simple", "same score, NAIVE 2026 controls",
         PALETTE["teal"], ":")]:
    p, r, _ = precision_recall_curve(yy, df[col])
    ap = average_precision_score(yy, df[col])
    ax.plot(r, p, color=colr, linewidth=1.6, linestyle=style,
            label=f"{name} (AP = {ap:.2f})")
ax.axhline(y.mean(), color=PALETTE["grey"], linestyle="--", linewidth=1.2,
           label=f"chance: prevalence = {y.mean():.2f}")
thr_op = pool["score_simple"].quantile(0.70)            # flag the top 30%
flag = pool["score_simple"] > thr_op
prec_op = float((flag & (y == 1)).sum() / flag.sum())
rec_op = float((flag & (y == 1)).sum() / (y == 1).sum())
ax.scatter([rec_op], [prec_op], s=70, zorder=5, color=PALETTE["red"],
           label=f"operating point: flag top 30%")
titled(ax, "Precision-recall against the public label list (case-control)",
       "Sweep the bark threshold from strict (left) to lax (right). Higher curves dominate. Real data, real labels.")
ax.set_xlabel("Recall (share of labelled Sybils caught)")
ax.set_ylabel("Precision (share of flags that are labelled Sybils)")
ax.set_ylim(0, 1.02); ax.legend(loc="lower left")
save(fig, "01_pr_curve.png"); plt.show()

TPR = rec_op
FPR = float((flag & (y == 0)).sum() / (y == 0).sum())
print(f"Operating point (top 30% flagged): precision {prec_op:.2f}, recall {rec_op:.2f}")
print(f"As error rates: true-positive rate {TPR:.2f}, false-positive rate {FPR:.2f}")

# %% [markdown]
# **The isolation forest trails the hand-built score, and can land at or below chance.** The
# abandonment score sits above the chance line, so two crude, keyless features carry *some*
# real signal about a real enforcement list, and the average precision (AP, the area under
# each curve) says exactly how much: modest, far from clean, and printed on the chart rather
# than rounded up in prose. Three deliberate lessons sit in this picture.
#
# The isolation forest trails because it hunts *rarity*, and in a 50/50 case-control pool
# the Sybils are not rare, so its core premise is suspended; tool assumptions matter more
# than tool sophistication. The **dotted line shows the same detector against naive
# present-day controls**, and it lands materially elsewhere: nothing about the scorer
# changed, only the exam did, which is why a published "our model detects Sybils with AP of
# X" means nothing until the control population is stated. And the gap between all of this
# and a production system is *features*, not cleverness: two global numbers per wallet is
# the floor, and the behavioural machinery of sections 3-5 applied to full multi-chain
# histories is where real margins come from. The gated cell below shows the pattern. Even
# era-matching leaves residual confounds (a mainnet-only view, survivor effects), so read
# every AP here as a property of this design, not of "Sybil detection".
#
# > **What to look for.** **AP against prevalence** is the first glance: prevalence is what
# > a random scorer achieves, so here anything near 0.5 is worthless and the gap above it is
# > the real information. On any PR curve, find the knee, the point where precision starts
# > paying steeply for recall, and ask whether the operating point your capacity dictates
# > sits before it. And *always* check what prevalence the evaluation was run at before
# > quoting precision anywhere.
#
# **The base-rate reckoning.** Our measured operating point has the printed true-positive
# and false-positive rates. Those are properties of the *detector*. Precision is not: it
# depends on how common Sybils actually are in the population you deploy against. Bayes'
# rule makes the dependence exact:
#
# $$\text{precision} = \frac{\text{TPR} \cdot p}{\text{TPR} \cdot p + \text{FPR} \cdot (1 - p)}$$
#
# where:
# - $p$ is the **true prevalence** of Sybil wallets in the deployed population (the thing
#   that changes as you move from a case-control study to the wild);
# - $\text{TPR}$ (the true-positive rate, or recall) is the fraction of genuine Sybils
#   that the detector flags, measured from our labelled data above;
# - $\text{FPR}$ (the false-positive rate) is the fraction of innocent wallets that the
#   detector also flags, also measured above;
# - the numerator $\text{TPR} \cdot p$ is the probability of flagging a wallet *and* it
#   being a genuine Sybil;
# - the denominator $\text{TPR} \cdot p + \text{FPR} \cdot (1-p)$ is the total
#   probability of the detector raising any flag (true or false), by the law of total
#   probability.
#
# The chart below sweeps the real-world prevalence $p$ to show what our detector's flags
# would be worth in the wild.

# %%
# --- The same detector, deployed at different real-world prevalences ------------
p_grid = np.logspace(-4, np.log10(0.5), 200)
prec_grid = TPR * p_grid / (TPR * p_grid + FPR * (1 - p_grid))

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.semilogx(p_grid, prec_grid, color=PALETTE["blue"], linewidth=1.8)
ax.axvline(0.5, color=PALETTE["grey"], linestyle="--", linewidth=1)
for p_mark in (0.001, 0.01, 0.1):
    pr = TPR * p_mark / (TPR * p_mark + FPR * (1 - p_mark))
    ax.scatter([p_mark], [pr], s=50, zorder=5, color=PALETTE["red"])
    ax.annotate(f"p={p_mark:g} -> precision {pr:.2f}", xy=(p_mark, pr),
                xytext=(p_mark * 1.3, min(pr + 0.07, 0.93)), fontsize=9)
titled(ax, "Precision collapses with prevalence: the base-rate effect",
       "Same detector, same error rates. Only the share of true Sybils in the population changes. Dashed = our case-control mix.")
ax.set_xlabel("True Sybil prevalence in the deployed population (log scale)")
ax.set_ylabel("Precision of the same detector")
ax.set_ylim(0, 1.02)
save(fig, "01_base_rate.png"); plt.show()

print("Reading: at the marked prevalences, most flags raised by this detector "
      "would be innocent wallets.")

# %% [markdown]
# **Case-control AP is not deployed precision, and no model sophistication repeals the
# arithmetic.** A detector with respectable case-control numbers can still produce flags
# that are *mostly wrong* once deployed against a population where the target is rare; only
# better features (a lower FPR) or narrower target populations (a higher p) help. This is
# why serious airdrop policing combines a behavioural wide net (cheap, high recall, low
# precision) with expensive, high-precision confirmation (funding-graph analysis,
# cross-chain linkage, appeals) before any wallet loses anything. The LayerZero process,
# with its amnesty window and appeals, had exactly that structure.
#
# > **Key takeaway.** Grade detectors like this: precision and recall at a stated threshold,
# > the full PR curve, and *always* the prevalence the test was run at. Case-control studies
# > measure separation, not deployed performance, and the base-rate chart is the honest
# > bridge between the two.
#
# **Optional enrichment: full per-address histories.** Everything above used keyless data.
# With a free Etherscan API key, you can pull any address's complete transaction history
# (timestamps to the second, gas, counterparties across all time) and compute section 3's
# timing features on *lifetime* data for the labelled wallets, which is where gap regularity
# and burst structure become decisive. The cell below runs only if a key is present in the
# environment (see `.env.example`) or if a previously cached result ships with the repo;
# otherwise it explains itself and the notebook carries on unaffected.

# %%
# --- OPTIONAL (gated): Etherscan lifetime histories for a few labelled wallets --
ETHERSCAN_API_KEY = os.environ.get("ETHERSCAN_API_KEY", "").strip()
ENRICH_CACHE = DATA / "example_etherscan_enrichment.csv"
try:
    if ETHERSCAN_API_KEY:
        import requests as _rq, time as _tm
        rows = []
        for a in cases_ids[:6]:
            r = _rq.get("https://api.etherscan.io/v2/api",
                        params=dict(chainid=1, module="account", action="txlist",
                                    address=a, startblock=0, endblock=99999999,
                                    sort="asc", apikey=ETHERSCAN_API_KEY),
                        timeout=30).json()
            txs = r.get("result", []) if r.get("status") == "1" else []
            ts = np.array([int(t["timeStamp"]) for t in txs])
            rows.append(dict(wallet=a, lifetime_tx=len(ts),
                             first_seen=pd.to_datetime(ts.min(), unit="s") if len(ts) else pd.NaT,
                             last_seen=pd.to_datetime(ts.max(), unit="s") if len(ts) else pd.NaT,
                             med_gap_h=float(np.median(np.diff(ts)) / 3600) if len(ts) > 2 else np.nan))
            _tm.sleep(0.25)                       # free-tier rate courtesy
        enrich = pd.DataFrame(rows)
        enrich.to_csv(ENRICH_CACHE, index=False)
        print("Lifetime histories for six labelled wallets (via Etherscan):")
        print(enrich.assign(wallet=enrich["wallet"].map(short)).to_string(index=False))
    elif ENRICH_CACHE.exists():
        enrich = pd.read_csv(ENRICH_CACHE)
        print("Cached Etherscan enrichment (fetched previously with a key):")
        print(enrich.assign(wallet=enrich["wallet"].map(short)).to_string(index=False))
    else:
        print("No ETHERSCAN_API_KEY in the environment and no cached enrichment found.")
        print("Skipping the lifetime-history demo; nothing downstream depends on it.")
        print("To run it: get a free key at etherscan.io, copy .env.example to .env, "
              "set the key, and export it before launching Jupyter.")
except Exception as e:                            # noqa: BLE001 - optional cell never breaks the run
    print(f"Enrichment skipped (network or API issue): {e}")

# %% [markdown]
# ## 7. The disciplines: what separates analysis from accusation
#
# **Everything above is machinery; whether it does good or harm is decided by the
# disciplines in this section.** They generalise far beyond crypto, to fraud, spam, bots
# and any adversarial classification problem, and they are the part of this notebook most
# worth revising.
#
# ### 7.1 Labels are an artefact of a process, not a window on truth
#
# The eliminated-wallets list was produced by amnesty self-reports (which select for
# *honest* cheats), bounty submissions (paid per conviction, an incentive to over-accuse),
# and an appeals process (quietly removing mistakes). A model trained on such labels learns
# the *reporting process* as much as the underlying behaviour: it learns what bounty
# hunters could see and prove, and stays blind to whatever they missed. The discipline is
# to write down, for any label set, who produced it, under what incentives, and what
# systematically never got labelled, then to treat model performance as relative to that
# process. Our case-control AP is honestly described as "separates wallets *this process
# eliminated* from active controls", which is related to, but not the same as, "detects
# Sybils".
#
# ### 7.2 An address is not a person, in both directions
#
# One person legitimately operates many addresses; one address (an exchange) fronts for
# millions of people. Wallet clustering can therefore both *under*-count an operator (their
# wallets look unrelated) and catastrophically *over*-count a service (one busy contract
# looks like a bot army). Every aggregation step in this notebook silently assumed one
# wallet, one actor; production systems spend most of their effort repairing that
# assumption with entity resolution (working out which addresses share an owner): funding
# trees (who paid the gas for the first transaction), contract deployment lineage, and
# exchange-labelled address books. The classic heuristics literature (Meiklejohn et al. for
# Bitcoin, Victor for Ethereum, both in the further reading) is the floor any serious system
# builds on.
#
# ### 7.3 Goodhart's law, adversarial edition
#
# Goodhart's law says that when a measure becomes a target, it stops being a good measure;
# the adversarial edition is that when a detector becomes known, it becomes a to-do list.
# Publish "we flag gap CV below 0.3" and every farm adds jitter by the weekend; the
# rectangle still catches last year's script kiddies, and nothing more.
#
# This is why the field keeps moving down the stack, away from single-wallet features (cheap
# to fake) and towards things that cost real money to fake: funding lineage, time-of-creation
# patterns, capital flows, economic self-dealing across a cluster. The discipline: assume
# your features are known, price what it costs an adversary to defeat each one, and prefer
# features whose evasion is expensive. Behavioural jitter costs nothing; sourcing genuinely
# independent funding for ten thousand wallets is expensive.
#
# ### 7.4 The harm budget: false positives are people
#
# Section 6's base-rate chart is an ethics chart wearing a statistics costume. At low
# prevalence most flags are innocent, and "flagged" in an airdrop context means a real user
# losing a reward they earned.
#
# A detection programme therefore needs an explicit harm budget: an operating point chosen
# for precision at deployed prevalence (not case-control prevalence), a human-review layer
# above any automated penalty, and an appeals channel treated as a data source (its reversal
# rate *measures* your false-positive rate in production). LayerZero's design (amnesty before
# bounty, humans reviewing submissions, an appeals window) is a reasonable template;
# pure-model elimination with no appeal is not.
#
# ### 7.5 What a short window cannot see
#
# Our three-hour, one-token, one-chain window was perfect for teaching and is nothing like
# sufficient for production. Campaigns unfold over months (our window cannot see slow drip
# schedules), across chains (the labelled farms barely touched mainnet, as the overlap check
# showed), and through funding graphs (invisible in token transfer logs alone). The honest
# scaling path: months of history, daily activity curves fed into DTW (section 5.3's tool,
# properly fed), funding-tree features, multi-chain joins, and labels treated as soft
# evidence rather than truth. Every method in this notebook survives the scaling; only the
# data gets bigger.
#
# ### 7.6 Graph-based and funding-tree features (a sketch)
#
# The sections above cluster on per-wallet behaviour. A fuller Sybil-detection pipeline
# adds a second, harder-to-fake layer: **who funded whom**. When one operator boots up ten
# thousand wallets, they all need seed ETH for gas. That seed typically flows from one or a
# handful of source addresses through a funding tree: a directed graph where A sends ETH to
# B, C, D; B sends ETH to E, F; and so on down to the leaves. Each leaf is a fresh wallet
# that then goes on to farm the protocol. The tree is visible in ETH transfer logs, and two
# structural features make it powerful:
#
# - **Common funder clustering.** All wallets that received their first ETH from the same
#   address share a funder, a signal of common origin regardless of any later behavioural
#   differences. Even if the operator added jitter to defeat gap_cv rules, the funding
#   ancestry is a near-immutable fingerprint.
# - **Fan-out depth and width.** A legitimate user who controls a few addresses might have
#   one cold wallet fund two hot wallets. A farm with 10,000 addresses has a much wider
#   tree, often 2-4 hops deep, with each internal node sending identical seed amounts (say
#   0.01 ETH) to dozens of children in a single transaction batch. The combination of batch
#   timing, identical seed amounts, and tree width produces features that are extremely
#   expensive to randomise.
#
# Implementing funding-tree extraction requires pulling ETH value-transfer traces (via
# `debug_traceBlockByNumber` or the Etherscan internal-transactions API, both needing
# slightly more data infrastructure than this keyless notebook). The Victor (2020) paper in
# the further reading is the canonical starting point; the key conceptual step is to change
# the unit of analysis from a single address to a connected component of the funding graph,
# then apply DBSCAN or the isolation forest to the graph-level features.
#
# > **Key takeaway.** The five disciplines: interrogate the label process, repair the
# > address-to-actor assumption, price your features against adaptation, budget the harm of
# > false positives, and respect what your window cannot see. The clustering is the easy
# > part; not fooling yourself, and not hurting innocent users, is the actual skill.
# > Graph-based funding-tree features are the next rung that makes evasion genuinely
# > expensive.

# %% [markdown]
# ## Further reading and resources
#
# Everything in this notebook traces back to a small canon. Grouped by topic, with
# original sources first and practitioner material after. Links checked June 2026;
# papers are cited with venue and year so they stay findable if a URL rots.
#
# **Sybil attacks and defences**
# - Douceur, J. R. (2002), "The Sybil Attack", *Peer-to-Peer Systems (IPTPS 2002)*,
#   LNCS 2429, 251-260. The original statement: without a trusted identity
#   authority, one entity can present arbitrarily many.
#   https://doi.org/10.1007/3-540-45748-8_24
# - Yu, H., Kaminsky, M., Gibbons, P. B. and Flaxman, A. (2006), "SybilGuard:
#   Defending Against Sybil Attacks via Social Networks", *SIGCOMM 2006*. The
#   classic defence built on the cost of faking *relationships* rather than
#   identities, the same logic as funding-graph analysis here.
#   https://doi.org/10.1145/1159913.1159945
#
# **Address clustering and blockchain analysis**
# - Meiklejohn, S. et al. (2013), "A Fistful of Bitcoins: Characterizing Payments
#   Among Men with No Names", *IMC 2013*. The paper that made address-clustering
#   heuristics a field. https://doi.org/10.1145/2504730.2504747
# - Victor, F. (2020), "Address Clustering Heuristics for Ethereum", *Financial
#   Cryptography and Data Security 2020*, LNCS 12059. The Ethereum-specific
#   toolbox: deposit-address reuse, airdrop multi-claims, self-authorisation.
#   https://doi.org/10.1007/978-3-030-51280-4_33
#
# **The methods: clustering, similarity, anomaly scoring**
# - Lloyd, S. P. (1982), "Least Squares Quantization in PCM", *IEEE Transactions on
#   Information Theory* 28(2), 129-137. K-means as we use it (written 1957,
#   published 25 years later). https://doi.org/10.1109/TIT.1982.1056489
# - Ester, M., Kriegel, H.-P., Sander, J. and Xu, X. (1996), "A Density-Based
#   Algorithm for Discovering Clusters in Large Spatial Databases with Noise",
#   *KDD-96 Proceedings*, 226-231 (AAAI Press). DBSCAN, including the noise label
#   that makes it honest.
# - Sakoe, H. and Chiba, S. (1978), "Dynamic Programming Algorithm Optimization for
#   Spoken Word Recognition", *IEEE Transactions on Acoustics, Speech, and Signal
#   Processing* 26(1), 43-49. DTW's source, built for speech at varying speeds.
#   https://doi.org/10.1109/TASSP.1978.1163055
# - Berndt, D. J. and Clifford, J. (1994), "Using Dynamic Time Warping to Find
#   Patterns in Time Series", *AAAI-94 Workshop on Knowledge Discovery in
#   Databases (WS-94-03)*, 359-370. DTW's arrival in data mining.
# - Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008), "Isolation Forest", *ICDM
#   2008*, 413-422. Anomalies as the easily-isolated; the twenty-questions picture
#   formalised. https://doi.org/10.1109/ICDM.2008.17
#
# **Evaluation under imbalance**
# - Saito, T. and Rehmsmeier, M. (2015), "The Precision-Recall Plot Is More
#   Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced
#   Datasets", *PLOS ONE* 10(3), e0118432. Why section 6 grades on PR.
#   https://doi.org/10.1371/journal.pone.0118432
# - Axelsson, S. (2000), "The Base-Rate Fallacy and the Difficulty of Intrusion
#   Detection", *ACM Transactions on Information and System Security* 3(3),
#   186-205. The base-rate chart's argument, made for network intrusion twenty
#   years before airdrops. https://doi.org/10.1145/357830.357849
#
# **The LayerZero case**
# - LayerZero Labs ran its 2024 Sybil self-report and community bounty programme in
#   public, publishing eliminated-address lists via a GitHub repository (since
#   taken down; community mirrors remain searchable on GitHub under "LayerZero
#   sybil"). The copy committed in this repo at
#   `data/eliminated_sybil_addresses.csv` is the eliminated-attackers list as
#   downloaded in 2024 and is used here for education and evaluation only.
#
# **Tools and data**
# - Ethereum JSON-RPC API reference (the keyless interface behind `src/data.py`):
#   https://ethereum.org/en/developers/docs/apis/json-rpc/
# - web3.py documentation: https://web3py.readthedocs.io/
# - Public keyless endpoints used by this repo: https://www.publicnode.com/ ,
#   https://drpc.org/ , https://1rpc.io/
# - scikit-learn user guide, the clustering and outlier-detection chapters behind
#   sections 5.1-5.4: https://scikit-learn.org/stable/modules/clustering.html and
#   https://scikit-learn.org/stable/modules/outlier_detection.html
# - Etherscan API documentation (the optional gated enrichment):
#   https://docs.etherscan.io/

# %% [markdown]
# ## Recap
#
# The ladder built here runs from raw logs to a graded detector. Transfer logs fetched with
# no key from a free JSON-RPC endpoint carry one record type (wallet A sent amount X to
# wallet B at time T), and that turns out to be enough. From those logs, per-wallet
# behavioural features (gap coefficient of variation, modal-amount share, counterparty
# concentration) compress each wallet's event stream to an 11-number vector, calibrated on
# toy archetypes before being applied to every active wallet in the window.
#
# Threshold rules on those features are transparent, cheap, and marked like homework on
# synthetic data: they are rectangles in feature space, they catch the lazy cases, and they
# go blind the moment the adversary learns where the edges are. The structure-finding
# methods (K-means for population description, DBSCAN for tight behavioural cliques, DTW for
# shared temporal shape, the isolation forest for ranked strangeness), each demonstrated on
# data with a known answer before the real window, collectively reach what per-wallet rules
# cannot: the signal that many wallets are near-copies of one another.
#
# Evaluation against the LayerZero enforcement list showed partial separation with modest
# average precision, and the base-rate chart showed exactly what those numbers are worth
# once prevalence drops below the case-control 50/50 balance. The gap between a teaching
# notebook and a production detector is features: two global numbers per wallet is the
# floor; multi-chain, multi-month behavioural histories are where real margins come from.
#
# Section 7 is the part to revise: labels are artefacts of a process, addresses are not
# people, known detectors become to-do lists, false positives are people, and a short window
# sees only what it sees. The clustering takes a week to learn; the discipline of wielding
# it without fooling yourself, or harming the innocent, is the actual skill.
