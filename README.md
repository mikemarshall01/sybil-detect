# On-Chain Sybil Detection: Behavioural Wallet Clustering

A hands-on, **free-data** walkthrough of Sybil and abuse detection on Ethereum: turn raw
ERC-20 transfer logs into per-wallet behavioural fingerprints, flag automation with
transparent rules, find coordinated wallet groups with clustering and time-series
similarity, and grade the whole approach against a **real public enforcement list** of
14,195 wallets eliminated from the 2024 LayerZero airdrop. Written to be read as much
as run.

Built on free public JSON-RPC endpoints with **no API key required**, and shipped with
pinned data snapshots so every number reproduces exactly, even offline. Part of a wider
crypto-quant handbook.

## About

This notebook began as my own notes while I taught myself on-chain Sybil and abuse
detection, turning raw Ethereum transfer logs into per-wallet behavioural fingerprints. I
have tidied and organised it and put it online freely, in the hope that it is useful to
others working through the same concepts. The emphasis is on explaining the ideas clearly,
on free and public data. This is educational and illustrative work rather than production
code or formal research, and any figures are there to illustrate the method rather than to
report results. It is freely available under the MIT licence. Feedback and corrections are
welcome. Provided as is, for educational use, with no warranty.

---

## What you will learn

| Concept | What it is | Where |
|---|---|---|
| The **Sybil attack** | one operator, many identities, and why per-address rewards invite it | §1 |
| **ERC-20 Transfer logs** | the chain's badge log, fetched keylessly via `eth_getLogs` with endpoint failover | §2 |
| **Behavioural features** | timing rhythm (gap CV), photocopied amounts, counterparty concentration, burstiness | §3 |
| **Threshold heuristics** | transparent rules marked like homework on synthetic truth, and their cliff edges | §4 |
| **K-means + elbow** | what kinds of wallet exist; choosing k with inertia and silhouettes | §5.1 |
| **DBSCAN** | dense micro-cliques of near-identical wallets, with an honest "noise" label | §5.2 |
| **Dynamic time warping** | the same routine on staggered clocks, aligned by dynamic programming | §5.3 |
| **Isolation forests** | strangeness as isolatability, with no hand-drawn thresholds | §5.4 |
| **Precision / recall / PR curves** | grading a detector against real labels via a case-control design | §6 |
| **The base-rate effect** | why precision collapses at deployment prevalence, and the harm budget | §6-7 |

Every concept follows the same ladder: an everyday picture first, a synthetic
demonstration where the answer is known by construction, then the real data, then the
honest interpretation.

## Example output

The notebook profiles every active wallet in a pinned three-hour window of USDT
transfers (~160k transfers, ~58k wallets seen, ~8k active enough to feature). DBSCAN
surfaces genuine behavioural cliques, including a micro-cluster of six wallets with
identical zero-value transfer patterns, the behavioural-clone shape that address-poisoning scripts also produce. The
case-control evaluation against the public label list reaches **average precision 0.71
versus a 0.50 chance baseline** with era-matched controls, using just two keyless
features (lifetime nonce, residual balance); the same detector scores 0.56 against
naively chosen controls, and an isolation forest lands *below* chance, both deliberate
lessons in evaluation design. The closing chart prices what any of those flags would be
worth at realistic deployment prevalences.

| | |
|---|---|
| ![Toy wallet rhythms](assets/01_toy_raster.png) | ![Real rhythm line-up](assets/01_rules_real.png) |
| ![DBSCAN cliques](assets/01_dbscan_real.png) | ![PR curve vs public labels](assets/01_pr_curve.png) |

> The notebook is explicit about what the evaluation does and does not show: labels are
> noisy and adversarially produced, case-control prevalence is artificial, addresses are
> not people, and the base-rate chart is the honest bridge to deployment.

## Data

- **On-chain:** free public Ethereum JSON-RPC (PublicNode / dRPC / 1RPC / Cloudflare,
  rotated automatically) via `eth_getLogs` and batched point lookups. No key, no
  account.
- **Labels:** the publicly released list of addresses eliminated from the 2024
  LayerZero airdrop Sybil programme, committed at `data/eliminated_sybil_addresses.csv`
  (the original repository has been taken down; community mirrors remain). Used for
  education and evaluation only.
- **Snapshots:** the fetched transfer window and wallet snapshots are cached as
  Parquet and **committed**, so the notebook runs keyless and reproduces exactly from the committed snapshots.
  Delete `data/example_*.parquet` to pull a fresh window.

## Run it

```bash
git clone <this-repo> && cd sybil-detect
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# If `python -m venv` reports "ensurepip is not available" (some minimal Ubuntu/WSL setups),
# either install the venv package once:   sudo apt install -y python3-venv python3-pip
# or bootstrap pip into the venv:          curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python

# No API key needed. One OPTIONAL enrichment cell uses ETHERSCAN_API_KEY if present
# (copy .env.example to .env); without it the cell skips itself harmlessly.

# Option A: open the notebook
jupyter notebook notebooks/01_sybil_wallet_clustering.ipynb

# Option B: re-run headless from the .py source (jupytext keeps .py and .ipynb in sync)
jupytext --to notebook notebooks/01_sybil_wallet_clustering.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_sybil_wallet_clustering.ipynb
```

### Optional Etherscan key

This runs **keyless** on committed on-chain data fixtures (the transfer window and the eliminated-Sybil list are committed as files). One optional enrichment cell uses an `ETHERSCAN_API_KEY` to pull a few wallets' lifetime histories; without a key that cell is skipped and nothing downstream depends on it. To run it, get a free key at [etherscan.io/apis](https://etherscan.io/apis), copy `.env.example` to `.env`, set the key, and export it before launching Jupyter.

## Structure

```
sybil-detect/
├── notebooks/
│   └── 01_sybil_wallet_clustering.ipynb   # the walkthrough (executed, charts inline)
│   └── 01_sybil_wallet_clustering.py      # same notebook as a readable .py (jupytext)
├── src/
│   ├── data.py     # keyless JSON-RPC client: failover, batching, getLogs, Parquet cache
│   └── style.py    # shared house chart style (consistent look across the handbook)
├── assets/         # rendered charts (committed, so they show in this README)
├── data/           # pinned snapshots + public label list (committed); fresh fetches land here
├── requirements.txt
└── .env.example
```

## Caveats

This is an **educational** walkthrough, not an accusation engine and not a production
abuse system. Addresses are not people: one human runs many wallets, one exchange
address fronts for millions. Behavioural features flag automation and coordination, not
intent. The label list is noisy and produced by an adversarial bounty process. The
window is three hours of one token on one chain; real campaigns live across months and
chains. The notebook states each of these limits where it bites, and section 7 collects
the disciplines (label provenance, Goodhart adaptation, base rates, harm budgets) that
decide whether any of this is used responsibly.

## Licence

MIT.
