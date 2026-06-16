"""Free, keyless Ethereum data access for the notebook.

Everything here runs against public JSON-RPC endpoints that need no account and no
API key. Three tools:

- ``rpc`` / ``rpc_batch``  : JSON-RPC calls with endpoint failover, retry, and
  many-calls-per-HTTP-request batching (with a sequential fallback).
- ``fetch_transfers``      : chunked ``eth_getLogs`` for ERC-20 Transfer events,
  decoded into a tidy DataFrame and cached as Parquet so re-runs are instant and
  reproducible.
- ``wallet_snapshot``      : point lookups (lifetime nonce, ETH balance, is it a
  contract) for a list of addresses, batched and cached.

Public endpoints differ in their ``eth_getLogs`` limits (some cap the block range,
some cap the result count), so the fetcher splits any failing range in half and
retries, down to a small floor, before giving up.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

# Free, keyless public endpoints, in preference order. All speak standard JSON-RPC.
RPC_ENDPOINTS = [
    "https://ethereum-rpc.publicnode.com",
    "https://eth.drpc.org",
    "https://1rpc.io/eth",
    "https://cloudflare-eth.com",
]

# keccak256("Transfer(address,address,uint256)") , the topic0 of every ERC-20 transfer.
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

HEADERS = {"Content-Type": "application/json",
           "User-Agent": "sybil-detect-educational-notebook/1.0"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_session = requests.Session()


def _post(payload, timeout: int = 60):
    """POST a JSON-RPC payload, walking the endpoint list until one answers."""
    last_err: Exception | None = None
    for endpoint in RPC_ENDPOINTS:
        for attempt in range(2):
            try:
                r = _session.post(endpoint, json=payload, headers=HEADERS, timeout=timeout)
                r.raise_for_status()
                out = r.json()
                if isinstance(out, dict) and "error" in out:
                    raise RuntimeError(f"{endpoint}: {out['error']}")
                return out
            except Exception as e:  # noqa: BLE001 - failover by design
                last_err = e
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"all RPC endpoints failed; last error: {last_err}")


def rpc(method: str, params: list):
    """One JSON-RPC call with failover. Returns the ``result`` field."""
    return _post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})["result"]


def rpc_batch(calls: list[tuple[str, list]], chunk: int = 100) -> list:
    """Many JSON-RPC calls, batched into few HTTP requests.

    ``calls`` is a list of (method, params). Results come back in the same order.
    Falls back to sequential single calls if an endpoint rejects batching.
    """
    results: list = [None] * len(calls)
    for lo in range(0, len(calls), chunk):
        part = calls[lo:lo + chunk]
        payload = [{"jsonrpc": "2.0", "id": i, "method": m, "params": p}
                   for i, (m, p) in enumerate(part)]
        try:
            out = _post(payload)
            if not isinstance(out, list):
                raise RuntimeError("endpoint did not return a batch response")
            by_id = {o["id"]: o for o in out}
            for i in range(len(part)):
                o = by_id[i]
                if "error" in o:
                    raise RuntimeError(o["error"])
                results[lo + i] = o["result"]
        except Exception:  # noqa: BLE001 - graceful degradation to single calls
            for i, (m, p) in enumerate(part):
                results[lo + i] = rpc(m, p)
    return results


def latest_block() -> int:
    return int(rpc("eth_blockNumber", []), 16)


def block_timestamp(block: int) -> int:
    """Unix timestamp of a block (one call)."""
    return int(rpc("eth_getBlockByNumber", [hex(block), False])["timestamp"], 16)


def _get_logs(token: str, from_block: int, to_block: int) -> list[dict]:
    """eth_getLogs for one block range, splitting in half on provider limits."""
    try:
        return rpc("eth_getLogs", [{"fromBlock": hex(from_block), "toBlock": hex(to_block),
                                    "address": token, "topics": [TRANSFER_TOPIC]}])
    except RuntimeError:
        if to_block - from_block < 10:
            raise
        mid = (from_block + to_block) // 2
        return _get_logs(token, from_block, mid) + _get_logs(token, mid + 1, to_block)


def fetch_transfers(token: str, start_block: int, end_block: int,
                    decimals: int = 6, chunk: int = 80,
                    cache: Path | str | None = None) -> pd.DataFrame:
    """All ERC-20 Transfer events for ``token`` over a block range, as a DataFrame.

    Columns: block, log_index, sender, receiver, amount (token units), ts
    (approximate UTC time, interpolated between the first and last block's real
    timestamps; post-merge Ethereum targets one block per 12 seconds).

    If ``cache`` exists it is loaded instead of fetching, which both speeds up
    re-runs and pins the notebook to a reproducible snapshot.
    """
    if cache is not None:
        cache = Path(cache)
        if cache.exists():
            df = pd.read_parquet(cache)
            print(f"loaded cached snapshot: {cache.name} "
                  f"({len(df):,} transfers, blocks {df['block'].min():,}-{df['block'].max():,})")
            return df

    rows = []
    for fb in range(start_block, end_block + 1, chunk):
        tb = min(fb + chunk - 1, end_block)
        for log in _get_logs(token, fb, tb):
            if len(log["topics"]) != 3:          # non-standard event, skip
                continue
            rows.append({
                "block": int(log["blockNumber"], 16),
                "log_index": int(log["logIndex"], 16),
                "sender": "0x" + log["topics"][1][-40:].lower(),
                "receiver": "0x" + log["topics"][2][-40:].lower(),
                "amount": int(log["data"], 16) / 10 ** decimals,
            })
    df = pd.DataFrame(rows).sort_values(["block", "log_index"]).reset_index(drop=True)

    # Approximate per-transfer times: real timestamps for the window's first and last
    # block, linear interpolation in between (slots are 12 seconds, bar missed slots).
    t0, t1 = block_timestamp(start_block), block_timestamp(end_block)
    frac = (df["block"] - start_block) / max(end_block - start_block, 1)
    df["ts"] = pd.to_datetime(t0 + frac * (t1 - t0), unit="s", utc=True)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
        print(f"fetched {len(df):,} transfers and cached to {cache.name}")
    return df


def wallet_snapshot(addresses: list[str], cache: Path | str | None = None) -> pd.DataFrame:
    """Current-state snapshot for a list of addresses, via batched keyless RPC.

    Columns: nonce (lifetime outgoing transaction count on mainnet), balance_eth,
    is_contract. Cached as Parquet when ``cache`` is given.
    """
    if cache is not None:
        cache = Path(cache)
        if cache.exists():
            df = pd.read_parquet(cache)
            print(f"loaded cached snapshot: {cache.name} ({len(df):,} addresses)")
            return df

    addresses = [a.lower() for a in addresses]
    calls: list[tuple[str, list]] = []
    for a in addresses:
        calls += [("eth_getTransactionCount", [a, "latest"]),
                  ("eth_getBalance", [a, "latest"]),
                  ("eth_getCode", [a, "latest"])]
    out = rpc_batch(calls, chunk=120)
    df = pd.DataFrame({
        "wallet": addresses,
        "nonce": [int(out[3 * i], 16) for i in range(len(addresses))],
        "balance_eth": [int(out[3 * i + 1], 16) / 1e18 for i in range(len(addresses))],
        "is_contract": [out[3 * i + 2] not in ("0x", "0x0", None) for i in range(len(addresses))],
    }).set_index("wallet")

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
        print(f"fetched snapshot for {len(df):,} addresses and cached to {cache.name}")
    return df
