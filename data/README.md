# Data fixtures

Cached public Ethereum on-chain data, committed so the notebook runs offline with no API key.
Everything is derived from keyless public JSON-RPC (`eth_getLogs` ERC-20 `Transfer` events),
which pins every notebook number to a reproducible state.

- `example_usdt_transfers.parquet`, `example_usdt_transfers_2024.parquet` -- cached USDT
  `Transfer` logs for the analysed block windows.
- `example_snapshot_labelled.parquet` -- per-wallet labelled snapshot (features plus labels).
- `example_snapshot_controls.parquet`, `example_snapshot_controls_2024.parquet` -- era-matched
  control wallets for the case-control evaluation.
- `eliminated_sybil_addresses.csv` -- the public list of addresses eliminated from the 2024
  LayerZero airdrop, used as ground truth.

Regenerate via the data layer (`src/data.py`). Public on-chain and public enforcement-list
data only.
