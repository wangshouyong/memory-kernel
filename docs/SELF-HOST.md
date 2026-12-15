# Self-host a signed memory API

Run the commands from the extracted source directory in a POSIX shell. Use Python 3.10+ with a new virtual environment. The default searcher uses local BM25. No external language model is needed.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[crypto]'
python examples/quickstart.py
```

## Create a test ledger once

Generate separate random secrets for signing and HTTP authentication. Keep the signing key in a secret manager before ending this session. Subsequent runs must load the original key. Losing the key prevents reopening the signed ledger. The signed ledger contains readable text. Restrict access to the directory and use encrypted storage when required.

```sh
umask 077
export PLANZ_LEDGER_KEY=$(python -c 'import secrets; print(secrets.token_hex(32))')
export PLANZ_API_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
export PLANZ_API_STATE_DIR="$PWD/data/state"
export PLANZ_API_LEDGER_PATH="$PWD/data/ledger.jsonl"
mkdir -p data
python - <<'PY'
import os
from pathlib import Path
from memory_kernel import AnchorLedger
path = Path(os.environ['PLANZ_API_LEDGER_PATH'])
if path.exists():
    raise SystemExit('Use a fresh directory for this example')
ledger = AnchorLedger(path, bytes.fromhex(os.environ['PLANZ_LEDGER_KEY']))
ledger.append('The cobalt umbrella is in the workshop.', source_id='example', episode_id='demo', turn_index=0, speaker='user')
print(ledger.verify_chain())
PY
```

Use one writer per ledger. Run the API with the same environment. The example uses the shell background operator so the client inherits the same token.

```sh
python -m planz_api serve --host 127.0.0.1 --port 3460 &
server_pid=$!
# Wait for the listening message before running the next commands.
python -m planz_api health
python -m planz_api search --query cobalt --top-k 3
kill "$server_pid"
wait "$server_pid" || true
```

The search should return the workshop record. A health response only confirms service availability. Check a known record after a restore. Back up the ledger, API state, decision logs and any slot data together, and store keys separately. Verify a copy before switching releases. Never publish the data directory or local environment.

## Run in Docker

Build from the release root. Reuse the two exported secrets above. Start with a new named volume for an empty persistent API. The container runs as UID 10001. An existing bind mount must grant that user access. A fresh empty volume contains no previous notes. Stop any previous server using the port first.

```sh
docker build -t memory-kernel:local .
docker run --rm -d --name memory-example -p 127.0.0.1:3460:3460 -v memory-example-data:/data -e PLANZ_LEDGER_KEY -e PLANZ_API_TOKEN memory-kernel:local
python -m planz_api health
docker stop memory-example
```

Only expose the service to trusted clients. Anyone with the service token can use state-changing routes. Use TLS and separate authenticated tenant boundaries before remote access. Use your deployment platform's secret store in production.

## Integrate retrieval and verification

`examples/quickstart.py` demonstrates authenticated HTTP search, lexical recovery, exact quote verification and independent enforcement. Pass a scoped search function and a `clean` filter to `supplement_recall` for application use. The optional `complete` callback can receive text from the current question and recent messages. Leave it unset for local lexical recovery only. Check for partial failures in the returned statistics. Keep original records available for attribution and apply the same permissions on follow-up queries.

The optional `dense` extra installs ONNX runtime and tokenization libraries. Verify the model license, vector dimensions and corpus alignment before opting in. `planz_slotstore` requires a distinct slot key and its own upstream configuration. Use separate test data before connecting a real model. Use `python -m planz_api --help` for the available client commands.
