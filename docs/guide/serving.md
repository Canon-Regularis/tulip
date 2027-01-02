# Serving

tulip ships a FastAPI service. It wraps one saved model behind a single HTTP
interface for typed text and uploaded audio. Build it with
`tulip.serve.create_app(model_path)`. On the CLI it is `tulip serve`.

!!! note "Optional dependency"
    The service needs the `serve` extra (FastAPI and uvicorn):
    `pip install -e ".[serve]"`. These imports are lazy, so `import tulip.serve`
    never requires them.

## Starting the service

```bash
tulip serve artifacts/synthetic-text/model
```

This loads the saved [`DialectClassifier`](../reference/pipeline.md) once at
startup. The model's task (text or audio) and its class list come from the
artifact. An endpoint that does not match the model's modality returns a `400`.

## Only load models you trust

!!! warning
    A saved model is a Python pickle (`model.joblib`), and loading a pickle can
    run any code it contains. Only load or serve a model you built yourself or
    got from a source you trust. This applies to `tulip serve`, to every other
    command that loads a saved model, and to `DialectClassifier.load` and
    `load_model` in Python.

If someone you trust publishes a model, you can check that you received the file
they meant before you load it. Ask them for the full digest that
`tulip registry resolve` prints for the model on their side. It covers both model
files, so it is not the SHA-256 of `model.joblib` alone. Get it over another
channel, not from the model's own repository: whoever can replace the model there
can replace the digest beside it.

Register the downloaded folder and print its digest. Neither command loads the
model:

```bash
tulip registry add downloads/dialect --name dialect --version 3
tulip registry resolve dialect@3
```

Compare the whole digest with the one you were given. If they differ, stop: do not
serve or load the model. The registry keeps the rejected entry, so register the
right model under another version. If they match, serve it from the registry, which
hashes the stored files again and refuses to start if they changed:

```bash
tulip serve dialect@3 --registry artifacts/registry
```

A matching digest shows that the file is the one the publisher meant. It does not
show that the publisher can be trusted.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Browser demo UI. Paste text and see the prediction. |
| `GET` | `/docs` | Browser page that lists the endpoints and lets you try them. See [API description](#api-description). |
| `GET` | `/openapi.json` | The API description, for tools. |
| `GET` | `/health` | Liveness plus model identity. |
| `POST` | `/predict/text` | Classify one text. |
| `POST` | `/predict/text/batch` | Classify many texts in one request. |
| `POST` | `/predict/audio` | Classify an uploaded audio file. |
| `GET` | `/metrics` | Prometheus [metrics](#metrics): requests, latency, predictions and abstentions. |

Responses are [`Prediction`](../reference/core.md#tulip.core.types.Prediction) JSON: the
label, the full probability distribution, top-k, and the abstention flag.

### Text

```bash
curl -X POST localhost:8000/predict/text \
  -H "content-type: application/json" \
  -d '{"text": "Jo żech je z Katowic i godom po naszymu.", "top_k": 3}'
```

`top_k` is optional and truncates the distribution. Blank text is a `400`. A text
over the [length cap](#guards) is a `400`, or a `422` above 100,000 characters. A
text request against an audio-only model is a `400`.

### Batch text

```bash
curl -X POST localhost:8000/predict/text/batch \
  -H "content-type: application/json" \
  -d '{"texts": ["Jo żech je z Katowic.", "Hej, baca się pyto."], "top_k": 3}'
```

The batch endpoint takes a list of texts. It returns a list of predictions in the
same order. This amortises HTTP overhead over many short utterances. One text that
is blank or over the length cap rejects the whole batch.

### Audio

```bash
curl -X POST "localhost:8000/predict/audio?format=wav" \
  -F "file=@clip.wav"
```

The upload suffix is checked against the accepted formats (`.wav`, `.mp3`,
`.flac`, `.ogg`, `.m4a`, `.opus`). Decoding happens later. An undecodable upload
is a `400`, not a server error.

### Health

`/health` returns these fields:

| Field | Meaning |
| --- | --- |
| `status` | `ok` |
| `version` | The tulip version. |
| `model_version`, `model_digest` | Which model is loaded. |
| `task`, `target` | The input it takes and the label level it predicts. |
| `classes`, `n_classes` | The labels it knows, and how many. |
| `abstain_threshold`, `abstain_enabled` | The threshold below which it gives no label, and whether it has one. |

### API description

`/docs` shows every endpoint with its parameters and example requests, and its "Try it
out" button sends a real request. The page loads Swagger UI from `cdn.jsdelivr.net`, so
the browser needs internet access. Each file it loads is pinned to one version and
checked against a checksum. Without internet access, use the demo page at `/` or read
`/openapi.json`. Neither loads anything from outside.

With `TULIP_SERVE_API_TOKEN` set, `/docs` and `/openapi.json` need the token too. A
browser does not send one, so `/docs` answers `401` there. Fetch the description with
`curl` instead:

```bash
curl -H "Authorization: Bearer $TULIP_SERVE_API_TOKEN" http://127.0.0.1:8000/openapi.json
```

## Observability

- **Request IDs.** Each request gets an ID. It flows through the logs and the
  response, so you can trace a prediction back to its call.
- **`/metrics`.** A Prometheus endpoint. It drops into a standard
  scrape-and-dashboard setup.

### Metrics

| Series | Type | Meaning |
| --- | --- | --- |
| `tulip_requests_total` | counter | HTTP requests, by `method`, `path` and `status`. |
| `tulip_request_duration_ms` | summary | Request time in milliseconds, by `path` (sum and count). |
| `tulip_predictions_total` | counter | Texts or clips given a label, by `label`. |
| `tulip_abstentions_total` | counter | Texts or clips the model abstained on. |
| `tulip_batch_size` | histogram | Texts per batch request. |

The last three describe the model, and count only requests that got a prediction.
Every label the model knows starts at 0, so a dialect that is never predicted
still shows up. An abstention has no label, so it is not part of
`tulip_predictions_total`. This query gives the share of inputs the model
abstained on in the last hour:

```promql
sum(increase(tulip_abstentions_total[1h]))
  / (sum(increase(tulip_predictions_total[1h])) + sum(increase(tulip_abstentions_total[1h])))
```

A model only abstains if it was trained with an `abstain_threshold`. `/health`
shows whether it has one.

`/metrics` never asks for the API token, so that scrapers can read it. Anyone who
can reach it sees which dialects are being predicted, and on a quiet server that
can reveal the result of someone else's request. If strangers can reach the
server, block `/metrics` at your proxy.

## Guards

The service is safe on loopback out of the box. Before it faces a network, enable
the guards through `TULIP_SERVE_*` environment variables. Authentication, the rate
limit, the concurrency cap, CORS and HSTS are off by default. The size caps and
security headers are on. Guards run inside the observability layer, so a rejected
request is still timed, counted, and logged.

| Variable | Effect | Default |
| --- | --- | --- |
| `TULIP_SERVE_API_TOKEN` | Require `Authorization: Bearer <token>` (except `/health`, `/metrics`). | off |
| `TULIP_SERVE_RATE_LIMIT` | Per-client requests per minute. Needs one more setting [behind a proxy](#behind-a-reverse-proxy). | off |
| `TULIP_SERVE_MAX_CONCURRENCY` | Maximum in-flight requests (`503` when full). | off |
| `TULIP_SERVE_MAX_BODY_BYTES` | Request-body ceiling, enforced before buffering (`413`). | 32 MiB |
| `TULIP_SERVE_MAX_BATCH` | Maximum texts per batch call (`400`). Cannot be raised above 512 (`422`). | 512 |
| `TULIP_SERVE_MAX_TEXT_CHARS` | Maximum characters in one text, alone or in a batch (`400`). Cannot be raised above 100,000 (`422`). | 10,000 |
| `TULIP_SERVE_CORS_ORIGINS` | Comma-separated allowed CORS origins. | off |
| `TULIP_SERVE_SECURITY_HEADERS` | Add `X-Content-Type-Options`, CSP, and more. | on |
| `TULIP_SERVE_HSTS` | Add `Strict-Transport-Security` (HTTPS only). | off |

The body-size guard is the important one. `POST /predict/audio` reads the whole
upload into memory. The ceiling rejects an oversized upload with a `413` before
any of it is buffered.

The text-length cap protects the text endpoints. It is checked after the body is
read but before the model runs. Turning a text into features takes memory and time
in proportion to its length, so one very long text could exhaust the server.
Setting the cap above 100,000 is a startup error, and a request with a text longer
than that is always a `422`. Zero or a negative value means the default, so the
cap cannot be turned off.

The two text caps multiply: a batch may hold 512 texts of 10,000 characters each.
Such a batch needs little memory, but it kept the demo model busy for about 25
seconds on a laptop. Lower `TULIP_SERVE_MAX_BATCH` as well on a server that
strangers can reach.

If you find a way past a guard, report it privately, as the
[security policy](https://github.com/Canon-Regularis/tulip/blob/main/.github/SECURITY.md)
describes, not in a public issue.

### Behind a reverse proxy

The rate limiter counts requests per client address. When a proxy on another
machine or in another container forwards the requests, they all seem to come from
the proxy, so every user shares one limit. The proxy sends the real address in
the `X-Forwarded-For` header, but the server ignores that header unless it
trusts the proxy.

Set `FORWARDED_ALLOW_IPS` to the address the proxy connects from. It is read by
uvicorn, the server under `tulip serve`, so it has no `TULIP_SERVE_` prefix:

```bash
FORWARDED_ALLOW_IPS=10.0.0.5 TULIP_SERVE_RATE_LIMIT=60 \
  tulip serve artifacts/run/model --host 0.0.0.0
```

It takes a comma-separated list of addresses and ranges, such as
`10.0.0.5,10.1.0.0/24`. When it is not set, only loopback is trusted, which is
enough for a proxy that runs on the same machine and connects to `127.0.0.1`.

!!! warning "Trust only the proxy"

    Whoever connects from a trusted address can write any client address into the
    header and so avoid the limit. Keep the list narrow, and make sure clients
    cannot reach tulip from an address on it.

    Avoid `*`. It trusts every connection and believes the first address in the
    header. Many proxies add to the header instead of replacing it, and then the
    client chooses that first address.

The proxy must also not pass on a header that the client made up. For a proxy
that clients connect to directly:

- **Caddy** and **Traefik** replace the client's header by default and need no
  extra setting.
- **nginx** passes the client's header through unchanged. Add this line next to
  `proxy_pass`, also when nginx runs on the same machine as tulip:

    ```nginx
    proxy_set_header X-Forwarded-For $remote_addr;
    ```

With several proxies in a row, the ones behind the first must add to the header
instead of replacing it, and `FORWARDED_ALLOW_IPS` must list them all.

To check the setup, read the access log that `tulip serve` prints. Each line
shows the address the rate limiter uses. Before you trust the proxy, that
is the proxy's own address, which is the value to put in the list. Afterwards,
send a request through the proxy with a made-up address:

```bash
curl -H "X-Forwarded-For: 203.0.113.7" https://tulip.example.com/health
```

The log should show your real address. If it shows `203.0.113.7`, clients can
avoid the limit. If it still shows the proxy, the proxy is not trusted yet or
does not send the header. If it shows another internal address, the proxy itself
does not see the real client.

## Model registry and versioning

For anything beyond a single model directory, register artifacts in a
content-addressed [model registry](../reference/deploy.md). Each `(name, version)`
gets a SHA-256 digest and a lifecycle stage. One command promotes or rolls back
the production model.

```bash
tulip registry add artifacts/run/model --name dialect --version 1 \
  --report artifacts/run/report_test.json
tulip registry promote dialect 1            # to production; archives the previous one
tulip registry rollback dialect             # one-command rollback
tulip serve dialect@production --registry artifacts/registry
```

Serving from the registry stamps `X-Model-Version` and `X-Model-Digest` on every
prediction. A client or an audit can then tell which artifact answered. Before
loading, `tulip serve` hashes the stored files again and refuses to start if
they no longer match the registered digest (`tulip registry push` makes the same
check). Adding the same model again repairs a damaged copy.

## Publishing a model to the Hugging Face Hub

`tulip registry push` publishes a registered version to a Hub model repository
as a single commit: the artifact directory, unchanged, and a README rendered
from the model card. The commit also removes every other file in the
repository except the Hub's own `.gitattributes`, so the repository holds
exactly that version, and `DialectClassifier.load` works on a
`snapshot_download` of it. The README warns readers to
[load only models they trust](#only-load-models-you-trust). Credentials come from
the `huggingface_hub` login or the `HF_TOKEN` environment variable; tulip never
stores a token. Needs the `hf` extra.

```bash
tulip registry push dialect@production --repo-id someone/tulip-dialect \
  --spec model-card.yaml
```

### The model-card spec

`--spec` names a YAML file with the facts no artifact records: the licence, what the
model is for, what it was trained and tested on, and where it fails. Start from
`benchmarks/model-cards/real-text.yaml`, or see `synthetic.yaml` beside it for a
complete one. Preview the card before you push:

```bash
tulip card model artifacts/run/model --spec model-card.yaml --allow-placeholders
```

| Field | Needed for a push | Content |
| :--- | :--- | :--- |
| `license` | Yes | A [Hub licence id](https://huggingface.co/docs/hub/repositories-licenses) such as `apache-2.0`, or `other`. `unknown` does not count. |
| `license_name`, `license_link` | With `license: other` | The licence's name and an `https://` link to its text. |
| `intended_use`, `training_data`, `evaluation_data`, `limitations` | Yes | Prose. |
| `out_of_scope_uses`, `ethical_considerations` | No | Prose, added after tulip's own warning. |
| `datasets` | No | Hub dataset ids (`owner/name`). Describe other corpora in `training_data`. |

A push without a licence, with a blank section, or with a `TODO` left in the file is
refused before anything reaches the Hub. A dialect hints at where a person comes from,
so every card also says that the model must not be used to identify or profile people.
No field removes that warning, and text that could hide it on the page, raw HTML or
a code block left open, is refused.

If your corpora may not be redistributed, check that your permission covers
publishing a model trained on them before you choose a licence.

### Versions and tags

Each push is tagged `<name>-<version>` (for example `dialect-3`), and the
README's usage snippet downloads that tag, so a copied snippet keeps loading
the same version after newer ones are pushed:

<!-- not run: needs a published repository on the Hub -->
```python
from huggingface_hub import snapshot_download

path = snapshot_download("someone/tulip-dialect", revision="dialect-3")
```

Pushing a version that already has a tag is refused before anything changes.
Pass `--force` to commit it again and move the tag. Every push is recorded on
the registry entry, and `tulip registry resolve dialect@3` lists where that
version was published, with the tag and the Hub commit.

A name and version must form a valid tag. Use letters, digits, `.`, `_` and
`-`, start the name with a letter or digit, and do not use `..` or end the
version with `.` or `.lock`. Two versions can map to the same tag (`dia-x@1`
and `dia@x-1` are both `dia-x-1`). A tag that already holds a different
version is never moved, even with `--force`.

## Docker image

`Dockerfile.serve` builds a production serving image. It installs the exact
dependency versions in `uv.lock`, so every rebuild serves with the same numpy,
scikit-learn and FastAPI. The build trains the small synthetic
baseline in-process, so the container serves a working model and the demo page
at `/` with no setup:

```bash
docker build -f Dockerfile.serve -t tulip-serve .
docker run --rm -p 8000:8000 tulip-serve
```

To serve your own model, mount its saved directory and override the command.
Mount [only a model you trust](#only-load-models-you-trust), because the container
loads it at startup:

```bash
docker run --rm -p 8000:8000 -v "$PWD/my-model:/model" tulip-serve \
  tulip serve /model --host 0.0.0.0
```

The listen port honours the `PORT` environment variable, so the same image runs
on platforms that inject one. A Hugging Face Space with the Docker SDK can point
at this file directly; set `app_port: 8000` in the Space README or rely on the
injected `PORT`.

### The rate limit in a container

[Behind a proxy](#behind-a-reverse-proxy), a container needs
`FORWARDED_ALLOW_IPS` too, because the proxy does not reach it over loopback.
Pass it with `-e`. The address to trust depends on where the proxy runs:

- **On the Docker host.** Publish the port to the host only, with
  `-p 127.0.0.1:8000:8000`, and point the proxy at `127.0.0.1:8000`. On Linux the
  container then sees the gateway of its Docker network, which
  `docker network inspect bridge` prints for the default network.
- **In another container.** Put both containers on one network that you create,
  do not publish tulip's port, and trust that network's subnet. A container's own
  address can change when it restarts. This trusts every container on the network.

Do not trust the gateway while the port is open to everyone, as with
`-p 8000:8000`. Some outside connections also reach the container from the gateway
address, and those clients could then avoid the limit.

Docker Desktop is different. Users report that a container there sees one internal
Docker address for every client. A proxy in a container then passes that address
on, and all clients still share one limit. Run the proxy outside Docker, or use
Docker Engine on Linux.

Hugging Face does not document which addresses its proxy uses for Spaces, or what
it does with the header. Users have reported several changing addresses inside
`10.0.0.0/8`. Read the addresses in your Space's log first, set
`FORWARDED_ALLOW_IPS` as a Space variable to a range that covers them, and then
run the check with the made-up address.

## Programmatic use

`create_app` returns a plain `fastapi.FastAPI` instance. You can mount it in a
larger app or drive it with `TestClient`:

```python
from tulip.serve import create_app

app = create_app("artifacts/synthetic-text/model")
```

See [`create_app`](../reference/deploy.md#tulip.serve.create_app) for its parameters. The
running service [describes its requests and predictions](#api-description) at `/docs` and
`/openapi.json`.
