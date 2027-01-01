# Deployment and serving

The model registry and the serving guard configuration. See the
[Serving guide](../guide/serving.md) for the walk-through.

## Model registry

A content-addressed store over the persisted model artifacts. It adds versioned
entries, SHA-256 integrity, and a staging-to-production promotion flow with
one-command rollback.

::: tulip.deploy.ModelRegistry

::: tulip.deploy.RegistryEntry

::: tulip.deploy.Stage

::: tulip.deploy.artifact_digest

## Hugging Face Hub

Publish a registered version to a Hub model repository as one commit and one
tag, and record where it went on the registry entry.

!!! warning
    A saved model is a Python pickle, and loading a pickle can run any code it
    contains. Only load a model from the Hub if you trust its publisher. See
    [Only load models you trust](../guide/serving.md#only-load-models-you-trust).

::: tulip.deploy.push_to_hub

::: tulip.deploy.hub_tag

::: tulip.deploy.hub_readme

::: tulip.deploy.HubPublication

## Serving

`create_app` builds the web app that `tulip serve` runs.

::: tulip.serve.create_app

## Serving settings

Environment-driven configuration for the serving guards: auth, rate limit,
concurrency cap, request-body ceiling, CORS, and security headers.

::: tulip.serve.settings.ServeSettings
