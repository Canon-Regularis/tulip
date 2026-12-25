# Security policy

## Supported versions

tulip is before 1.0, so only the latest minor release gets security fixes.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | yes       |
| older   | no        |

## Reporting a vulnerability

Report a vulnerability privately through GitHub:
<https://github.com/Canon-Regularis/tulip/security/advisories/new>
(the **Report a vulnerability** button on the repository's Security tab). Please
do not open a public issue, pull request or discussion for it.

A useful report says:

- the version, from `tulip --version`;
- how to reproduce the problem, ideally with a minimal request or script;
- what an attacker gains;
- for the HTTP service, which `TULIP_SERVE_*` settings were in use.

## What happens next

- Within 7 days: we acknowledge the report.
- Within 14 days: we confirm whether it is a vulnerability, how severe it is,
  and what we plan to do.
- Within 90 days: we aim to release a fix. We agree the disclosure date with you,
  and publish a GitHub security advisory when the fix is out. The advisory
  credits you, unless you would rather stay anonymous.

If a report turns out not to be a vulnerability, we say why. If it is a bug in a
dependency, we help you report it upstream.

## Scope

In scope:

- `tulip serve`, the HTTP inference service: authentication, rate and
  concurrency limits, the body-size, batch and text-length guards, upload
  handling, and the responses it returns;
- the Docker images built from `Dockerfile.serve` and `Dockerfile`;
- the released wheel and source distribution.

Out of scope:

- Loading a model you do not trust. A tulip model artifact stores the estimator
  with joblib, and loading it unpickles the file, which can run code. Load only
  artifacts you built yourself or got from a source you trust. The serving guide
  shows [how to check one before loading it](https://canon-regularis.github.io/tulip/guide/serving/#only-load-models-you-trust).
- An advisory in a dependency that has no tulip-specific impact. Report it to
  that project. Dependabot alerts track known advisories in tulip's locked
  dependencies, and the fix is a version bump.
- A service exposed to a network without its guards. The service is meant for
  loopback until they are on. See the
  [serving guide's Guards section](https://canon-regularis.github.io/tulip/guide/serving/#guards).
