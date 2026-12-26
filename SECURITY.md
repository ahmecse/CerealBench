# Security Policy

CerealBench is a research benchmark. It has no server, credentials, or network-facing component, but we still welcome reports of security issues.

## Supported versions

The current `main` branch is supported. Released GPU reference snapshots remain in `docs/assets/`.

## Reporting a vulnerability

Do not open a public issue for a security problem. Email the maintainer at ahmecse@qq.com with:

- a description of the issue and its impact,
- the file or script affected, and
- steps to reproduce, if available.

You can expect an acknowledgement within a few days. Please give the maintainer reasonable time to fix the issue before public disclosure.

## Data and supply chain

- The repository does not execute downloaded code at runtime. The optional GPU reference files are pinned by SHA-256 in `gpu/REFERENCE.md`.
- Do not include credentials, private paths, or local configuration in pull requests.
