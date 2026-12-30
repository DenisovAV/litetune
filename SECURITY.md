# Security policy

## Reporting a vulnerability

Report it privately through GitHub:
[Report a vulnerability](https://github.com/DenisovAV/litetune/security/advisories/new). Please do
not open a public issue for it.

Say what you ran (the litetune version from `litetune --version`, the command, the platform), what
happened, and what an attacker gains. A proof of concept helps. Remove credentials, access tokens
and private data from commands, logs and examples before you submit them.

The report is discussed privately in the advisory. A confirmed vulnerability may be disclosed once a
fix is available.

## Supported versions

Only the latest release is supported. Security fixes are released on PyPI; older versions do not
receive backports.

## Scope

In scope: litetune's own code. That includes how it handles what it downloads (checkpoints and
datasets from the Hugging Face Hub), the packages it installs into its stage environments, and the
scripts it writes and runs.

A vulnerability in a dependency (LiteRT, LiteRT-LM, ONNX Runtime, PyTorch, transformers and the
rest) belongs with that project. Report it here as well if litetune exposes it in a way the
dependency does not.
