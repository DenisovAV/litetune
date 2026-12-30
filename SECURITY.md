# Security policy

## Reporting a vulnerability

Report it privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**, or go to
<https://github.com/DenisovAV/litetune/security/advisories/new>. Please do not open a public
issue for it.

Say what you ran (the litetune version from `litetune --version`, the command, the platform), what
happened, and what an attacker gains. A proof of concept helps. The reply and any fix are
discussed in the advisory, and the advisory is published once a fixed release is out.

## Supported versions

Fixes go into the next release. Use the latest release from PyPI.

## Scope

In scope: litetune's own code. That includes how it handles what it downloads (checkpoints and
datasets from the Hugging Face Hub), the packages it installs into its stage environments, and the
scripts it writes and runs.

A vulnerability in a dependency (LiteRT, LiteRT-LM, ONNX Runtime, PyTorch, transformers and the
rest) belongs with that project. Report it here as well if litetune exposes it in a way the dependency
does not.
