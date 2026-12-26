# Neutrino-2 repo on GitHub (aosmith/neutrino)

The Neutrino-2 port lives in `~/Development/neutrino` and goes to
github.com/aosmith/neutrino (private). The tree holds ~300 GB of model data
(`weights/`, `moe/`, `moe_auth/`, `moe_par/`, `moe_raw/`, `dequant_cache/`,
`ref/`), so `.gitignore` keeps all of it out: what ships is `tools/` (the
container parsers, the MoE probes and the GGUF builder), `NOTES.md` and the
small JSON specs.

## Secrets

Nothing keyed goes in the repo. `moe_auth/` stays local (it is the auth
material). The shipped files were grepped for tokens, API keys, passwords,
credentials and LAN addresses - clean. Local absolute paths and the words
"Spark"/"frank" in notes are fine.

## Auth

Git talks to GitHub over SSH: `~/.ssh/id_ed25519` is registered to the
aosmith account (`ssh -T git@github.com` says hi), so pushes work the moment
a repo exists. `git -C ~/Development/frank` uses the same key
(thingg-co/frank.git).

The gh CLI's token is unusable right now: `~/.config/gh/hosts.yml` carries no
oauth_token and the login keyring that holds the `gh:github.com` items came
up locked after the 25 Dec reboot (the keyring daemon answers
`Locked = true`; reading a secret returns "Cannot get secret of a locked
object"). That is why `gh auth status` reports the token invalid. Alex
created the repo himself; everything else runs over SSH.

Repo created and pushed by Alex on 25 Dec 2026: `main` and the `v0.0.1` tag
are on origin (commit 7585ae1).
