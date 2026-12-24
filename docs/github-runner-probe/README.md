# Ethiel-train Hello World workflow installer

The [Hello World installer](../../.github/workflows/install-hello-workflows.yml) is a **manually dispatched workflow**. A push or merge will not run it. It recognizes only `Ethiel-train/Computer-1` through `Ethiel-train/Computer-100`. It can initialize empty public repositories with one dispatchable, single-job workflow. It will not update nonempty repositories or launch the probe jobs.

1. Make sure `.github/workflows/install-hello-workflows.yml` is on the coordinator repository’s default branch. The coordinator must have the Actions secret `GH_TOKEN`. The token must authenticate as `Ethiel-train` and be authorized to push both repository contents and workflow files in the target repositories.
2. In **Actions → Install Hello World workflows in Ethiel-train workers → Run workflow**, leave `apply` off to inventory the targets without writing.
3. To install, run it with `apply` on and the confirmation `INSTALL-ETHIEL-HELLO`. Review the per-repo results in the run summary. An identical file is left alone on later runs; a nonempty repo with a different or missing file is reported as a conflict. On a GitHub error the installer stops rather than automatically retrying writes.

After installation, the target workflow can be invoked as `gh workflow run hello.yml --repo Ethiel-train/Computer-1` with authorized credentials. It has exactly one job and holds its runner for 120 seconds. When measuring concurrency, count **overlapping running job intervals**, not queued jobs or accepted dispatches. Installation and dispatch are separate operations.
