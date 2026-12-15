# LeRobot on Kubernetes

These charts deploy the [LeRobot Agent Console](../README.md), which turns a plain LeRobot image
into something you can operate from a browser. LeRobot itself is unchanged: the console is a
separate app shipped in the same image, so its shell and its agent act on the same checkout.

| added          | what it gives you                                                                                                                                             |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Browser shell  | A real PTY in the LeRobot container — run `lerobot-train`, `lerobot-eval`, `lerobot-record` without `kubectl exec`.                                            |
| AI agent       | hermes with the `robot_sft` skill preloaded: plan an SFT run, inspect a dataset, evaluate a checkpoint. Safe commands run on their own; risky ones ask first.  |
| Remote teleop  | The `livekit` chart adds a self-hosted SFU, so a robot on a home Mac is driven from the cloud. Both ends dial out, so NAT on either side is fine.              |
| Public entry   | APIG gives the console an HTTPS URL, and a per-pod PVC keeps the agent's config and skill across restarts.                                                     |

## Before you deploy: create the auth Secret

Neither chart ships credentials, on purpose — the console hands out a root shell on a GPU node.
Rendering fails until you point it at a Secret you made yourself.

On the business cluster where LeRobot is installed, open **配置管理 → 密钥** and create an
**Opaque** Secret in the **same namespace as the LeRobot release**:

| field      | value                                     |
| ---------- | ----------------------------------------- |
| name       | `lerobot-auth`                            |
| `username` | the login you want, e.g. `lerobot-admin`  |
| `password` | a strong password from a password manager |

Then on the LeRobot deployment page, set **auth.existingSecret** to `lerobot-auth` under
**参数配置** and retry the deploy.

# Helm charts

Replaces the hand-maintained manifests in `k8s/`. Those were gitignored, so they only ever
existed on one laptop, and the two console StatefulSets were kept in sync by editing both —
they turned out to be identical apart from the name, which is what one chart plus two values
files is for.

| chart                   | deploys                                                  | notes                                                                 |
| ----------------------- | -------------------------------------------------------- | --------------------------------------------------------------------- |
| `lerobot-agent-console` | console StatefulSet + headless Service                   | dev and test are the **same chart**, differing only by `nameOverride` |
| `livekit`               | LiveKit SFU: Deployment + ConfigMap + its own public CLB | **shared by both consoles** — see below                               |

## Inspecting what is actually deployed

```bash
helm list                                    # releases, revision, status
helm get manifest lerobot-agent-console      # the YAML really submitted — the useful one
helm get values  lerobot-agent-console       # values in effect
helm history     lerobot-agent-console       # revisions; input to `helm rollback <name> <rev>`

# has anyone edited around Helm?
helm get manifest lerobot-agent-console | kubectl diff -f -
```

Helm keeps no local state: each release is a Secret in the namespace
(`kubectl get secret -l owner=helm`), so any machine with the same kubeconfig sees the same
releases. `STATUS: deployed` means the Helm operation succeeded — it says nothing about whether
the pods are healthy.

## Why LiveKit is a separate chart

The console does depend on it — the in-pod controller dials the SFU for teleoperation — so a
subchart is tempting. Two things argue against:

- **`nodeIp` is chicken-and-egg.** LiveKit starts with `--node-ip = the CLB's public IP`, and
  that IP does not exist until the Service has been provisioned. Bundled, one `helm install`
  cannot finish the job.
- **The CLB outlives any console.** It is billed, slow to provision, and its IP is baked into
  every client's `--livekit-url`. Bundling means `helm uninstall` of a console takes the SFU's
  address with it.

**One SFU serves both consoles.** LiveKit isolates by room and the teleop commands already pass
one (`--session so100`) — point dev at `so100` and test at `so100-test`. A second SFU only earns
its CLB when you need to change LiveKit itself without disturbing what dev is running.
`livekit-isaac` is already that shape: a second SFU paired with no console at all (it serves
isaaclab), which is the other reason this chart has to stand alone.

The CLB Service carries `helm.sh/resource-policy: keep`, so even `helm uninstall livekit` leaves
it — and the public IP — in place. Remove it deliberately: `kubectl delete svc <name>-clb`.

## Two immutable fields that will bite

**`volumeClaimTemplates` cannot change on an existing StatefulSet.** `persistence.size` is
`1Ti`, matching the real disks. If a running StatefulSet's template says something else, the
API server rejects the upgrade outright — recreate the object with
`kubectl delete sts <name> --cascade=orphan` (pods keep running, PVCs survive) and install
again. To grow a disk later, edit the PVC **and** this value, or the next recreate silently
goes back down.

**`spec.selector` cannot change either.** The consoles use a bare `app: <name>`, so
`console.selectorLabels` emits exactly that. Adding the conventional `app.kubernetes.io/*` or
`helm.sh/chart` labels there breaks every upgrade — extra labels belong on metadata.

**Check with an apply dry-run, not `kubectl diff`.** `kubectl diff` writes an immutable-field
rejection to _stderr_ and exits 2, so a pipeline that discards stderr reports "no differences"
for a change the cluster will not accept:

```bash
helm template lerobot-agent-console charts/lerobot-agent-console | kubectl apply --dry-run=server -f -
```

## Secrets are not in the charts

Both charts reference Secrets by name and never create them. The console's is the one above;
LiveKit needs its own:

```bash
kubectl create secret generic <livekit-secret> --from-literal=keys='<api_key>: <api_secret>'
```

Neither chart has a credential fallback, on purpose: one hands out a root shell on a GPU node,
the other signs access tokens for an SFU on a public CLB.

`auth.usernameKey` / `auth.passwordKey` exist for adopting a Secret that already uses other key
names, without rebuilding it around a live password. Ours needed that once — `lerobot-console-auth`
predates the chart and stored the name under `user` — but it now carries `username` as well, so
the defaults apply and nothing overrides them. The old `user` key is still there because the
running release references it; drop it once every release is on a chart >= 0.4.

## Publishing to the OCI registry

```bash
export HELM_REGISTRY_HOST=ai-containers-cn-beijing.cr.volces.com
export HELM_REGISTRY_NAMESPACE=physicalai
export HELM_REGISTRY_USERNAME=<account>@<account-id> HELM_REGISTRY_PASSWORD=<password>

DRY_RUN=1 bash scripts/publish_charts.sh          # package + gate only, touches no registry
bash scripts/publish_charts.sh                    # push every chart
bash scripts/publish_charts.sh livekit            # or just one
```

Adapted from RLinf's `docker/publish_charts.sh`, so the same script works on a CI runner with no
helm, no root and no package manager: it unpacks a static helm into a temp dir, and logs in
through a throwaway `--registry-config` so the robot account is not left behind for the next job.

Before packaging, each chart is rendered with placeholder values. That gate is `helm template`,
not `helm lint`: on helm v4.2.3 a template that calls `fail` — which is how both charts refuse a
missing `auth.existingSecret` — lints as `level=INFO` and still reports "0 chart(s) failed",
exit 0. Placeholder values live in a `case` block in the script; a chart added without an entry
there stops the run rather than being published unrendered.

The push refuses a version already in the registry (`ALLOW_OVERWRITE=1` to override). That is the
same rule `scripts/check-chart-version.sh` enforces against git, asked of the registry instead, so
it still holds in a shallow CI clone where no base ref resolves.

The chart is named after the product, so it lands in `physicalai/lerobot-agent-console` on the
chart registry (`ai-containers`) -- the **same repo** the release pipeline pushes the release image
to. Chart tags are semver (`0.4.8`, `0.5.2`, `0.6.0`); image tags are 40-char commit SHAs. Both
kinds live side by side there, which is legal for OCI artifacts and is why `oras repo tags` on that
repo returns a mix. The dev pipeline publishes its images to a different registry (`iaas-us`), so a
dev deploy overrides `image.repository`; the chart's default names the release registry. Bump `version:` in `Chart.yaml` for any template change — pushing over an
existing version is how you get two different charts answering to one number.

Credentials come from the macOS keychain (`credsStore`), so `auths` in the config JSON is empty
even when you are logged in. A read probe returning **404 rather than 401** means auth worked.

## Not converted

`k8s/apig-ingress*.yaml` and `k8s/apig-instance-test.yaml` stay raw. They create Volcengine
`APIGInstance` CRDs that own **provisioned gateways with public domains**; a stray
`helm uninstall` would delete the gateway and the domain with it. They change roughly never.

That reason is now weaker than it was: `apig.retainOnDelete=true` renders
`helm.sh/resource-policy: keep`, which survives `helm uninstall`. It has to be set BEFORE the
uninstall, though — Helm reads the annotation from the manifest stored in the release, not from
the live object — so a gateway that is already live and unannotated is still safer outside Helm.
