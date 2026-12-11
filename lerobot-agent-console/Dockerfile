# LeRobot Agent Console — single-page ops UI on top of a LeRobot image.
#
# One image / one container = lerobot + a SLIM hermes + this console (:8080).
# `kubectl exec` into the pod gives you the same env the console drives.
#
# hermes is installed slim: ACP (stdio) chat + the shell tool only. No Node,
# no browser/Chromium, no ffmpeg, no messaging/matrix/voice/web-search extras,
# no dashboard/TUI frontend. That keeps the image close to the lerobot base.
#
# Build (separate pipeline). Push gzip (compression=gzip) — VKE node containerd
# 1.6.x rejects zstd. The lerobot base images are gzip, so the console image is
# gzip too.
#   docker buildx build \
#     --build-arg VARIANT=npu \
#     --output type=image,name=<registry>/lerobot-agent-console:<tag>,push=true,compression=gzip,oci-mediatypes=true \
#     .
# ⚠️ The two BASES below are on iaas-us, NOT ai-containers. A blanket registry rename once put
# them on ai-containers and CI failed at FROM (run 957327e9). ai-containers has no lerobot base
# repo at all -- `oras repo tags` on it returns "not found".
#
# Bases come from iaas-us even for a RELEASE build, by decision (2026-12-07). The console is built
# by two pipelines into two registries, and only the bases are shared:
#
#   lerobot-agent-console-release  ws physicalai_release  release_v2  -> ai-containers
#   build-lerobot-agent-console    ws physicalai          dev_v2      -> iaas-us
#
# The bases themselves are built only on the dev side -- `build-lerobot` (docker/Dockerfile.user)
# and `build-lerobot-npu` (docker/Dockerfile.npu), both into iaas-us. physicalai_release has no
# base-image pipeline and is not getting one: a release reuses the lerobot / lerobot-npu image
# already built. So a release's base tag is a dev_v2 commit, not the release commit -- that is
# intended, not drift. Keep the pin at a commit whose src/lerobot and docker/ match the release
# tree (verify with `git diff --name-only <base-tag> HEAD -- src/lerobot docker`; the pin below is
# release_v2 itself here: dev_v2 was fast-forwarded to it, so the base is built from this
# very tree and the diff is empty by construction).
#
# ⚠️ Do not read a registry's tag count as staleness. ai-containers holds ~13 console tags and
# iaas-us ~150 because release runs at release time while dev runs on every commit. On 2026-12-02
# I read the small number as a dead registry and repointed the chart at iaas-us; the image the
# cluster was actually running, ef38edc505…, was an ai-containers tag. Check WHICH pipeline
# publishes an artifact before concluding where it lives.
# Where an image lives is a fact with a date: re-check it, do not inherit it.
# One console source, two accelerators. Both bases are OUR OWN lerobot images, whose tag is the
# source commit and therefore changes on every build -- so they are pinned HERE, in git, where a
# bump is a reviewable commit. CP has no API to create or update a pipeline, so anything carried
# in the pipeline spec can only be changed by hand in the web console; the spec keeps only the
# constant `VARIANT`. (Contrast `build-rlinf`, which passes its bases as build-args: those are
# external images -- nvidia/cuda, quay.io ascend/cann -- that move a few times a year.)
#
# Only the selected stage is pulled; the other is resolved for its manifest and then dropped.
ARG BASE_CUDA=iaas-us-cn-beijing.cr.volces.com/physicalai/lerobot:806487583ce3dc2ff79e2a9f3f55312493665d38
ARG BASE_NPU=iaas-us-cn-beijing.cr.volces.com/physicalai/lerobot-npu:806487583ce3dc2ff79e2a9f3f55312493665d38
ARG VARIANT=cuda

FROM ${BASE_CUDA} AS base-cuda
ARG BASE_CUDA
ENV LEROBOT_IMAGE=${BASE_CUDA}

FROM ${BASE_NPU} AS base-npu
ARG BASE_NPU
ENV LEROBOT_IMAGE=${BASE_NPU}

FROM base-${VARIANT}

# lerobot's Dockerfile.user ends with `USER user_lerobot` (non-root). The build
# steps below need root (apt, /opt, pip into the venv), and the console runs as
# root at runtime so it can write the HERMES_HOME PVC + drive PTY shells.
USER root

# CN-friendly PyPI mirror (matches the lerobot build). Override with --build-arg.
ARG PIP_INDEX_URL=https://mirrors.volces.com/pypi/simple/
ENV UV_DEFAULT_INDEX=${PIP_INDEX_URL} \
    PIP_INDEX_URL=${PIP_INDEX_URL}

# --- apt mirror + system deps (ripgrep speeds up the agent's file search) ------ #
# Older lerobot bases point apt at Aliyun; newer ones already point at Volcengine.
# Rewrite either way, so both this build and any `apt update` run inside the
# deployed pod stay on the VKE-local mirror. Host-only rewrite, in the classic
# sources.list and the deb822 sources.list.d/debian.sources, so whatever
# suite/components the base pins still resolve. Debian paths (/debian,
# /debian-security) — NOT ubuntu-*: the CUDA base is Debian, not Ubuntu.
#
# ⚠️ The two bases are different distros now. c367cddd3 moved docker/Dockerfile.npu onto
# `-openeuler24.03-` (for rdma-core >= 50, which carries the xscale provider these cards
# need), so VARIANT=npu has dnf and no apt at all. Every system-package step below has to
# branch; the apt side is left byte-identical so the CUDA image does not move. Checked in
# an openEuler 24.03 SP4 container against the OS/update/everything/EPOL repos this base
# uses: wget 1.21.4, jq 1.8.0, rsync 3.2.7, openssh 9.6p1 (`openssh-clients`, WITH the s),
# xz 5.4.x -- and xz is NOT optional: both .debs below are data.tar.xz and tar shells out
# to the xz binary, which the base image does not ship (a dry run in an openEuler container
# failed exactly there: `tar (child): xz: Cannot exec`),
# ca-certificates already installed -- but NO ripgrep and NO aria2 in any repo, so those
# two come from elsewhere (below). `ar` is not in the base image either, but gcc requires
# binutils >= 2.31 and Dockerfile.npu installs gcc, so it is there by the time this runs.
ARG APT_MIRROR=https://mirrors.volces.com
# ripgrep is not packaged for openEuler, so take upstream's static musl build -- no libc or
# distro coupling, and the sha256 comes from GitHub's own release metadata. GitHub is not
# reachable from the build network; ghfast.top is the proxy already proven in
# docker/Dockerfile.npu (triton-ascend wheel + TileLang clone). GH_PROXY= restores direct.
ARG GH_PROXY=https://ghfast.top/
ARG RIPGREP_VERSION=16.0.0
ARG RIPGREP_SHA256=54268ab4643c00a290a29b0086066d64b3f56236dd805ec64629a86f9bd29fd0
RUN if command -v apt-get >/dev/null 2>&1; then \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources; do \
        [ -f "$f" ] && sed -i -E "s#https?://(mirrors\.aliyun\.com|deb\.debian\.org|security\.debian\.org)#${APT_MIRROR}#g" "$f" || true; \
      done; \
      apt-get update \
      && apt-get install -y --no-install-recommends ripgrep ca-certificates wget jq aria2 \
      && rm -rf /var/lib/apt/lists/*; \
    else \
      dnf install -y ca-certificates wget jq xz \
      && dnf clean all \
      && d="ripgrep-${RIPGREP_VERSION}-x86_64-unknown-linux-musl" \
      && curl -fsSL -o "/tmp/$d.tar.gz" \
           "${GH_PROXY}https://github.com/BurntSushi/ripgrep/releases/download/${RIPGREP_VERSION}/$d.tar.gz" \
      && echo "${RIPGREP_SHA256}  /tmp/$d.tar.gz" | sha256sum -c - \
      && tar -xzf "/tmp/$d.tar.gz" -C /tmp \
      && install -m 0755 "/tmp/$d/rg" /usr/local/bin/rg \
      && rm -rf "/tmp/$d" "/tmp/$d.tar.gz" \
      && rg --version >/dev/null; \
    fi

# --- pod-to-pod ssh (multi-node training: checkpoint scp master->workers) ----- #
# All console pods run this SAME image, so ONE build-time keypair whose pubkey is in the
# image's own authorized_keys makes every pod<->pod ssh passwordless automatically — no
# runtime key exchange, survives pod restarts. Trade-off (accepted for this private
# registry + cluster-internal sshd; 22 is never exposed by APIG/CLB, which forward 8080
# only): anyone with the image has the key. Upgrade path: mount a k8s Secret keypair.
# StrictHostKeyChecking off because pod host keys regenerate on every restart.
# rsync too: for the multi-node checkpoint copy it beats scp — resumable, delta-only on
# re-sync, --partial survives a dropped link, and -P shows progress on multi-GB checkpoints.
# openEuler spells the client package `openssh-clients`, and its openssh-server rpm does
# NOT generate host keys at install time the way Debian's postinst does -- `ssh-keygen -A`
# covers that here rather than leaving sshd to fail on first start in the pod.
RUN if command -v apt-get >/dev/null 2>&1; then \
      apt-get update \
      && apt-get install -y --no-install-recommends openssh-server openssh-client rsync \
      && rm -rf /var/lib/apt/lists/*; \
    else \
      dnf install -y openssh-server openssh-clients rsync \
      && dnf clean all \
      && ssh-keygen -A; \
    fi \
    && mkdir -p /run/sshd /root/.ssh \
    && ssh-keygen -t ed25519 -N "" -f /root/.ssh/id_ed25519 \
    && cat /root/.ssh/id_ed25519.pub >> /root/.ssh/authorized_keys \
    && printf 'Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n' > /root/.ssh/config \
    && chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys /root/.ssh/id_ed25519 \
    && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config

# --- RDMA userspace, so NCCL can actually use the RoCE NICs ------------------- #
# The nodes expose /dev/infiniband/uverbs* into the container, but the image had no
# userspace stack at all — so NCCL logged `Failed to open libibverbs.so[.1]` and fell back
# to TCP *silently*: multi-node training still ran, just over a fraction of the available
# bandwidth, with nothing in the output saying so.
#   libibverbs1       — the verbs library NCCL dlopen()s
#   ibverbs-providers — THE critical one: the userspace device drivers (libmlx5). Without it
#                       libibverbs loads but enumerates ZERO devices, which looks identical
#                       to having no RDMA at all.
#   ibverbs-utils     — ibv_devinfo / ibv_devices, so the M0b check can inspect port state,
#                       link_layer (RoCE vs IB) and GIDs from inside the pod.
# librdmacm1 is not packaged separately on Debian 13 (rdma-core provides it); NCCL does not
# need it for the IB transport. Verify with NCCL_DEBUG=INFO showing NET/IB, never assume.
# On openEuler this is already done: docker/Dockerfile.npu installs rdma-core, which is the
# single package carrying libibverbs, the providers (including libxscale, the one this
# platform's cards need) and ibv_devinfo. Installing anything here could only fight that
# version, so the npu branch just proves the stack is present and fails loudly if it is not
# -- the silent TCP fallback described above is exactly what must not happen again.
RUN if command -v apt-get >/dev/null 2>&1; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers ibverbs-utils \
      && rm -rf /var/lib/apt/lists/*; \
    else \
      ldconfig -p | grep -q 'libibverbs\.so' \
        || { echo 'libibverbs missing: the npu base is expected to install rdma-core' >&2; exit 1; }; \
    fi

# --- oniond: Volcengine TOS model/dataset downloader (onion-ai-data) ---------- #
# The skill prefers oniond for external models/datasets (fast, TOS-local, no AK/SK), then
# falls back to HF (hf-mirror) — see vendor/robot_sft/scripts/fetch.py. Install like
# install_oniond.sh: pull the .deb from the ivolces extra-tools mirror (reachable from the CN
# build pool), extract just the two binaries (skip its aria2-byted hard dep), and symlink
# aria2c_byted -> aria2c. amd64-only, which the CUDA/linux base is.
ARG ONIOND_MIRROR=http://mirrors.ivolces.com/extra-tools/debian
ARG ONIOND_DEB=onion-ai-data_2.4.6_amd64.deb
# On openEuler there is no dpkg-deb and no aria2 in the repos, so: unpack the .deb with
# `ar x` + tar (a .deb IS an ar archive), and take aria2 from the SAME mirror -- the
# aria2-byted .deb that oniond declares as its hard dep. That package ships exactly
# /usr/bin/aria2c_byted, which is the name oniond looks for, so the Debian side's symlink
# from the system aria2c becomes a real binary here. Both listings were read off the mirror,
# not assumed: onion-ai-data carries ./usr/bin/{hfd,oniond} and aria2-byted carries
# ./usr/bin/aria2c_byted.
ARG ARIA2_DEB=aria2-byted_1.35.0_amd64.deb
RUN cd /tmp \
    && wget -q "${ONIOND_MIRROR}/pool/main/o/onion-ai-data/${ONIOND_DEB}" -O "${ONIOND_DEB}" \
    && mkdir -p /tmp/onion-extract \
    && if command -v dpkg-deb >/dev/null 2>&1; then \
         dpkg-deb -x "${ONIOND_DEB}" /tmp/onion-extract; \
       else \
         ar x "${ONIOND_DEB}" \
         && tar -xf data.tar.* -C /tmp/onion-extract \
         && rm -f debian-binary control.tar.* data.tar.*; \
       fi \
    && cp /tmp/onion-extract/usr/bin/hfd /tmp/onion-extract/usr/bin/oniond /usr/local/bin/ \
    && chmod +x /usr/local/bin/hfd /usr/local/bin/oniond \
    && if [ -x /usr/bin/aria2c ]; then \
         ln -sf /usr/bin/aria2c /usr/local/bin/aria2c_byted; \
       else \
         wget -q "${ONIOND_MIRROR}/pool/main/a/aria2-byted/${ARIA2_DEB}" -O "${ARIA2_DEB}" \
         && mkdir -p /tmp/aria2-extract \
         && ar x "${ARIA2_DEB}" \
         && tar -xf data.tar.* -C /tmp/aria2-extract \
         && rm -f debian-binary control.tar.* data.tar.* \
         && install -m 0755 /tmp/aria2-extract/usr/bin/aria2c_byted /usr/local/bin/aria2c_byted \
         && ln -sf /usr/local/bin/aria2c_byted /usr/local/bin/aria2c \
         && rm -rf /tmp/aria2-extract "/tmp/${ARIA2_DEB}"; \
       fi \
    && aria2c_byted --version >/dev/null \
    && rm -rf /tmp/onion-extract "/tmp/${ONIOND_DEB}" \
    && oniond help >/dev/null 2>&1 || true
# Default bucket for oniond list/download (override at runtime with -e BUCKET=...).
ENV BUCKET=ai-infra

# HF caches on the /opt/data PVC (the deps image defaults them to /home/user_lerobot/.cache,
# which is EPHEMERAL — so models like pi05_base re-download on every pod restart). Point HF_HOME at
# the persistent volume so a downloaded model/checkpoint survives rollouts. Do NOT set HF_HUB_CACHE
# explicitly — let it default to $HF_HOME/hub (the STANDARD models--* layout, where the gated
# paligemma-3b-pt-224 tokenizer lives); an explicit non-/hub override makes HF miss cached repos and
# try to re-download them (gated → 403). HF_LEROBOT_HOME=/lerobot per convention.
ENV HF_HOME=/opt/data/.cache/huggingface \
    HF_LEROBOT_HOME=/lerobot

# --- slim hermes in an isolated venv (its pins would clash with lerobot/torch) ---
# Installed from PyPI mirrors — NO GitHub, so the CN build pool doesn't need
# github.com. The volces mirror LAGS (only up to 0.16.0), so add aliyun as an extra
# index (it has the latest + is reachable from the CP pool, same host lerobot uses
# for torch wheels) and let uv pick the best version across both indexes.
# ACP extra only; no node/browser/messaging/matrix/voice/web-search/mcp.
ARG HERMES_VERSION=0.17.0
ARG HERMES_EXTRA_INDEX=https://mirrors.aliyun.com/pypi/simple/
# HERMES_STREAM_STALE_TIMEOUT: the "no chunks received" streaming watchdog
# (chat_completion_helpers.py). The code default is base=180, scaled to a floor of
# 240s @>50K ctx / 300s @>100K ctx. A REASONING model (deepseek-v4-pro: up to 128K
# thinking budget) can legitimately think for many minutes BEFORE the first output
# chunk once the context is large — Ark buffers that reasoning, so hermes sees zero
# chunks and kills the "stale" connection at 240s → RemoteProtocolError → the web
# chat gets stuck. Raise the base to 600s so the model's thinking phase is never
# reaped as a false stall (a genuinely hung socket still trips it, just later).
ENV HERMES_HOME=/opt/data \
    HERMES_DISABLE_LAZY_INSTALLS=1 \
    HERMES_STREAM_STALE_TIMEOUT=600
RUN command -v uv >/dev/null 2>&1 || python -m pip install --no-cache-dir uv \
    && uv venv /opt/hermes/.venv \
    && VIRTUAL_ENV=/opt/hermes/.venv uv pip install --native-tls --no-cache-dir \
         --extra-index-url "${HERMES_EXTRA_INDEX}" --index-strategy unsafe-best-match \
         "hermes-agent[acp]==${HERMES_VERSION}" \
    && ln -sf /opt/hermes/.venv/bin/hermes /usr/local/bin/hermes \
    && hermes acp --check

# --- the console app + its (tiny) deps into the base's python -------------- #
# `tosfs` registers the tos:// fsspec protocol so StreamingTOSRobotDataset can
# stream a dataset from Volcengine TOS — bake it in so a fresh pod never needs a
# runtime install (the site-packages is in the image layer, not the PVC).
#
# The two bases put lerobot in different interpreters, so the target is chosen from
# what the base actually has instead of being assumed:
#   cuda (Dockerfile.user) — `uv sync` into /lerobot/.venv. That venv has no `pip`, and
#                            `python` resolves to it via PATH, so install through uv.
#   npu  (Dockerfile.npu)  — `pip install -e .` into the image's system python, because
#                            torch_npu is preinstalled there and a fresh venv would not
#                            see it. There is no /lerobot/.venv and `uv` is not on PATH
#                            until the hermes step above installs it. Verified on
#                            lerobot-npu:236b14dd: python and pip resolve to
#                            /usr/local/python3.12.15/bin, and /lerobot/.venv is absent.
# Assuming the venv is what broke the first npu console build (run c2766b2a):
#   "Python interpreter not found at `/lerobot/.venv/bin/python`".
RUN if [ -x /lerobot/.venv/bin/python ]; then \
      VIRTUAL_ENV=/lerobot/.venv uv pip install --native-tls --no-cache-dir \
        "aiohttp>=3.9" "pyyaml>=6" tosfs; \
    else \
      pip install --no-cache-dir "aiohttp>=3.9" "pyyaml>=6" tosfs; \
    fi
WORKDIR /opt/agent-console
COPY server.py ./
COPY static ./static
COPY scripts ./scripts
# (Removed: patch_diffusers_torchao.py. It worked around diffusers <0.36 importing torchao 0.17
# internal paths, but torchao is no longer installed — the fp8 path is TransformerEngine-only —
# so diffusers never touches torchao and the patch is dead weight.)
# hermes' ACP layer (acp/connection.py) catches EVERY request-handler exception, wraps it
# into a generic `RequestError.internal_error(...)` and `raise err from None` — DISCARDING the
# traceback. So a real bug inside a tool handler reaches the web chat as an opaque "Internal
# error" with no file:line, and the session gets stuck undebuggably. Patch ACP to log the real
# traceback FIRST. Runs in the HERMES venv (that is where acp/ lives). Idempotent.
RUN /opt/hermes/.venv/bin/python scripts/patch_acp_logging.py
# The logging patch above unmasked the actual bug: acp_adapter/server.py reads
# `result.get("final_response", "")`, but an INTERRUPTED turn sets that key to None (a
# present-but-None value bypasses the "" default), so `final_response.startswith(...)` raises
# 'NoneType' has no attribute 'startswith' -> "Internal error" -> stuck chat. Coerce to "".
RUN /opt/hermes/.venv/bin/python scripts/patch_acp_interrupt.py
# A tool that needs approval blocks hermes' agent thread, and that wait was a hardcoded 60s —
# short enough that stepping away turned into "BLOCKED: User denied this command" for a prompt
# the user never saw. Makes it env-tunable (default 900s); the console waits 870s so the UI is
# always the side that gives up first.
RUN /opt/hermes/.venv/bin/python scripts/patch_acp_approval_timeout.py
# Removing node/Chromium from the image is not enough: hermes reinstalls them at runtime, from
# the AVAILABILITY check (browser_tool's binary resolver calls ensure_dependency on a miss), so
# a fresh PVC grew 220 KB -> 897 MB during startup. disabled_toolsets cannot prevent it —
# availability is computed for every toolset and filtered afterwards.
ENV HERMES_NO_DEP_INSTALL=1
# Same class of failure, different code path — and this one is switched off for good.
#
# Before running ANY terminal command hermes runs a `tirith` safety check, downloading the
# binary from GitHub releases when missing. The download target is $HERMES_HOME/bin, which is
# the PVC, so it happened once per volume and nobody had seen it in a long time. A blank PVC on
# 2026-08-26 brought it back: the first terminal command froze for ~7 minutes — trivial command,
# shell never started, tool call never returned. The downloader's 10s timeout is between bytes,
# not total, so a trickling connection never trips it, and from China it trickles.
#
# Fetching it at build time was tried and rejected on evidence. The build host is in China too
# and could not pull the 39 MB asset either. More decisively: once the binary DID finish
# downloading on the running pod, it immediately started blocking the agent's own work —
#     [HIGH] Nested executable body could not be resolved
#     [HIGH] nested command analysis was incomplete
#     script execution via -e/-c flag: cd /lerobot && python -c "...
# on a plain `python -c`, which is the shape of nearly every command robot_sft issues. The check
# was not protecting this console from anything; it is a root shell by design, and hermes has
# its own approval flow. It was turning routine work into approval prompts, when it was not
# freezing it outright.
#
# server.py hands hermes dict(os.environ), so this reaches it.
ENV TIRITH_ENABLED=0
RUN /opt/hermes/.venv/bin/python scripts/patch_acp_no_dep_install.py
# NOTE: the old `patch_acp_autosave.py` (a 10s `save_session` daemon) is DELETED, not applied.
# It resurrected deleted sessions: `save_session -> _persist` first "ensures the session record
# exists" (acp_adapter/session.py) and so RE-INSERTS a row that was deleted out-of-band (UI or
# `hermes sessions delete`), then re-writes it — the session reappeared ~10s after any delete.
# The autosave was also redundant: (a) `create_session` persists the row immediately, (b) hermes
# appends every message incrementally via `append_message` (wired into the ACP agent through
# `_make_agent(session_db=self._get_db())`), which is finer-grained than a 10s full replace, and
# (c) Stop now does a graceful `session/cancel` instead of killing the acp process mid-turn. So
# durability is covered without the daemon, and dropping it makes deletes actually stick.
# Session listing runs INSIDE the hermes venv (it imports hermes_state), so this one
# file lives next to that venv and is invoked with its interpreter, not ours.
COPY hermes_session_api.py /opt/hermes/session_api.py
# The robot_sft skill is VENDORED into this repo (vendor/robot_sft) so the build
# needs NO GitHub — see vendor/robot_sft.SOURCE for the upstream commit.
COPY vendor ./vendor

# SINGLE SOURCE OF TRUTH for the chat model + endpoint. `ARK_MODELS` (comma-separated) is the ONLY
# place a model name is written: server.py reads it for the chat-header dropdown (+ always adds the
# live hermes model), and the seed below sets `model.default` = ARK_MODELS[0] (the FIRST entry), so
# the default is never a duplicated hardcode — to change models, edit ONLY this env var. base_url is
# seeded too; server.py reads both from config.yaml via /api/status (the frontend never hardcodes).
ENV ARK_MODELS=doubao-seed-evolving,deepseek-v4-pro-260425

# --- seed hermes config + LINK the robot_sft skill from the image ----------- #
# The skill CONTENT stays in the image at /opt/agent-console/vendor/robot_sft; the
# skills dir only holds a SYMLINK to it. hermes follows the symlink and discovers the
# skill as "local/enabled" (verified). This keeps robot_sft OFF the PVC so it tracks
# the image and updates on every rollout — instead of a real copy on the PVC that the
# entrypoint would shadow forever (the entrypoint force-relinks on each boot too).
# Then snapshot the seeded home (config + the symlink) to /opt/hermes-seed for the
# fresh-PVC path. NO GitHub at build OR runtime.
# (No `|| true`: if the skill can't be linked, fail the build loudly.)
#
# NO node, NO Chromium. This used to install both (~764 MB: node 374 + Chromium 390) so a fresh
# PVC would not pay a 2m34s download on its first message. Measured on the running pod, that
# whole stack was dead weight:
#   * hermes itself reported the toolsets unavailable — check_browser_requirements() is False
#     because the `agent-browser` CLI is not on PATH, so the model was never offered
#     browser_navigate/click/type at all.
#   * the bundled Chrome could not even exec: 10 missing shared objects (libnspr4, libnss3,
#     libatk-1.0, libcups, libXcomposite, libatspi …) that this base image does not carry.
# So the fast-first-message fix worked by making hermes stop TRYING to install a browser, not by
# giving it a working one. Nothing else needs node: the TUI does not reference it and no
# npx-backed MCP server is configured. The entrypoint now disables the browser/browser-cdp
# toolsets explicitly, which is what actually guarantees the lazy installer never fires.
RUN mkdir -p "${HERMES_HOME}/skills" \
    && ln -sfn /opt/agent-console/vendor/robot_sft "${HERMES_HOME}/skills/robot_sft" \
    && hermes config set model.provider custom \
    && hermes config set model.base_url https://ark.cn-beijing.volces.com/api/v3 \
    && hermes config set model.default "$(printf '%s' "$ARK_MODELS" | cut -d, -f1)" \
    && hermes skills list | grep -qi robot_sft \
    && cp -a "${HERMES_HOME}" /opt/hermes-seed

# --- assert the runtime wiring at BUILD time (fail fast if a venv is wrong) -- #
# 1) server.py runs in the lerobot venv → must import aiohttp + yaml and parse.
# 2) hermes resolves via the symlink → its own venv (separate process).
# 3) the session bridge runs in the HERMES venv → must import hermes_state and emit JSON.
#    Asserting it here means a hermes upgrade that renames the store API breaks the BUILD,
#    not the session list of a running console.
RUN python -c "import aiohttp, yaml, ast; ast.parse(open('/opt/agent-console/server.py').read()); print('lerobot venv: console deps + server.py OK')" \
    && test -x /usr/local/bin/hermes \
    && hermes --version \
    && /opt/hermes/.venv/bin/python /opt/hermes/session_api.py list --limit 1 \
       | python -c "import json,sys; json.load(sys.stdin); print('hermes venv: session bridge OK')" \
    && echo "runtime wiring OK (lerobot venv + hermes venv + skill + session bridge)"

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh scripts/install_skill.sh

# The console shell + agent operate from CONSOLE_WORKDIR (the lerobot checkout in the
# base image is at /lerobot). Do NOT set LEROBOT_HOME — that is lerobot's own reserved
# cache var and lerobot 0.6.x HARD-ERRORS if it's set; server.py reads CONSOLE_WORKDIR.
# LEROBOT_IMAGE records which base image this was built from — provenance for anyone inside the
# container (`env | grep LEROBOT_IMAGE`), nothing reads it programmatically. It is set by the
# base stage selected above, so it names the cuda or npu image without a branch here.
# CONSOLE_COMMIT is gone with the version banner it fed, and this Dockerfile no longer declares
# the ARG — a pipeline still passing it gets a buildkit warning and nothing else. The deployed
# console's commit is its image tag, which the pipeline sets from ${SCM_COMMIT_ID} and
# `kubectl get pod -o jsonpath='{.spec.containers[0].image}'` shows.
ENV PORT=8080 \
    CONSOLE_WORKDIR=/lerobot \
    HERMES_CHAT_SKILL=robot_sft

# Auto-activate the lerobot uv venv in interactive login shells. The console terminal spawns
# `bash -l`, whose /etc/profile hardcodes PATH and drops /lerobot/.venv/bin — so `python`
# would resolve to the system python. /etc/profile.d/*.sh is sourced *after* that reset, so
# this re-activates the venv: `python` / `lerobot-*` run in it directly, no `uv run` needed.
RUN printf '%s\n' '[ -f /lerobot/.venv/bin/activate ] && . /lerobot/.venv/bin/activate' \
      > /etc/profile.d/10-lerobot-venv.sh

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["python", "/opt/agent-console/server.py"]
