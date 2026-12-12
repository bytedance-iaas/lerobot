#!/usr/bin/env bash
# Package the console Helm charts and push them to the Volcengine OCI registry.
#
#   bash scripts/publish_charts.sh                    # package, log in, push all charts
#   bash scripts/publish_charts.sh livekit            # just one chart
#   DRY_RUN=1 bash scripts/publish_charts.sh          # package + gate only, no registry contact
#
# Everything deployment-specific comes from the environment, so this file holds no
# registry coordinates and no credentials:
#   HELM_REGISTRY_HOST       registry hostname, e.g. example.cr.volces.com
#   HELM_REGISTRY_NAMESPACE  namespace the charts are pushed under
#   HELM_REGISTRY_USERNAME   robot account      (not needed for DRY_RUN)
#   HELM_REGISTRY_PASSWORD   its password       (not needed for DRY_RUN)
#
# Optional:
#   HELM_VERSION             helm to fetch when the runner has none (default: latest)
#   ALLOW_OVERWRITE=1        push without asking the registry first: replaces a version already
#                            published with different content, and pushes even when the registry
#                            will not say whether it is (both normally errors — see below)
#
# Nothing here needs root or a package manager. The CI image runs as nobody on a
# release old enough that its package sources are gone, so the only things
# assumed present are bash, curl and tar.
#
# Adapted from bytedance-iaas/RLinf docker/publish_charts.sh. Two differences, both
# because our charts refuse to render without credentials (see charts/README.md):
#
#   * `helm lint` is NOT a render gate. Measured on helm v4.2.3: a template that calls
#     `fail` lints as `level=INFO msg="funcMap fail"` and still reports "0 chart(s)
#     failed", exit 0. So each chart is rendered with `helm template` under placeholder
#     values, which does exit 1. lint stays for the chart-metadata checks it does do.
#   * The required values differ per chart, so they live in a case block below rather
#     than on one shared lint line. A chart added without an entry there fails loudly.

set -euo pipefail

# Checked before anything else: a missing coordinate is a configuration error, and
# failing here costs nothing, whereas failing after the helm download wastes the
# whole setup. DRY_RUN needs these too, since it reports the push target.
: "${HELM_REGISTRY_HOST:?Set HELM_REGISTRY_HOST, the registry hostname (e.g. example.cr.volces.com).}"
: "${HELM_REGISTRY_NAMESPACE:?Set HELM_REGISTRY_NAMESPACE, the namespace the charts are pushed under.}"
registry="${HELM_REGISTRY_HOST}"
namespace="${HELM_REGISTRY_NAMESPACE}"

# Resolve from the script's own location so the working directory does not matter.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Placeholder values that satisfy each chart's required-value gates. These exist only
# to make the templates render; nothing here is ever deployed. Note livekit's nodeIp
# must parse as an address — TEST-NET-3 (RFC 5737), reserved for documentation.
render_values() {
  case "$1" in
    lerobot-agent-console)
      echo "--set image.tag=ci-lint --set auth.existingSecret=ci-lint" ;;
    livekit)
      echo "--set nodeIp=203.0.113.1 --set service.subnetId=ci-lint --set auth.existingSecret=ci-lint" ;;
    *)
      echo "error: chart '$1' has no render values in publish_charts.sh — add a case for it" >&2
      return 1 ;;
  esac
}

charts=("$@")
if [[ ${#charts[@]} -eq 0 ]]; then
  for dir in charts/*/; do
    [[ -f "${dir}Chart.yaml" ]] && charts+=("$(basename "${dir}")")
  done
fi
[[ ${#charts[@]} -gt 0 ]] || { echo "error: no charts found under charts/" >&2; exit 1; }

echo "=== environment ==="
echo "user:   $(id -un 2>/dev/null || echo unknown) (uid $(id -u))"
echo "os:     $(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}" || uname -s) $(uname -m)"
echo "helm:   $(command -v helm >/dev/null 2>&1 && helm version --short 2>&1 || echo MISSING)"
echo "curl:   $(command -v curl || echo MISSING)"
echo "tar:    $(command -v tar || echo MISSING)"
echo "charts: ${charts[*]}"
echo "==================="

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

# helm ships a statically linked binary, so unpacking it into the work directory
# needs no privileges — the only option available here, since the runner is
# nobody, sudo cannot elevate, and there is no usable package source.
if ! command -v helm >/dev/null 2>&1; then
  case "$(uname -m)" in
    x86_64 | amd64) helm_arch=amd64 ;;
    aarch64 | arm64) helm_arch=arm64 ;;
    *) echo "error: unsupported architecture $(uname -m)" >&2; exit 1 ;;
  esac
  helm_os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  helm_version="${HELM_VERSION:-$(curl -fsSL --max-time 30 https://get.helm.sh/helm-latest-version 2>/dev/null || echo v4.2.3)}"
  helm_url="https://get.helm.sh/helm-${helm_version}-${helm_os}-${helm_arch}.tar.gz"

  echo "helm missing, fetching ${helm_url}"
  mkdir -p "${work}/helm"
  curl -fsSL --max-time 300 "${helm_url}" | tar -xz -C "${work}/helm" ||
    { echo "error: could not download helm from ${helm_url}" >&2; exit 1; }
  export PATH="${work}/helm/${helm_os}-${helm_arch}:${PATH}"

  command -v helm >/dev/null 2>&1 ||
    { echo "error: helm still not on PATH after unpacking" >&2; exit 1; }
  echo "helm ready: $(helm version --short 2>&1)"
fi

# Each package is simply whatever lands in its own otherwise-empty directory, and its
# name and version are read back out of it — see the note below.
declare -a packages=()
for chart in "${charts[@]}"; do
  dir="charts/${chart}"
  [[ -f "${dir}/Chart.yaml" ]] || { echo "error: no chart at ${dir}" >&2; exit 1; }
  echo "=== ${chart} ==="

  read -r -a values <<< "$(render_values "${chart}")"
  helm lint "${dir}" "${values[@]}"
  # The actual gate — see the header note on lint and `fail`.
  helm template gate "${dir}" "${values[@]}" >/dev/null

  mkdir -p "${work}/pkg/${chart}"
  helm package "${dir}" --destination "${work}/pkg/${chart}"
  package="$(echo "${work}/pkg/${chart}"/*.tgz)"
  # Name and version are read from the package — that is, as helm itself parsed Chart.yaml, which
  # is also what `helm push` tags the chart with. Grepping Chart.yaml keeps YAML quoting:
  # `version: "0.8.0"` reads as "0.8.0", quotes included, which names no tag, so the
  # already-published check below would probe a miss and push over what is there.
  # The archive's top-level directory is the chart name and the file is <name>-<version>.tgz, so
  # with the name known the version is unambiguous even with a prerelease tag — splitting on
  # dashes alone, livekit-0.5.0-rc.1.tgz could as well be livekit-0.5.0 at version rc.1.
  entries="$(tar -tzf "${package}")"
  cname="${entries%%/*}"
  cfile="${package##*/}"
  [[ "${cfile}" == "${cname}-"*.tgz ]] ||
    { echo "error: cannot read the chart version from ${cfile} (chart name ${cname})" >&2; exit 1; }
  cver="${cfile#"${cname}-"}"
  cver="${cver%.tgz}"
  packages+=("${cname}|${cver}|${package}")
done

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  for entry in "${packages[@]}"; do
    IFS='|' read -r name version package <<< "${entry}"
    echo "dry run: would push ${name} ${version} (${package##*/}) to oci://${registry}/${namespace}"
  done
  exit 0
fi

: "${HELM_REGISTRY_USERNAME:?Set HELM_REGISTRY_USERNAME (registry robot account).}"
: "${HELM_REGISTRY_PASSWORD:?Set HELM_REGISTRY_PASSWORD.}"

# Keep the login in a throwaway config: the default ~/.config/helm would leave
# the robot credentials on a reused CI runner for the next job to find.
config="${work}/registry.json"
printf '%s' "${HELM_REGISTRY_PASSWORD}" |
  helm registry login "${registry}" --username "${HELM_REGISTRY_USERNAME}" \
    --password-stdin --registry-config "${config}"

# Whether a chart version is already in the registry: prints present or absent. Only a definite
# "not found" counts as absent. Any other failure — a 5xx, a timeout, missing or refused
# credentials — says nothing about the chart, and taking it for absent would send the push ahead
# to overwrite whatever is there; so it prints helm's error and returns non-zero instead.
# helm reports a missing tag and a missing repository alike as `<ref>: not found`, whereas an
# auth failure can read `basic credential not found` — hence the colon in the match.
published_state() {
  local ref="$1" version="$2" err
  if err="$(helm show chart "${ref}" --version "${version}" --registry-config "${config}" 2>&1 >/dev/null)"; then
    echo present
  elif grep -qE ': not found$' <<<"${err}"; then
    echo absent
  else
    echo "error: cannot tell whether ${ref##*/} ${version} is already published:" >&2
    printf '       %s\n' "${err}" >&2
    echo "       Retry once the registry answers, or set ALLOW_OVERWRITE=1 to push without asking." >&2
    return 1
  fi
}

# Republishing the SAME chart under the SAME version is what CI does on every commit that did
# not touch a chart, so it must not be an error. Publishing a DIFFERENT chart under a version
# already taken is the thing worth stopping for: helm push overwrites without complaint, and two
# different charts then answer to one number with no way to tell them apart afterwards. So the
# check is on content, not on presence — and every chart is processed before exiting, or a
# conflict in the first would keep a legitimately bumped second one from ever being published.
# A chart whose state the registry will not tell is skipped the same way: the other charts here
# are separate deployments, so one unanswerable probe is no reason to hold the rest back.
problems=0
for entry in "${packages[@]}"; do
  IFS='|' read -r name version package <<< "${entry}"
  ref="oci://${registry}/${namespace}/${name}"

  if [[ "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
    if ! state="$(published_state "${ref}" "${version}")"; then
      problems=$((problems + 1))
      continue
    fi
  else
    state=absent
  fi

  if [[ "${state}" == present ]]; then
    # Compare extracted trees rather than digests: `helm package` records file mtimes, so
    # repackaging the same source yields a different byte stream and a different digest.
    cmp_dir="${work}/cmp/${name}"
    mkdir -p "${cmp_dir}/remote" "${cmp_dir}/local"
    if helm pull "${ref}" --version "${version}" -d "${cmp_dir}/remote" \
         --registry-config "${config}" >/dev/null 2>&1 &&
       tar -xzf "${cmp_dir}/remote"/*.tgz -C "${cmp_dir}/remote" &&
       tar -xzf "${package}" -C "${cmp_dir}/local" &&
       diff -r "${cmp_dir}/remote/${name}" "${cmp_dir}/local/${name}" >/dev/null 2>&1; then
      echo "${name} ${version} is already published and identical — nothing to do."
      continue
    fi
    echo "error: ${name} ${version} is already in the registry, with DIFFERENT content." >&2
    echo "       Bump version: in charts/${name}/Chart.yaml, or set ALLOW_OVERWRITE=1 if you" >&2
    echo "       really mean to replace what is published." >&2
    problems=$((problems + 1))
    continue
  fi

  # helm push reports the pushed reference and its digest on success.
  helm push "${package}" "oci://${registry}/${namespace}" --registry-config "${config}"
done

[[ "${problems}" -eq 0 ]] || exit 1
