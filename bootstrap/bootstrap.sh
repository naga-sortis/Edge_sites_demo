#!/usr/bin/env bash
# Sortis Edge in a Box: turn an Ubuntu laptop into "Edge site 1".
# Installs K3s, Helm, Argo CD and Grafana Cloud monitoring, then hands the
# cluster to Git: from here on, everything comes from this repository.
#
# Usage (on the Ubuntu laptop, from the repository root):
#   cp bootstrap/secrets.example.env bootstrap/secrets.env
#   nano bootstrap/secrets.env        # fill in the two tokens
#   sudo bash bootstrap/bootstrap.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SECRETS="$HERE/secrets.env"

ARGOCD_VERSION="${ARGOCD_VERSION:-v3.0.0}"
REPO_URL="${REPO_URL:-https://github.com/naga-sortis/Edge_sites_demo.git}"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run with sudo: sudo bash bootstrap/bootstrap.sh"
[[ -f "$SECRETS" ]] || die "missing $SECRETS (copy secrets.example.env and fill it in)"
chmod 600 "$SECRETS"   # only root can read the tokens
# shellcheck disable=SC1090
source "$SECRETS"
: "${SITE_NAME:?set SITE_NAME in secrets.env}"
: "${GRAFANA_FLEET_URL:?set GRAFANA_FLEET_URL in secrets.env}"
: "${GRAFANA_FLEET_USER:?set GRAFANA_FLEET_USER in secrets.env}"
: "${GRAFANA_TOKEN:?set GRAFANA_TOKEN in secrets.env}"

log "1/5 K3s (single-node Kubernetes)"
if ! command -v k3s >/dev/null 2>&1; then
  curl -sfL https://get.k3s.io | INSTALL_K3S_CHANNEL=stable sh -s - --write-kubeconfig-mode 644
fi
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
until kubectl get nodes 2>/dev/null | grep -q ' Ready'; do sleep 3; done
kubectl get nodes

log "2/5 Helm"
if ! command -v helm >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

log "3/5 Argo CD $ARGOCD_VERSION"
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -n argocd --server-side --force-conflicts \
  -f "https://raw.githubusercontent.com/argoproj/argo-cd/${ARGOCD_VERSION}/manifests/install.yaml"
kubectl -n argocd rollout status deploy/argocd-server --timeout=300s
kubectl -n argocd rollout status deploy/argocd-repo-server --timeout=300s

# A private repository needs read access. A public one needs nothing.
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  kubectl -n argocd create secret generic repo-edge-demo \
    --from-literal=type=git \
    --from-literal=url="$REPO_URL" \
    --from-literal=username=git \
    --from-literal=password="$GITHUB_TOKEN" \
    --dry-run=client -o yaml | kubectl apply -f -
  kubectl -n argocd label secret repo-edge-demo argocd.argoproj.io/secret-type=repository --overwrite
fi

log "4/5 Grafana Cloud monitoring (cluster name: $SITE_NAME)"
helm repo add grafana https://grafana.github.io/helm-charts >/dev/null 2>&1 || true
helm repo update grafana >/dev/null
helm upgrade --install grafana-cloud grafana/k8s-monitoring \
  --namespace monitoring --create-namespace \
  --values "$ROOT/platform/monitoring/values.yaml" \
  --set-string "cluster.name=$SITE_NAME" \
  --set-string "collectorCommon.alloy.remoteConfig.url=$GRAFANA_FLEET_URL" \
  --set-string "collectorCommon.alloy.remoteConfig.auth.username=$GRAFANA_FLEET_USER" \
  --set-string "collectorCommon.alloy.remoteConfig.auth.password=$GRAFANA_TOKEN"

log "5/5 Hand the cluster to Git"
kubectl apply -n argocd -f "$ROOT/gitops/root-app.yaml"

PASS="$(kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d)"
cat <<EOF

Done. Edge site "$SITE_NAME" is running and pulling its state from Git.

  Argo CD UI:   kubectl -n argocd port-forward svc/argocd-server 8443:443
                then open https://localhost:8443  (user: admin, password: $PASS)
  Hello edge:   http://localhost:30080
  Grafana:      your Grafana Cloud stack, Kubernetes section, cluster "$SITE_NAME"

EOF
