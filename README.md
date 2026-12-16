# Sortis Edge in a Box: demo

A live demo of the Sortis edge platform: AI running at the customer's site,
operated centrally from Git. This free-tier version runs the edge site on an
Ubuntu laptop (K3s), uses GitHub for Git and CI, and Grafana Cloud for the
central dashboard. The same repository later deploys to the physical edge box.

## Layout

| Path | What it is |
| --- | --- |
| `bootstrap/` | One script that turns an Ubuntu laptop into an edge site |
| `platform/monitoring/` | Grafana Cloud collector settings (Alloy) |
| `gitops/root-app.yaml` | The only manifest applied by hand; Argo CD manages the rest |
| `gitops/apps/` | One Argo CD Application per app on the site |
| `apps/` | The apps themselves |

## Milestones

1. **Platform and GitOps loop** (done): K3s, Argo CD, Grafana Cloud monitoring, `hello-edge`.
2. **Vision app on CPU** (this commit): webcam, detection model, zone rule, events, metrics.
3. Model v1, v2 and a broken v3, with automatic rollback (Argo Rollouts) and the CI pipeline.
4. Private document assistant on CPU.
5. Fleet dashboard and the step-by-step demo script.

## Set up the edge laptop (Ubuntu 22.04 or 24.04)

Needs 8 cores, 16 GB RAM, about 50 GB free disk and a webcam.

```bash
git clone https://github.com/naga-sortis/Edge_sites_demo.git
cd Edge_sites_demo
cp bootstrap/secrets.example.env bootstrap/secrets.env
nano bootstrap/secrets.env          # paste the Grafana and GitHub tokens
sudo bash bootstrap/bootstrap.sh
```

The script prints the Argo CD password and the addresses to open.

## Check the GitOps loop

1. Open http://localhost:30080: it shows **Version v1**.
2. In `apps/hello-edge/hello-edge.yaml`, change `v1` to `v2` in both places, commit and push.
3. Within about 3 minutes Argo CD syncs and the page shows **v2**.
   To skip the wait, press **Refresh** on the `hello-edge` app in Argo CD.

## Vision app

Open http://localhost:30090 on the laptop: live webcam, detection boxes, the watched
zone (right half of the picture) and recent events. A red banner shows while a watched
object is in the zone.

| Version | Model | Watches |
| --- | --- | --- |
| v1 | YOLOX-nano (fast) | people |
| v2 | YOLOX-tiny (more accurate) | people and mobile phones |
| v3 | deliberately broken | for the rollback step (milestone 3) |

To change version, edit the three lines marked `MODEL VERSION` in
`apps/vision/k8s/vision.yaml`, commit and push.

The image is built by GitHub Actions (`.github/workflows/build-vision.yml`) and published
to `ghcr.io/naga-sortis/edge-vision`. Models are inside the image, so the site keeps
working without internet once the image is pulled.

## Security

- `bootstrap/secrets.env` is ignored by Git. Tokens never go in the repository, chat or email.
- The Grafana token only needs write access for metrics and logs.
- The GitHub token only needs read access to this repository's contents.
