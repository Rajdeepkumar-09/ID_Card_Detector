# ID Card Detector deployment

The image runs the upstream YOLO and EasyOCR verifier through a batch CLI for images and PDFs. The backend can stage each request in its own input and output directories, run the container as a job, and read its JSON files. Keep uploads and reports in access-controlled storage. Reports can contain identity numbers, OCR text and other personal information.

## Requirements

Use an x86-64 Linux host with Docker Engine, NVIDIA Container Toolkit, and an NVIDIA driver compatible with CUDA 12.8. The verification host uses an NVIDIA L4 and driver 580.196.07. The CLI requires CUDA. First use needs HTTPS access to the EasyOCR model release downloads. A persistent writable cache lets subsequent runs work offline. The custom YOLO checkpoint is built into the local image.

## Registry

The intended GHCR package is `ghcr.io/sahaj-mithra/id-card-detector`. The commands in this section apply once the private release is published.

A reader needs a GitHub personal access token (classic) with `read:packages` and the package's Read role. A package administrator grants this under **Package settings → Manage access**. Keep package visibility **Private**.

```bash
read -r -p 'GitHub username: ' GH_USER
read -r -s -p 'GHCR token: ' GHCR_TOKEN
printf '\n'
printf '%s' "$GHCR_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
unset GHCR_TOKEN
docker pull ghcr.io/sahaj-mithra/id-card-detector:0.1.0
export IMAGE=ghcr.io/sahaj-mithra/id-card-detector:0.1.0
```

For a locally loaded or built image, set `IMAGE=id-card-detector:0.1.0`.

## Run inference

Run these commands with a Docker-authorized account. The writable bind mounts must be owned by the UID/GID used in the container.

```bash
mkdir -p input output cache
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/input,dst=/input,readonly" \
  --mount "type=bind,src=$PWD/output,dst=/output" \
  --mount "type=bind,src=$PWD/cache,dst=/cache" \
  "$IMAGE" --input /input/card.pdf --output /output/card.json
```

Run a directory batch with one persistent GPU worker by default.

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/input,dst=/input,readonly" \
  --mount "type=bind,src=$PWD/output,dst=/output" \
  --mount "type=bind,src=$PWD/cache,dst=/cache" \
  "$IMAGE" --input /input --output /output
```

Supported inputs are JPG, JPEG, PNG, WebP, BMP, TIFF and PDF. Each batch result uses the input relative path plus `.json`, for example `registration-42/card.pdf.json`. The `image` field carries the original relative path for matching to registration records. A single input writes to the exact `--output` path. Use separate input and output paths and a new output directory for each job. Keep form and password files outside the batch directory.

A result has one of these statuses.

- `ok` with an upstream document type of `aadhaar`, `pan` or `dl`.
- `no_card` with the upstream type `none`, meaning insufficient evidence for a supported ID or an unrelated document.
- `error` for invalid or unsupported input. File errors still allow other batch files to finish and make the command exit with code 1. Configuration errors exit with code 2.

```json
{"image":"card.jpg","status":"no_card","document_type":"none","confidence":0.0,"source":{"type":"image"},"fields":{},"field_quality":{},"warnings":[],"processing_time_sec":0.36}
```

```json
{"image":"corrupt.jpg","status":"error","error_type":"ValueError","processing_time_sec":0.001}
```

Confidence is upstream's evidence score. Field quality includes available OCR and detection confidence and validation errors. Use `--doc-type aadhaar|pan|dl|none` and `--form-file /config/form.json` for verification against a claimed type and form. A batch shares these settings, so submit separate jobs for different forms. `--full-report` includes the upstream report with boxes, evidence and raw OCR where available. The PDF path checks the first five pages by default and records the selected page. Use `--pdf-page N` to force selection or `--pdf-password-file /config/password` for an encrypted document. Mount `/config` read-only when used. Progress goes to stderr and the final JSON summary goes to stdout.

## Troubleshooting

- If CUDA is unavailable, check `nvidia-smi` on the host and verify that Docker exposes the GPU with `--gpus all`.
- On GPU exhaustion, use one worker. Each worker holds its own model copies.
- If EasyOCR cannot initialize, verify that the cache is writable and that its first run can reach GitHub release downloads. Preserve the cache for offline runs.
- Use `--weights /models/checkpoint.pt` or the `IDCARD_WEIGHTS` environment variable with a read-only model mount. Only use trusted checkpoints.

## Release handover

Before sharing the image or archive, confirm redistribution rights for the upstream verifier and checkpoint and review the bundled dependencies' distribution terms. For GHCR, use a maintainer's classic token with `write:packages` and log in with the command above. Check that any existing package with this name is private. A new GHCR container package starts private. Run the following from the Docker host after the release image is available locally.

```bash
local_image=id-card-detector:0.1.0
revision=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$local_image")
test "${#revision}" -eq 40 || exit 1
package=ghcr.io/sahaj-mithra/id-card-detector
version="0.1.0-${revision:0:12}"
docker tag "$local_image" "$package:$version"
docker tag "$local_image" "$package:0.1.0"
docker push "$package:$version"
docker push "$package:0.1.0"
docker pull "$package:$version"
docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$package:$version"
```

Use the GHCR digest printed by the last command for immutable pulls. If deploying from an authorized archive, verify the supplied SHA-256 checksum and use `docker load -i id-card-detector-0.1.0.tar.zst`. Then use the local image name with the run commands above.
