# NVIDIA Jetson Orin Nano Super on Kubernetes

Simple proof-of-concept of running an inexpensive and low power CUDA node on k3s; ideal for model server pods in staging environments.

## Whisper STT for Jetson Orin Nano

FastAPI service running OpenAI Whisper speech-to-text on Jetson Orin Nano with CUDA GPU support.

## Overview

- **Hardware**: Jetson Orin Nano with JetPack 6.2
- **Framework**: FastAPI with OpenAI Whisper
- **GPU**: CUDA support via NVIDIA PyTorch for Jetson
- **Deployment**: Docker + k3s with GPU passthrough

## Project Structure

```
.
├── Dockerfile                  # Container image (CUDA libs mounted from host)
├── app/
│   └── main.py                # FastAPI application
├── nvidia-device-plugin.yml   # NVIDIA GPU device plugin for k3s
├── whisper-deployment.yaml    # k3s deployment with GPU support
├── whisper-service.yaml       # k3s service (ClusterIP + NodePort)
├── generate_test_audio.py     # Generate synthetic test audio
├── test_concurrent.py         # Test concurrent requests
└── README.md
```

## Prerequisites

- Jetson Orin Nano with JetPack 6.2 installed
- Docker with NVIDIA runtime
- k3s cluster (optional, for Kubernetes deployment)
- Local image registry at `[YOUR REGISTRY]:5000` (for k3s)

## Quick Start - Docker

### Build Image

```bash
docker build -t whisper-stt:latest .
```

Build time: ~5-10 minutes (most layers are cached after first build)

### Run Locally with GPU

```bash
docker run --rm --runtime=nvidia --gpus all \
  -v /usr/local/cuda:/usr/local/cuda:ro \
  -v /usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu:ro \
  -p 8000:8000 \
  -e MODEL_SIZE=tiny \
  -e DEVICE=cuda \
  whisper-stt:latest
```

**Important**: CUDA libraries are mounted from the host, not included in the image. This keeps the image small (~2GB) and ensures compatibility with the host's JetPack version.

### Test the Service

```bash
# Health check
curl http://localhost:8000/health

# Readiness check
curl http://localhost:8000/ready

# Transcribe audio
curl -F "audio=@test_audio/test_audio_000.wav" http://localhost:8000/transcribe
```

Expected response:
```json
{
  "text": "The Weather Forecast predicts rain and thunderstorms...",
  "language": "en",
  "processing_time": 2.44
}
```

## Kubernetes (k3s) Deployment

### 1. Push Image to Registry

```bash
docker tag whisper-stt:latest [YOUR REGISTRY]:5000/whisper-stt:latest
docker push [YOUR REGISTRY]:5000/whisper-stt:latest
```

### 2. Deploy NVIDIA Device Plugin (if not already running)

```bash
kubectl apply -f nvidia-device-plugin.yml
kubectl get daemonset -n kube-system | grep nvidia
```

### 3. Configure k3s for NVIDIA Runtime

Ensure k3s is configured to use the NVIDIA container runtime. Add to `/etc/rancher/k3s/config.yaml`:

```yaml
default-runtime: "nvidia"
```

Or configure containerd directly at `/var/lib/rancher/k3s/agent/etc/containerd/config.toml`.

### 4. Deploy Whisper Service

```bash
kubectl apply -f whisper-deployment.yaml
kubectl apply -f whisper-service.yaml
```

Wait for pod to be ready:

```bash
kubectl wait --for=condition=ready pod -l app=whisper-stt --timeout=5m
kubectl logs -f deployment/whisper-stt
```

### 5. Access the Service

Via NodePort (port 30850):
```bash
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
curl http://${NODE_IP}:30850/health
```

## Configuration

### Environment Variables

- `MODEL_SIZE`: Whisper model to use (default: `small`)
  - Options: `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`
  - `tiny` is fastest but least accurate
  - `small` provides good balance of speed/accuracy

- `DEVICE`: Device to use (default: `cuda` if available, else `cpu`)
  - Options: `cuda`, `cpu`
  - Always use `cuda` on Jetson Orin Nano

### Model Performance (tiny model on Jetson Orin Nano)

- Single request: ~2.5s processing time
- 8 concurrent requests: ~13s total time
- GPU memory: ~1.5GB
- Processing: Sequential (head-of-line blocking)

**Note**: The service processes requests ~sequentially. faster-whisper may have batch inference support, which requires compiling ctranslate2 with CUDA support for ARM64.

## API Endpoints

### `GET /health`
Health check for liveness probe
```json
{
  "status": "healthy",
  "model": "tiny",
  "implementation": "openai-whisper"
}
```

### `GET /ready`
Readiness check - returns 503 if model not loaded
```json
{
  "status": "ready",
  "model": "tiny",
  "device": "cuda"
}
```

### `POST /transcribe`
Transcribe audio file
- **Input**: multipart/form-data with `audio` file field
- **Optional**: `language` parameter (auto-detect if not provided)
- **Returns**: JSON with transcribed text

```bash
curl -F "audio=@audio.wav" -F "language=en" http://localhost:8000/transcribe
```

### `GET /metrics`
Prometheus metrics endpoint

### `GET /stats`
Service statistics including GPU memory usage

## Testing

### Generate Test Audio

```bash
python3 generate_test_audio.py --output test_audio --count 10
```

### Test Concurrent Requests

```bash
python3 test_concurrent.py
```

This sends 8 concurrent requests and measures response times.

## Troubleshooting

### Container crashes with "libcublas.so not found"

The CUDA libraries must be mounted from the host. In k3s deployments, ensure:
1. NVIDIA device plugin is running
2. k3s is configured with `nvidia` runtime
3. Volume mounts are present in deployment YAML:
   - `/usr/local/cuda` from host
   - `/usr/lib/aarch64-linux-gnu` from host

### Pod shows "torch.cuda.is_available() is False"

The container doesn't have access to the GPU. Check:
```bash
kubectl describe node orin | grep -i gpu
```

Should show: `nvidia.com/gpu: 1` in allocatable resources.

If missing, ensure:
1. NVIDIA device plugin is deployed and running
2. k3s uses nvidia runtime (check containerd config)
3. Pod requests `nvidia.com/gpu: "1"` in resources

### Model download is slow/times out

On first run, the model downloads from Hugging Face. For `tiny` model (~75MB). Increase `initialDelaySeconds` in the liveness probe if needed.

Models are cached in `/var/lib/whisper-models` on the host (persisted across pod restarts).

## Architecture Notes

### Why mount CUDA libraries instead of including in image?

- **Smaller image size**: ~2GB vs ~10GB+ with CUDA included
- **JetPack compatibility**: Host libraries match the installed JetPack version
- **Easier updates**: Update JetPack on host without rebuilding container

### Why OpenAI Whisper instead of faster-whisper?

faster-whisper is 2-4x faster and supports true batch inference, but requires ctranslate2 compiled with CUDA support for ARM64. The official ctranslate2 wheels don't include ARM64+CUDA, and compiling from source is complex. OpenAI Whisper works out-of-the-box with standard PyTorch.

For future improvements, see: https://github.com/huggingface/transformers/pull/27658

## References

- [OpenAI Whisper](https://github.com/openai/whisper)
- [NVIDIA Jetson](https://developer.nvidia.com/embedded/jetson-orin-nano-developer-kit)
- [PyTorch for Jetson](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)
- [k3s](https://k3s.io/)
