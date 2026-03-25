# 单个任务
curl -X POST http://scheduler.example.com:8080/api/v1/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "task_001",
    "audio_path": "/data/audio/meeting.wav",
    "audio_format": {
      "sample_rate": 16000,
      "channels": 1,
      "bit_depth": 16,
      "codec": "wav"
    },
    "language": "zh",
    "priority": "high",
    "max_duration": 3600,
    "metadata": {
      "speaker_count": 2,
      "meeting_id": "mtg_123"
    },
    "callback_url": "https://your-app.com/webhook"
  }'

# 批量任务
curl -X POST http://scheduler.example.com:8080/api/v1/batches \
  -H "Content-Type: application/json" \
  -d '{
    "batch_id": "batch_001",
    "tasks": [...],
    "batch_size": 16,
    "target_gpu_id": null
  }'



  curl http://localhost:8080/api/v1/workers
curl -X POST http://localhost:8080/api/v1/tasks \
    -H "Content-Type: application/json" \
    -d '{
        "task_id": "test1",
        "audio_url": "https://example.com/test.wav",
        "priority": 1,
        "max_duration": 60
    }'


curl -X POST http://127.0.0.1:8081/api/v1/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "test1",
    "audio_path": "/work/pkg/19.wav",
    "audio_format": {
      "sample_rate": 16000,
      "channels": 1,
      "bit_depth": 16,
      "codec": "pcm"
    },
    "language": "auto",
    "priority": "Normal",
    "max_duration": "60s",
    "created_at": 1706304000,
    "metadata": {},
    "callback_url": null
  }'



sudo apt update
sudo apt install libsoxr-dev pkg-config


docker run -it \
  --name nice_panini \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04 \
  bash


cd /home/admin1
tar xzvf docker-offline.tar.gz
sudo cp docker-offline/docker /usr/bin/
sudo cp docker-offline/dockerd /usr/bin/
sudo cp docker-offline/containerd /usr/bin/
sudo cp docker-offline/docker.service /lib/systemd/system/
sudo cp -r docker-offline/docker-config /etc/docker  # 如果有配置

sudo systemctl daemon-reload
sudo systemctl enable docker
sudo systemctl start docker
sudo systemctl status docker

docker version
docker info


sudo dpkg -i *.deb
sudo apt-get install -f
sudo systemctl enable docker
sudo systemctl start docker
sudo systemctl status docker
