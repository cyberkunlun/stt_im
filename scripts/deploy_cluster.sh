#!/bin/bash
# 部署完整的分布式STT集群

set -e

# 配置
SCHEDULER_HOST="scheduler.example.com"
WORKER_HOSTS=(
    "worker1.example.com"
    "worker2.example.com"
    "worker3.example.com"
    "worker4.example.com"
    "worker5.example.com"
    "worker6.example.com"
)
MODEL_PATH="/models/whisper-large-v3-int8"

echo "开始部署分布式STT集群"
echo "======================================"

# 1. 部署调度器
echo "1. 部署中央调度器..."
ssh $SCHEDULER_HOST << EOF
    # 创建目录
    mkdir -p /opt/stt/{scheduler,logs,configs}
    
    # 上传二进制文件
    scp stt-scheduler $SCHEDULER_HOST:/opt/stt/scheduler/
    
    # 上传配置文件
    scp configs/scheduler.toml $SCHEDULER_HOST:/opt/stt/configs/
    
    # 创建systemd服务
    cat > /etc/systemd/system/stt-scheduler.service << EOF2
[Unit]
Description=Distributed STT Scheduler
After=network.target

[Service]
Type=simple
User=stt
Group=stt
WorkingDirectory=/opt/stt/scheduler
ExecStart=/opt/stt/scheduler/stt-scheduler \\
    --config-path /opt/stt/configs/scheduler.toml \\
    --listen-addr 0.0.0.0:8080 \\
    --web-ui \\
    --metrics-port 9090
Restart=always
RestartSec=10
StandardOutput=append:/opt/stt/logs/scheduler.log
StandardError=append:/opt/stt/logs/scheduler-error.log

[Install]
WantedBy=multi-user.target
EOF2
    
    # 创建用户
    useradd -r -s /bin/false stt
    
    # 设置权限
    chown -R stt:stt /opt/stt
    
    # 启动服务
    systemctl daemon-reload
    systemctl enable stt-scheduler
    systemctl start stt-scheduler
EOF

echo "调度器部署完成"

# 2. 部署Worker节点
echo "2. 部署Worker节点..."
for i in "${!WORKER_HOSTS[@]}"; do
    WORKER_HOST="${WORKER_HOSTS[$i]}"
    WORKER_ID="worker-$((i+1))"
    
    echo "部署 Worker: $WORKER_ID ($WORKER_HOST)"
    
    ssh $WORKER_HOST << EOF
        # 创建目录
        mkdir -p /opt/stt/{worker,logs,configs,python}
        
        # 上传二进制文件
        scp stt-worker $WORKER_HOST:/opt/stt/worker/
        
        # 上传Python代码
        scp -r python/* $WORKER_HOST:/opt/stt/python/
        
        # 上传配置文件
        scp configs/worker.toml $WORKER_HOST:/opt/stt/configs/
        
        # 安装Python依赖
        pip3 install -r /opt/stt/python/requirements.txt
        
        # 下载模型
        mkdir -p $MODEL_PATH
        python3 -c "
from faster_whisper import WhisperModel
model = WhisperModel('large-v3', device='cuda', compute_type='int8_float16')
        "
        
        # 创建systemd服务
        cat > /etc/systemd/system/stt-worker-$WORKER_ID.service << EOF2
[Unit]
Description=STT Worker $WORKER_ID
After=network.target

[Service]
Type=simple
User=stt
Group=stt
WorkingDirectory=/opt/stt/worker
Environment="CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7"
ExecStart=/opt/stt/worker/stt-worker \\
    --scheduler-url http://$SCHEDULER_HOST:8080 \\
    --worker-id $WORKER_ID \\
    --config-path /opt/stt/configs/worker.toml \\
    --model-path $MODEL_PATH \\
    --compute-type int8_float16 \\
    --max-batch-size 16
Restart=always
RestartSec=10
StandardOutput=append:/opt/stt/logs/worker-$WORKER_ID.log
StandardError=append:/opt/stt/logs/worker-$WORKER_ID-error.log

[Install]
WantedBy=multi-user.target
EOF2
        
        # 创建用户
        useradd -r -s /bin/false stt
        
        # 设置权限
        chown -R stt:stt /opt/stt
        
        # 启动服务
        systemctl daemon-reload
        systemctl enable stt-worker-$WORKER_ID
        systemctl start stt-worker-$WORKER_ID
EOF
    
    echo "Worker $WORKER_ID 部署完成"
done

# 3. 部署监控
echo "3. 部署监控系统..."
ssh $SCHEDULER_HOST << EOF
    # 部署Prometheus
    docker run -d \
        --name prometheus \
        -p 9090:9090 \
        -v /opt/stt/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml \
        prom/prometheus
    
    # 部署Grafana
    docker run -d \
        --name grafana \
        -p 3000:3000 \
        -e GF_SECURITY_ADMIN_PASSWORD=stt2024 \
        grafana/grafana
EOF

echo "监控系统部署完成"

# 4. 健康检查
echo "4. 进行健康检查..."
sleep 30

echo "检查调度器状态..."
curl -f http://$SCHEDULER_HOST:8080/api/v1/health || {
    echo "调度器健康检查失败"
    exit 1
}

echo "检查Worker状态..."
for WORKER_HOST in "${WORKER_HOSTS[@]}"; do
    echo "检查 $WORKER_HOST ..."
    ssh $WORKER_HOST "systemctl is-active stt-worker-*" || {
        echo "Worker $WORKER_HOST 状态异常"
        exit 1
    }
done

echo "======================================"
echo "集群部署完成!"
echo ""
echo "访问地址:"
echo "  调度器API: http://$SCHEDULER_HOST:8080"
echo "  监控面板: http://$SCHEDULER_HOST:3000"
echo "  指标端点: http://$SCHEDULER_HOST:9090"
echo ""
echo "提交任务示例:"
echo "  curl -X POST http://$SCHEDULER_HOST:8080/api/v1/tasks \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"audio_path\": \"/data/audio/test.wav\", \"language\": \"zh\"}'"