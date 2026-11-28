#!/bin/bash
# Boot script for every worker instance (worker bundle version ${worker_md5})
set -euxo pipefail
dnf install -y python3 python3-pip unzip
mkdir -p /opt/dqp && cd /opt/dqp
aws s3 cp s3://${bucket}/worker.zip worker.zip --region ${region}
unzip -o worker.zip
python3 -m pip install --quiet numpy pandas scikit-learn boto3

cat > /etc/systemd/system/dqp-worker.service <<'UNIT'
[Unit]
Description=DQP query worker
After=network-online.target

[Service]
WorkingDirectory=/opt/dqp
Environment=QUEUE_URL=${queue_url}
Environment=AWS_DEFAULT_REGION=${region}
Environment=DB_DIR=/opt/dqp/data
Environment=ALPHA=0.27
ExecStart=/usr/bin/python3 /opt/dqp/worker.py
Restart=always
TimeoutStopSec=330

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now dqp-worker
