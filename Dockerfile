# OSRR replication image for IROS 2024 "How Physics and Background Attributes Impact Video
# Transformers in Robotic Manipulation: A Case Study on Planar Pushing".
#
# This repository (autograsper) is only the CloudGripper data-collection toolkit (needs a robot
# token). The paper's model (VOT) and training script live in the companion repository
# https://github.com/cloudgripper/cloudgripper-push-1k (commit c698c28), which this image clones.
# The dataset (CloudGripper-Push-1K) is public over HTTP:
#   https://cloudgripper.eecs.kth.se:8443/dataset/cloudgripper-push-1k/
#
# Build:
#   docker build -t osrr/cloudgripper__autograsper:demo .
# 1) Fetch a subset of Cube/Single (docker/fetch_cube_single.sh, host side, needs curl):
#   docker/fetch_cube_single.sh <data> 4000      # 4000 train videos + full test split (~18 GB)
# 2) Decode to a uint8 cache and train VOT-MaxViT (GPU), evaluating Prediction Error (PE):
#   docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work \
#     osrr/cloudgripper__autograsper:demo  python /opt/osrr/train_vot.py --data /data/Cube/Single \
#     --work /work --epochs 12 --batch_size 4
# Quick smoke test (tiny subset, 1 epoch; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --gpus all -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# Upstream requirements.txt pins torch 2.0.1+cu117 and many unused packages (open-clip, transformers,
# wandb); only the packages the VOT model actually imports are installed here.
# Constrain torch to the base image's version (classifier-free-guidance-pytorch would pull the latest torch).
RUN python -c "import torch,torchvision;print(f'torch=={torch.__version__.split(\"+\")[0]}\ntorchvision=={torchvision.__version__.split(\"+\")[0]}')" > /tmp/c.txt \
    && cat /tmp/c.txt && pip install --no-cache-dir -c /tmp/c.txt beartype==0.14.0 einops==0.6.1 classifier-free-guidance-pytorch==0.2.2 \
    opencv-python-headless==4.10.0.84 seaborn matplotlib thop tqdm "numpy<2" \
    open-clip-torch==2.20.0 "transformers==4.29.2" "tokenizers==0.13.3" sentencepiece
RUN git clone https://github.com/cloudgripper/cloudgripper-push-1k.git /opt/push1k \
    && cd /opt/push1k && git checkout c698c28
COPY docker/train_vot.py docker/run_demo.sh /opt/osrr/
ENV PYTHONPATH=/opt/push1k
WORKDIR /opt/push1k
CMD ["bash", "/opt/osrr/run_demo.sh"]
