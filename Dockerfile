FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV GID=1000
ENV UID=1000

# SSH variables
ENV RESEARCHER_USERNAME=researcher
ENV RESEARCHER_GROUP=researcher
ENV SSH_USERNAME=researcher
ENV SSH_PASSWORD=foobar
ENV SSH_PORT=2022

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        smbclient \
        openssl \
        python3 \
        python3-pip \
        python3-dev \
        zip \
        nano \
        && python3 -m pip install --no-cache-dir \
        jupyterlab==4.2.5 \   
    && rm -rf /workspace/*

# Researcher UI overrides the CMD for the Dockerfile with start-notebook.sh
# This needs to exist for the jupyter notebook toggle button to function properly.
COPY start-notebook.sh /usr/local/bin/start-notebook.sh
RUN chmod +x /usr/local/bin/start-notebook.sh

# Create user and group
RUN addgroup --gid $GID researcher \
    && useradd --home-dir /workspace --create-home --shell /bin/bash --non-unique --comment '' --uid $UID --gid $GID researcher \
    && chown -R 1000:1000 /workspace

# Add CA certificates
ADD http://aiav2.vgregion.se/VGC%20Root%20CA%20v2.crt /tmp/vgc_root.der
ADD http://aiav2.vgregion.se/VGC%20Issuing%201%20CA%20v2.crt /tmp/vgc_issuing1.der
ADD http://aiav2.vgregion.se/VGC%20Issuing%202%20CA%20v2.crt /tmp/vgc_issuing2.der
ADD http://aiav2.vgregion.se/VGC%20Issuing%201%20CA%20v2(1).crt /tmp/vgc_issuing1_2.der

# Install Python requirements
COPY requirements.txt setup.py ./

RUN pip install -r requirements.txt --no-cache-dir \
    && openssl x509 -inform der -in /tmp/vgc_root.der -out /usr/local/share/ca-certificates/vgc_root.crt \
    && openssl x509 -inform der -in /tmp/vgc_issuing1.der -out /usr/local/share/ca-certificates/vgc_issuing1.crt \
    && openssl x509 -inform der -in /tmp/vgc_issuing1_2.der -out /usr/local/share/ca-certificates/vgc_issuing1_2.crt \
    && openssl x509 -inform der -in /tmp/vgc_issuing2.der -out /usr/local/share/ca-certificates/vgc_issuing2.crt \
    && update-ca-certificates \
    && rm requirements.txt setup.py

RUN pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
RUN pip install mamba-ssm==2.2.2 causal-conv1d==1.4.0

# add these lines for ssh access
RUN apt-get update && apt-get install -y openssh-server \
    && ssh-keygen -A \
    && mkdir /var/run/sshd \
    && echo "${SSH_USERNAME}:${SSH_PASSWORD}" | chpasswd \
    && mkdir /opt/ssh \
    && cp /etc/ssh/sshd_config /opt/ssh/sshd_config \
    && echo "HostKey /opt/ssh/ssh_host_ed25519_key" >> /opt/ssh/sshd_config \
    && echo "Port ${SSH_PORT}" >> /opt/ssh/sshd_config \
    && ssh-keygen -q -N "" -t ed25519 -f /opt/ssh/ssh_host_ed25519_key \
    && chown -R "${RESEARCHER_USERNAME}:${RESEARCHER_GROUP}" /opt/ssh \
    # SSH login fix. Otherwise user is kicked off after login
    && sed -i 's@session\s*required\s*pam_loginuid.so@session optional pam_loginuid.so@g' /etc/pam.d/sshd

# Set the user and working directory
USER researcher
WORKDIR /workspace
