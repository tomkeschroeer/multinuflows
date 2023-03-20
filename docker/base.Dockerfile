# Load the base pytorch image
FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime

# Local arguments and envs
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8
ENV PIP_ROOT_USER_ACTION=ignore
ARG DEBIAN_FRONTEND=noninteractive

# Update and install packages
RUN apt-get -y update && apt-get -y upgrade
RUN apt-get -y install \
    build-essential \
    wget \
    curl \
    git \
    make \
    gcc \
    graphviz \
    sudo \
    h5utils \
    vim \

# Install cuda for pykeops
RUN wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda_12.1.0_530.30.02_linux.run
RUN sudo sh cuda_12.1.0_530.30.02_linux.run

# Update python pip
RUN python -m pip install --upgrade pip
RUN python -m pip --version

# Install dependencies
COPY requirements.txt .
RUN python -m pip install --upgrade -r requirements.txt
