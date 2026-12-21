# Linux x86-64 runtime for the official DFTHC-SOS verifier.
# kickmix.so is an x86-64 ELF built for CPython 3.13 that needs glibc >= 2.34
# and libstdc++ (CXXABI_1.3.13); Debian bookworm (python:3.13-slim) has both.
# The project's verifiers/ and kickmix/ folders and the submission are mounted
# read-only at run time (see dfthcopt/official.py), so nothing is baked in.
FROM --platform=linux/amd64 python:3.13-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy scipy

ENV PYTHONPATH=/work/kickmix:/work/verifiers \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /work/verifiers
