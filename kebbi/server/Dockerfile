# 小慈's program for the Kebbi 3 on the MedCare server (compose.yml beside this file; README: "On the shared server")
FROM python:3.13-slim
ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Taipei \
    HOME=/kebbi/home MEDCARE_ROBOT_APP=/robot MEDCARE_KEBBI_DEVICE=kebbi-3
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock
COPY robot /robot
WORKDIR /kebbi
COPY host host
COPY device device
COPY design design
# She moves (the user, 28 Dec 2026). "--still" at the end keeps every motor still, as compose-kebbi2.yml does.
CMD ["python", "-m", "host"]
