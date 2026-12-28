FROM python:3.12-slim

WORKDIR /home/app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY train.py .

ENTRYPOINT ["python", "train.py"]