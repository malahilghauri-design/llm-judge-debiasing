FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Runs the shipped evaluation: SmolLM2-135M-Instruct on the 12 shortest
# JudgeBench pairs, self-preference probe skipped. Takes about 31 minutes
# on CPU and reproduces the numbers in results/results.json.
CMD ["python", "-m", "scripts.run_evaluation", "--model", "HuggingFaceTB/SmolLM2-135M-Instruct", "--data", "data/judgebench_short.jsonl", "--n", "12", "--no-self"]
