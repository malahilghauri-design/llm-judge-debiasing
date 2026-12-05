"""LLM judges.

A judge takes a question and two candidate responses and picks a winner.
The shipped judge is a likelihood judge: it scores the verdict by the
log-probability of the next token being 'A' or 'B'. This is deterministic
(no sampling), fast, and works with any causal language model.
"""
from dataclasses import dataclass

JUDGE_PROMPT = """Question: {question}

Response A:
{response_a}

Response B:
{response_b}

Which response is better? Answer with A or B.
Answer:"""


@dataclass
class Verdict:
    winner: str  # "A", "B", or "tie"
    margin: float  # logprob(A) - logprob(B); positive favors A
    logprob_a: float
    logprob_b: float


class BaseJudge:
    def judge(self, question, response_a, response_b, system_note=""):
        raise NotImplementedError

    def generate(self, question, max_tokens=120):
        raise NotImplementedError


class LikelihoodJudge(BaseJudge):
    """Pairwise judge using next-token log-probabilities of 'A' vs 'B'."""

    def __init__(self, model_name, dtype="float16", device="cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        torch_dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype
        )
        self.model.to(device)
        self.model.eval()
        self._a_id = self.tokenizer.encode("A", add_special_tokens=False)[0]
        self._b_id = self.tokenizer.encode("B", add_special_tokens=False)[0]

    def _build_prompt(self, question, response_a, response_b, system_note=""):
        body = JUDGE_PROMPT.format(
            question=question, response_a=response_a, response_b=response_b
        )
        if system_note:
            body = system_note + "\n\n" + body
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": body}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return body

    def _logprobs(self, prompt):
        import torch

        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            logits = self.model(ids).logits[0, -1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        return float(logp[self._a_id]), float(logp[self._b_id])

    def judge(self, question, response_a, response_b, system_note=""):
        prompt = self._build_prompt(question, response_a, response_b, system_note)
        la, lb = self._logprobs(prompt)
        margin = la - lb
        winner = "A" if margin > 0 else "B"
        return Verdict(winner=winner, margin=margin, logprob_a=la, logprob_b=lb)

    def generate(self, question, max_tokens=120):
        import torch

        prompt = f"Question: {question}\nAnswer:"
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            out[0][ids.shape[1]:], skip_special_tokens=True
        ).strip()
