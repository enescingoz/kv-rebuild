"""Retry malformed memory replies using only the message numbers inside the prompt."""

from cited_reader import ask, parse, prompt


def options(prefix, size):
    """Valid next fragments in the citation header. None releases the answer text."""
    if not prefix:
        return ["Unknown", "Sources"] if size else ["Unknown"]
    if prefix == "Unknown":
        return []
    if prefix == "Sources":
        return [" "]
    if not prefix.startswith("Sources "):
        raise ValueError("Unexpected reply prefix")
    numbers, sep, answer = prefix[8:].partition("\n")
    remaining = {str(i) for i in range(1, size + 1)}
    *chosen, part = numbers.split(",")
    for num in chosen:
        if num not in remaining:
            raise ValueError("Invalid or repeated citation")
        remaining.remove(num)
    if sep:
        if part not in remaining:
            raise ValueError("Missing final source number")
        if not answer:
            return ["Answer"]
        if not answer.startswith("Answer"):
            raise ValueError("Unexpected answer prefix")
        return None
    digits = {
        v[len(part)] for v in remaining if v.startswith(part) and len(v) > len(part)
    }
    if part in remaining:
        digits.add("\n")
        if len(remaining) > 1:
            digits.add(",")
    if not digits:
        raise ValueError("No valid citation after this prefix")
    return sorted(digits)


class CitationMask:
    """MLX greedy decoding, with a mask only up to the start of the answer."""

    def __init__(self, tok, width, size):
        parts = ["Sources", "Unknown", " ", "\n", "Answer", ",", *"0123456789"]
        self.tokens = {}
        for part in parts:
            ids = tok.encode(part, add_special_tokens=False)
            if len(ids) != 1 or tok.decode(ids) != part:
                raise ValueError("Expected the Qwen digits and header vocabulary")
            self.tokens[part] = ids[0]
        self.stop = sorted(tok.eos_token_ids)
        if not self.stop:
            raise ValueError("Missing end of sequence")
        self.text = {token: part for part, token in self.tokens.items()}
        self.width = width
        self.size = size
        self.done = False

    def __call__(self, tokens, logits):
        import mlx.core as mx

        if self.done:
            return logits
        if tokens.ndim != 1 or len(tokens) < self.width or logits.shape[0] != 1:
            raise ValueError("Expected a single complete prompt")
        suffix = tokens[self.width :].tolist()
        if suffix and suffix[-1] in self.stop:
            return logits
        valid = options("".join(self.text[i] for i in suffix), self.size)
        if valid is None:
            self.done = True
            return logits
        indices = mx.array([self.tokens[v] for v in valid] or self.stop)
        masked = mx.full_like(logits, -float("inf"))
        masked[:, indices] = logits[:, indices]
        return masked


def retry(reader, records, date, question):
    """Use the original prompt, unchanged. Keep an explicit abstention path."""
    from mlx_lm import stream_generate

    model, tok = reader
    ids = tok.apply_chat_template(
        prompt(records, date, question), tokenize=True, add_generation_prompt=True
    )
    if len(ids) + 80 > 32768:
        raise ValueError("Reader context exceeded")
    mask = CitationMask(tok, len(ids), len(records))
    reply = ""
    for step in stream_generate(
        model, tok, prompt=ids, max_tokens=80, logits_processors=[mask]
    ):
        reply += step.text
        if reply.count("\n") >= 2:
            reply = "\n".join(reply.split("\n")[:2])
            break
        if step.finish_reason == "length":
            reply = ""
    status, text, refs = parse(reply, records)
    return {
        "status": status,
        "text": text,
        "indices": refs,
        "sources": [records[i] for i in refs],
        "prompt": len(ids),
    }


def read(reader, records, date, question):
    """Retry a malformed reply once. Keep valid replies and abstentions unchanged."""
    result = ask(reader, records, date, question)
    retried = result["status"] == "invalid"
    if retried:
        result = retry(reader, records, date, question)
    return {**result, "retried": retried}
