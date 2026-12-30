"""Sayt va keyingi so'z bashorat API sini mahalliy ishga tushirish."""

import json
import re
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA_PATH = ROOT / "data" / "matn.txt"
MODEL_PATH = ROOT / "models" / "next_word_rnn.pth"
TOKEN_RE = re.compile(r"[\wʻ’‘'-]+|[.,!?;:]", re.UNICODE)
MODEL = None


def tokens(text: str) -> list[str]:
    words = TOKEN_RE.findall(text.lower().replace("'", "ʻ"))
    # Keng tarqalgan yozuv xatosini hisobga olamiz: "xavo" -> "havo".
    return ["havo" if word == "xavo" else word for word in words]


def load_model():
    global MODEL
    if not MODEL_PATH.exists():
        return None
    try:
        import torch
        from src.model import NextWordRNN

        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        vocab = checkpoint["vocab"]
        net = NextWordRNN(len(vocab), checkpoint["embedding_dim"], checkpoint["hidden_size"])
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        MODEL = (torch, net, vocab, checkpoint["context_size"])
        return MODEL
    except Exception as exc:
        print(f"Model yuklanmadi, demo rejimi ishlaydi: {exc}")
        return None


def predict(text: str, top_k: int = 5) -> dict:
    words = tokens(text)
    if not words:
        return {"suggestions": [], "mode": "demo"}
    loaded = MODEL or load_model()
    if loaded:
        torch, net, vocab, context_size = loaded
        context = words[-context_size:]
        ids = [vocab.get(word, 0) for word in context]
        ids = [0] * (context_size - len(ids)) + ids
        with torch.inference_mode():
            probs = torch.softmax(net(torch.tensor([ids], dtype=torch.long)), dim=-1)[0]
            values, indexes = torch.topk(probs, min(top_k, len(vocab)))
        reverse = {index: word for word, index in vocab.items()}
        return {"suggestions": [{"word": reverse.get(i, "<unk>"), "probability": float(p)}
                                 for p, i in zip(values.tolist(), indexes.tolist())], "mode": "rnn"}

    corpus = tokens(DATA_PATH.read_text(encoding="utf-8")) if DATA_PATH.exists() else []
    context = words[-min(5, len(words)):]
    counts = Counter()
    for width in range(len(context), 0, -1):
        suffix = context[-width:]
        for i in range(len(corpus) - width):
            if corpus[i:i + width] == suffix:
                counts[corpus[i + width]] += 1
        if counts:
            break
    if not counts:
        weather_words = {"havo", "ob", "ob-havo", "bugungi", "bugun", "harorat", "yomgir", "yomgʻir", "quyosh"}
        if any(word in weather_words for word in words):
            counts.update({"yaxshi": 1, "yomon": 1})
        else:
            counts.update({"yaxshi": 1, "davom": 1, "bo‘ladi": 1, "matn": 1, "so‘z": 1})
    total = sum(counts.values())
    suggestions = [{"word": word, "probability": count / total}
                   for word, count in counts.most_common(top_k)]
    return {"suggestions": suggestions, "mode": "demo"}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            length = min(int(self.headers.get("Content-Length", "0")), 16_384)
            body = json.loads(self.rfile.read(length) or b"{}")
            result = predict(str(body.get("text", ""))[:2000], max(1, min(int(body.get("top_k", 5)), 10)))
            payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        except (ValueError, TypeError, json.JSONDecodeError):
            self.send_error(400, "Noto‘g‘ri so‘rov")

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("NextWord sayti: http://127.0.0.1:8765")
    print("To‘xtatish uchun Ctrl+C bosing")
    server.serve_forever()
