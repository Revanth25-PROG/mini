"""
Live NIDS Tracking Server powered by the trained Hybrid CNN-Transformer model.

Usage:
    python live_tracker.py
    python live_tracker.py --port 8000 --checkpoint outputs/checkpoints/hybrid_nslkdd.pt
"""
import argparse
import json
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src import config, data_utils, models, utils


SEVERITY_MAP = {
    "Normal": "SAFE",
    "Probe": "MEDIUM",
    "R2L": "HIGH",
    "DoS": "CRITICAL",
    "U2R": "CRITICAL",
}


class LiveTrackerEngine:
    """Loads the Hybrid CNN-Transformer checkpoint and streams NSL-KDD packets."""

    def __init__(self, checkpoint_path: str):
        self.lock = threading.Lock()
        self.device = utils.get_device()
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found at {checkpoint_path}. Train it first with:\n"
                f"  python -m src.train --model hybrid --dataset nslkdd"
            )

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model_name = ckpt["model_name"]
        self.class_names = list(ckpt["class_names"])
        self.model = models.build_model(
            self.model_name, ckpt["num_features"], ckpt["num_classes"]
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.checkpoint_path = checkpoint_path

        # Load preprocessed NSL-KDD test set + raw metadata for display
        _, _, X_test, _, _, y_test, _ = data_utils.load_nslkdd(verbose=False)
        self.X_test = X_test
        self.y_test = y_test

        raw_path = os.path.join(config.DATA_DIR, "nslkdd", config.NSLKDD_TEST_FILE)
        df_raw = pd.read_csv(raw_path, names=data_utils.NSLKDD_COLUMNS, header=None)
        self.raw_meta = df_raw[
            ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "label"]
        ].reset_index(drop=True)

        # Deterministic shuffled order so Normal & Attack packets interleave naturally
        rng = np.random.default_rng(config.SEED)
        self.order = rng.permutation(len(self.X_test))
        self.attack_indices = [
            int(idx) for idx in self.order if self.class_names[int(self.y_test[idx])] != "Normal"
        ]
        self.reset()

    def reset(self):
        with self.lock:
            self.cursor = 0
            self.attack_cursor = 0
            self.packet_counter = 0
            self.stats = {
                "total": 0,
                "normal": 0,
                "threats": 0,
                "by_class": {c: 0 for c in self.class_names},
            }

    @torch.no_grad()
    def next_packets(self, batch_size: int = 1, mode: str = "stream", danger_threshold: float = 0.45):
        batch_size = max(1, min(int(batch_size), 20))
        with self.lock:
            selected_indices = []
            for _ in range(batch_size):
                if mode == "attack" and self.attack_indices:
                    idx = self.attack_indices[self.attack_cursor % len(self.attack_indices)]
                    self.attack_cursor += 1
                else:
                    idx = int(self.order[self.cursor % len(self.order)])
                    self.cursor += 1
                selected_indices.append(idx)

            xb = torch.tensor(self.X_test[selected_indices], dtype=torch.float32, device=self.device)
            logits = self.model(xb)
            probs = F.softmax(logits, dim=1).cpu().numpy()

            normal_idx = self.class_names.index("Normal") if "Normal" in self.class_names else None
            events = []
            for row_i, data_idx in enumerate(selected_indices):
                self.packet_counter += 1
                p = probs[row_i]
                pred_idx = int(np.argmax(p))
                pred_class = self.class_names[pred_idx]
                confidence = float(p[pred_idx])
                threat_score = float(1.0 - p[normal_idx]) if normal_idx is not None else float(1.0 if pred_class != "Normal" else 0.0)
                is_danger = (pred_class != "Normal") or (threat_score >= danger_threshold)

                if pred_class != "Normal":
                    severity = SEVERITY_MAP.get(pred_class, "HIGH")
                elif is_danger:
                    severity = "WARNING"
                else:
                    severity = "SAFE"

                self.stats["total"] += 1
                if is_danger:
                    self.stats["threats"] += 1
                else:
                    self.stats["normal"] += 1
                self.stats["by_class"][pred_class] = self.stats["by_class"].get(pred_class, 0) + 1

                meta = self.raw_meta.iloc[data_idx]
                true_class = self.class_names[int(self.y_test[data_idx])]
                events.append({
                    "id": self.packet_counter,
                    "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                    "protocol": str(meta["protocol_type"]).upper(),
                    "service": str(meta["service"]),
                    "flag": str(meta["flag"]),
                    "duration": int(meta["duration"]),
                    "src_bytes": int(meta["src_bytes"]),
                    "dst_bytes": int(meta["dst_bytes"]),
                    "predicted_class": pred_class,
                    "confidence": round(confidence * 100, 2),
                    "threat_score": round(threat_score * 100, 2),
                    "danger": bool(is_danger),
                    "severity": severity,
                    "true_class": true_class,
                    "raw_label": str(meta["label"]),
                    "probabilities": {
                        c: round(float(p[i]) * 100, 2) for i, c in enumerate(self.class_names)
                    },
                })

            return {
                "events": events,
                "stats": {
                    "total": self.stats["total"],
                    "normal": self.stats["normal"],
                    "threats": self.stats["threats"],
                    "by_class": dict(self.stats["by_class"]),
                },
            }


def make_handler(engine: LiveTrackerEngine, web_dir: str):
    index_path = os.path.join(web_dir, "index.html")

    class TrackerHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if not os.path.exists(index_path):
                    self._send_json({"error": "web/index.html not found"}, status=404)
                    return
                with open(index_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if parsed.path == "/api/info":
                self._send_json({
                    "model_name": engine.model_name,
                    "checkpoint": engine.checkpoint_path,
                    "device": str(engine.device),
                    "total_test_packets": len(engine.X_test),
                    "class_names": engine.class_names,
                })
                return

            if parsed.path == "/api/next":
                qs = parse_qs(parsed.query)
                batch = int(qs.get("batch", ["1"])[0])
                mode = qs.get("mode", ["stream"])[0]
                threshold = float(qs.get("threshold", ["0.45"])[0])
                data = engine.next_packets(batch_size=batch, mode=mode, danger_threshold=threshold)
                self._send_json(data)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/reset":
                engine.reset()
                self._send_json({"ok": True})
                return
            self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format, *args):
            # Suppress noisy per-request HTTP logs
            pass

    return TrackerHandler


def main():
    parser = argparse.ArgumentParser(description="Live NIDS Tracking Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(config.CHECKPOINT_DIR, "hybrid_nslkdd.pt"),
    )
    args = parser.parse_args()

    print(f"[live_tracker] Loading Hybrid CNN-Transformer from {args.checkpoint} ...")
    t0 = time.time()
    engine = LiveTrackerEngine(args.checkpoint)
    print(f"[live_tracker] Ready on {engine.device} in {time.time() - t0:.2f}s "
          f"({len(engine.X_test)} NSL-KDD packets loaded)")

    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, web_dir))
    print(f"[live_tracker] Live dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[live_tracker] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
