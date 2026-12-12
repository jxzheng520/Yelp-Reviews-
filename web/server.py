"""Zero-dependency HTTP server for the two-page Philly Restaurant Recommender web app."""

import gzip
import json
import mimetypes
import os
import resource
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from src.geo import LANDMARKS, NEIGHBORHOOD_ALIASES
from src.prod_recommender import ProdRestaurantRecommender

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.realpath(os.path.join(BASE_DIR, "static"))

PRESET_QUERIES = [
    "dimly lit vibe that serves tacos",
    "upscale intimate omakase",
    "romantic candlelit italian dinner with pasta and wine",
    "sunny outdoor patio for brunch and mimosas in Fairmount",
    "quiet cozy coffee shop to study with pastries in University City",
    "dimmly litt vibe that servs takos in Fishtown",
]


def get_rss_mb() -> float:
    """Return current process RSS in MB across Linux and macOS without psutil."""
    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        try:
            with open(proc_status, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 1)
        except OSError:
            pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 1)
    return round(usage / 1024.0, 1)


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _parse_opt_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "":
        return default
    return float(val)


def _parse_opt_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    return int(val)


def _parse_query_params(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    query = str(raw_params.get("query") or raw_params.get("q") or "").strip()
    if not query:
        raise ValueError("Missing non-empty 'query' parameter.")

    food_w = _parse_opt_float(raw_params.get("food_weight"), 0.75)
    assert food_w is not None
    food_w = min(max(food_w, 0.05), 0.95)

    vibe_w_raw = raw_params.get("vibe_weight")
    if vibe_w_raw is not None and vibe_w_raw != "":
        vibe_w = min(max(float(vibe_w_raw), 0.05), 0.95)
    else:
        vibe_w = round(1.0 - food_w, 4)

    quality_w = _parse_opt_float(raw_params.get("quality_weight"), 0.25)
    assert quality_w is not None
    quality_w = min(max(quality_w, 0.0), 1.0)

    top_k = max(1, min(_parse_opt_int(raw_params.get("top_k"), 5), 25))
    min_stars = _parse_opt_float(raw_params.get("min_stars"), 0.0) or 0.0
    max_dist = _parse_opt_float(raw_params.get("max_distance_miles"), None)
    neighborhood = (raw_params.get("neighborhood") or "").strip() or None
    near_landmark = (raw_params.get("near_landmark") or "").strip() or None
    scoring_mode = str(raw_params.get("scoring_mode") or "harmonic").strip().lower()
    if scoring_mode not in {"harmonic", "arithmetic", "holistic"}:
        scoring_mode = "harmonic"

    return {
        "query": query,
        "top_k": top_k,
        "quality_weight": quality_w,
        "vibe_weight": vibe_w,
        "food_weight": food_w,
        "neighborhood": neighborhood,
        "near_landmark": near_landmark,
        "max_distance_miles": max_dist,
        "min_stars": min_stars,
        "open_only": _parse_bool(raw_params.get("open_only"), default=True),
        "scoring_mode": scoring_mode,
    }


def make_handler(recommender: ProdRestaurantRecommender):
    """Create a request handler class bound to a loaded ProdRestaurantRecommender."""
    neighborhoods = sorted(set(NEIGHBORHOOD_ALIASES.values()))
    landmarks = [
        {"name": k.title(), "key": k, "lat": v[0], "lon": v[1]}
        for k, v in LANDMARKS.items()
    ]
    open_count = sum(1 for b in recommender.businesses if b.get("is_open", 1) == 1)

    class AppHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep logs concise in production stdout
            sys.stderr.write(f"[web] {self.address_string()} - {format % args}\n")

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            cache_control: str = "no-cache",
        ) -> None:
            accept_enc = self.headers.get("Accept-Encoding", "")
            compressed = False
            if "gzip" in accept_enc and len(body) > 512:
                body = gzip.compress(body, compresslevel=5)
                compressed = True

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _serve_static(self, rel_path: str) -> None:
            clean_rel = rel_path.lstrip("/")
            candidate = os.path.realpath(os.path.join(STATIC_DIR, clean_rel))
            if not (candidate == STATIC_DIR or candidate.startswith(STATIC_DIR + os.sep)):
                self._send_json(404, {"error": "Not found"})
                return
            if not os.path.isfile(candidate):
                self._send_json(404, {"error": "Not found"})
                return
            ctype, _ = mimetypes.guess_type(candidate)
            if candidate.endswith(".js"):
                ctype = "application/javascript; charset=utf-8"
            elif candidate.endswith(".css"):
                ctype = "text/css; charset=utf-8"
            elif candidate.endswith(".html"):
                ctype = "text/html; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"

            with open(candidate, "rb") as f:
                data = f.read()
            if clean_rel.startswith("vendor/"):
                cache = "public, max-age=86400"
            else:
                cache = "no-cache"
            self._send_bytes(200, data, ctype, cache_control=cache)

        def _read_request_params(self, query_string: str) -> Dict[str, Any]:
            if self.command == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))
            parsed = urllib.parse.parse_qs(query_string, keep_blank_values=True)
            return {k: v[-1] for k, v in parsed.items()}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._serve_static("index.html")
            elif path in ("/how-it-works", "/how-it-works.html"):
                self._serve_static("how-it-works.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
            elif path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "backend": getattr(recommender.model, "backend_name", "unknown"),
                        "venues": len(recommender.businesses),
                        "open_venues": open_count,
                        "unique_snippets": len(recommender.texts),
                        "rss_mb": get_rss_mb(),
                    },
                )
            elif path == "/api/meta":
                self._send_json(
                    200,
                    {
                        "neighborhoods": neighborhoods,
                        "landmarks": landmarks,
                        "presets": PRESET_QUERIES,
                        "stats": {
                            "venues": len(recommender.businesses),
                            "open_venues": open_count,
                            "unique_snippets": len(recommender.texts),
                            "backend": getattr(recommender.model, "backend_name", "unknown"),
                            "rss_mb": get_rss_mb(),
                        },
                    },
                )
            elif path in ("/api/recommend", "/api/explain"):
                self._handle_query_endpoint(path, parsed.query)
            else:
                self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/api/recommend", "/api/explain"):
                self._handle_query_endpoint(parsed.path, parsed.query)
            else:
                self._send_json(404, {"error": f"Unknown route: {parsed.path}"})

        def _handle_query_endpoint(self, path: str, query_string: str) -> None:
            try:
                raw_params = self._read_request_params(query_string)
                params = _parse_query_params(raw_params)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return

            payload = recommender.explain(**params)
            if path == "/api/recommend":
                payload = {
                    "analysis": payload["analysis"],
                    "params": payload["params"],
                    "latency_ms": payload["latency_ms"],
                    "backend": payload["backend"],
                    "results": payload["results"],
                }
            self._send_json(200, payload)

    return AppHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    vectors_path: str = "data/prod_vectors.npz",
    meta_path: str = "data/prod_meta.json.gz",
    backend: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Initialize the recommender and return a ready ThreadingHTTPServer."""
    recommender = ProdRestaurantRecommender.from_prod_index(
        vectors_path=vectors_path,
        meta_path=meta_path,
        backend=backend,
    )
    handler = make_handler(recommender)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host=host, port=port)
    print(f"Philly Vibe & Food server listening on http://{host}:{port} (RSS: {get_rss_mb()} MB)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
