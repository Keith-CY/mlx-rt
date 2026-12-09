"""Anonymous, metadata-only access to Hugging Face model repositories: the repository listing,
config.json, and the JSON header of safetensors files (two range requests per file). No weights
are downloaded."""
import json, struct, time, urllib.request, urllib.parse, urllib.error

UA = {"User-Agent": "safetensors-header-survey/0.1"}
BASE = "https://huggingface.co"

def _get(url, headers=None, tries=4):
    h = dict(UA); h.update(headers or {})
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i + 1 < tries:
                time.sleep((20 if e.code == 429 else 3) * (i + 1)); continue
            raise
        except Exception:
            if i + 1 < tries:
                time.sleep(3 * (i + 1)); continue
            raise

def search(query, author=None, limit=15, library="mlx"):
    q = {"search": query, "limit": limit, "sort": "downloads", "direction": -1}
    if author: q["author"] = author
    if library: q["filter"] = library
    return json.loads(_get(f"{BASE}/api/models?" + urllib.parse.urlencode(q)))

def info(repo, revision=None):
    url = f"{BASE}/api/models/{repo}" + (f"/revision/{revision}" if revision else "") + "?blobs=true"
    return json.loads(_get(url))

def text(repo, rev, path):
    return _get(f"{BASE}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}").decode()

def header(repo, rev, path, first=262144):
    """The JSON header of a safetensors file: one range request, a second if the header is longer."""
    url = f"{BASE}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
    head = _get(url, {"Range": f"bytes=0-{first - 1}"})
    n = struct.unpack("<Q", head[:8])[0]
    if n > 400_000_000:
        raise ValueError(f"header of {n} bytes")
    body = head[8:8 + n]
    if len(body) < n:
        body += _get(url, {"Range": f"bytes={8 + len(body)}-{8 + n - 1}"})[:n - len(body)]
    return json.loads(body)
