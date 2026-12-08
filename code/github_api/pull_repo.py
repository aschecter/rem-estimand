"""
pull_repo.py: complete issue/PR histories for one repository via the GitHub REST API
(ORM estimand paper, work plan 3.0a, API route).

For one repository and a window [start, end] it saves four compact tables:
  targets.csv          every issue and PR open at any point in the window
                       (number, is_pr, created/closed/merged times, labels,
                       author, author_association, account type)
  comments.csv         issue and PR conversation comments
  review_comments.csv  PR line comments
  reviews.csv          PR reviews (one request per PR active in the window)

It never writes the token. It reads GITHUB_TOKEN from the environment; without
one it runs unauthenticated (60 requests/hour, smoke tests only). Each table is
appended page by page and resumes from checkpoint.json after an interruption.

Usage:
  python pull_repo.py OWNER/REPO OUT_DIR --start 2023-09-01 --end 2024-06-30 [--token-file FILE]
  python pull_repo.py pallets/flask OUT_DIR --start 2024-06-15 --end 2024-06-30 --max-prs 3   # smoke test
"""
from __future__ import annotations
import argparse, csv, json, os, re, sys, time, urllib.parse, urllib.request

API = "https://api.github.com"
TOKEN = os.environ.get("GITHUB_TOKEN")
MAX_PAGES = None   # set by --max-pages (smoke tests only)

TABLES = {
    "targets": ["number", "is_pr", "created_at", "closed_at", "merged_at", "state",
                "state_reason", "draft", "author", "author_type", "author_association",
                "labels", "n_comments", "updated_at"],
    "comments": ["id", "number", "author", "author_type", "author_association",
                 "created_at", "body_len"],
    "review_comments": ["id", "number", "review_id", "in_reply_to_id", "author",
                        "author_type", "author_association", "created_at", "body_len"],
    "reviews": ["id", "number", "author", "author_type", "author_association",
                "submitted_at", "state", "body_len"],
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class DeepPage(Exception):
    """Repeated 5xx on one URL (GitHub times out on deep pages)."""


def get(url):
    """GET with rate-limit handling. Returns (json, next_url)."""
    while True:
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "orm-estimand-research-pull",
            **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = json.loads(r.read())
                remaining = int(r.headers.get("X-RateLimit-Remaining", "1"))
                reset = int(r.headers.get("X-RateLimit-Reset", "0"))
                link = r.headers.get("Link", "")
            if remaining < 20:
                wait = max(0, reset - time.time()) + 5
                log(f"rate limit nearly used; sleeping {wait/60:.1f} min")
                time.sleep(wait)
            get.fails = 0
            m = re.search(r'<([^>]+)>;\s*rel="next"', link)
            return body, (m.group(1) if m else None)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                retry = int(e.headers.get("Retry-After", "0") or 0)
                reset = int(e.headers.get("X-RateLimit-Reset", "0") or 0)
                wait = max(retry, reset - time.time(), 60) + 5
                log(f"HTTP {e.code}; sleeping {wait/60:.1f} min")
                time.sleep(wait)
            elif e.code in (500, 502, 503, 504):
                fails = getattr(get, "fails", 0) + 1; get.fails = fails
                log(f"HTTP {e.code} (attempt {fails}); retrying in 30 s")
                if fails >= 6:
                    get.fails = 0
                    raise DeepPage(url)
                time.sleep(30)
            elif e.code == 404:
                return None, None
            else:
                raise
        except Exception as e:
            log(f"network error {e!r}; retrying in 30 s")
            time.sleep(30)


def user(u):
    u = u or {}
    return u.get("login"), u.get("type")


def num_from_url(u):
    return int(u.rstrip("/").split("/")[-1]) if u else None


class Writer:
    def __init__(self, out, name):
        self.path = os.path.join(out, f"{name}.csv")
        new = not os.path.exists(self.path)
        self.f = open(self.path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=TABLES[name])
        if new:
            self.w.writeheader()
        self.n = 0

    def write(self, row):
        self.w.writerow(row); self.n += 1

    def flush(self):
        self.f.flush()


WINDOW_PAGES = 200   # GitHub stops comment listings at 300 pages and slows on deep pages


def paged(out, ck, key, first_url, handle, rewindow=None):
    """Walk a paginated endpoint, resuming from checkpoint key.

    rewindow(since_iso) -> url restarts the listing at a later `since`. Comment
    endpoints filter `since` on updated_at and sort by created_at, so restarting
    at the last created_at seen misses nothing (updated_at >= created_at); edited
    older comments come back as duplicates, which the builder drops by id.
    """
    state = ck.get(key, {})
    if state.get("done"):
        log(f"{key}: already complete"); return
    url = state.get("next", first_url)
    pages = state.get("pages", 0)
    wpages = state.get("wpages", 0)
    last = state.get("last")
    wstart = state.get("wstart")
    while url:
        try:
            body, nxt = get(url)
        except DeepPage:
            if not (rewindow and last) or last == wstart:
                raise
            body, nxt = [], None
            log(f"{key}: repeated 5xx; re-windowing at {last}")
            url = rewindow(last); wpages = 0; wstart = last
            ck[key] = {"next": url, "pages": pages, "wpages": 0, "last": last, "wstart": wstart}; save_ck(out, ck)
            continue
        if body is None:
            break
        stop = handle(body)
        if body and "created_at" in body[-1]:
            last = max(last or "", body[-1]["created_at"])
        pages += 1; wpages += 1
        if stop or (MAX_PAGES and pages >= MAX_PAGES):
            nxt = None
        elif rewindow and last and last != wstart and (wpages >= WINDOW_PAGES or (nxt is None and len(body) == 100)):
            nxt = rewindow(last); wpages = 0; wstart = last
            log(f"{key}: new window since {last}")
        ck[key] = {"next": nxt, "pages": pages, "wpages": wpages, "last": last, "wstart": wstart}
        save_ck(out, ck)
        if pages % 25 == 0:
            log(f"{key}: {pages} pages")
        url = nxt
    ck[key] = {"done": True, "pages": pages}
    save_ck(out, ck)
    log(f"{key}: done ({pages} pages)")


def save_ck(out, ck):
    """Atomic write with retries: Dropbox briefly locks files while it syncs them."""
    tmp = os.path.join(out, "checkpoint.json.tmp")
    dst = os.path.join(out, "checkpoint.json")
    with open(tmp, "w") as f:
        json.dump(ck, f, indent=1)
    for k in range(20):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            time.sleep(0.5 * (k + 1))
    with open(dst, "w") as f:          # last resort: non-atomic write
        json.dump(ck, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out_dir")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--max-prs", type=int, default=None, help="cap review requests (smoke test)")
    ap.add_argument("--max-pages", type=int, default=None, help="cap pages per endpoint (smoke test)")
    ap.add_argument("--skip-review-comments", action="store_true",
                    help="skip /pulls/comments (500s on large repos); reviews carry review actions")
    ap.add_argument("--token-file", default=None, help="file holding the token (read, never printed)")
    a = ap.parse_args()
    global MAX_PAGES, TOKEN
    MAX_PAGES = a.max_pages
    if a.token_file:
        TOKEN = open(a.token_file, encoding="utf-8").read().strip()
    lim, _ = get(f"{API}/rate_limit")
    log(f"rate limit: {lim['rate']['limit']}/h, remaining {lim['rate']['remaining']}")
    out = os.path.join(a.out_dir, a.repo.replace("/", "__"))
    os.makedirs(out, exist_ok=True)
    ck_path = os.path.join(out, "checkpoint.json")
    ck = json.load(open(ck_path)) if os.path.exists(ck_path) else {}
    since = f"{a.start}T00:00:00Z"
    end = f"{a.end}T23:59:59Z"
    log(f"{a.repo}: window {since} to {end}; {'authenticated' if TOKEN else 'UNAUTHENTICATED (60 req/h)'}")

    # 1. targets: updated since start (covers anything open or closed in the window)
    #    plus everything open now (covers old open targets never updated since start)
    tw = Writer(out, "targets")
    seen = set()
    def h_targets(body):
        for it in body:
            n = it["number"]
            if n in seen:
                continue
            seen.add(n)
            if it["created_at"] > end:
                continue
            if it.get("closed_at") and it["closed_at"] < since:
                continue
            login, typ = user(it.get("user"))
            pr = it.get("pull_request") or {}
            tw.write(dict(number=n, is_pr=int(bool(pr)), created_at=it["created_at"],
                          closed_at=it.get("closed_at"), merged_at=pr.get("merged_at"),
                          state=it.get("state"), state_reason=it.get("state_reason"),
                          draft=it.get("draft"), author=login, author_type=typ,
                          author_association=it.get("author_association"),
                          labels="|".join(l["name"] for l in it.get("labels", [])),
                          n_comments=it.get("comments"), updated_at=it.get("updated_at")))
        tw.flush()
    base = f"{API}/repos/{a.repo}"
    paged(out, ck, "targets_updated",
          f"{base}/issues?state=all&since={since}&sort=updated&direction=asc&per_page=100", h_targets)
    paged(out, ck, "targets_open", f"{base}/issues?state=open&per_page=100", h_targets)

    # 2. conversation comments
    cw = Writer(out, "comments")
    def h_comments(body):
        for c in body:
            if c["created_at"] > end:
                cw.flush(); return True   # sorted by creation: nothing later is needed
            if c["created_at"] < since:
                continue
            login, typ = user(c.get("user"))
            cw.write(dict(id=c["id"], number=num_from_url(c.get("issue_url")), author=login,
                          author_type=typ, author_association=c.get("author_association"),
                          created_at=c["created_at"], body_len=len(c.get("body") or "")))
        cw.flush()
    paged(out, ck, "comments",
          f"{base}/issues/comments?since={since}&sort=created&direction=asc&per_page=100", h_comments,
          rewindow=lambda s: f"{base}/issues/comments?since={s}&sort=created&direction=asc&per_page=100")

    # 3. PR line comments
    rw = Writer(out, "review_comments")
    def h_rc(body):
        for c in body:
            if c["created_at"] > end:
                rw.flush(); return True
            if c["created_at"] < since:
                continue
            login, typ = user(c.get("user"))
            rw.write(dict(id=c["id"], number=num_from_url(c.get("pull_request_url")),
                          review_id=c.get("pull_request_review_id"),
                          in_reply_to_id=c.get("in_reply_to_id"), author=login, author_type=typ,
                          author_association=c.get("author_association"),
                          created_at=c["created_at"], body_len=len(c.get("body") or "")))
        rw.flush()
    if a.skip_review_comments and not ck.get("review_comments", {}).get("done"):
        ck["review_comments"] = {"done": True, "skipped": True}; save_ck(out, ck)
        log("review_comments: skipped (--skip-review-comments)")
    paged(out, ck, "review_comments",
          f"{base}/pulls/comments?since={since}&sort=created&direction=asc&per_page=100", h_rc,
          rewindow=lambda s: f"{base}/pulls/comments?since={s}&sort=created&direction=asc&per_page=100")

    # 4. reviews: one paginated request per PR in the targets table
    import pandas as pd
    t = pd.read_csv(tw.path)
    prs = sorted(int(x) for x in t.loc[t.is_pr == 1, "number"].unique())
    if a.max_prs:
        prs = prs[: a.max_prs]
    vw = Writer(out, "reviews")
    done_prs = set(ck.get("reviews_done", []))
    for k, n in enumerate(prs):
        if n in done_prs:
            continue
        url = f"{base}/pulls/{n}/reviews?per_page=100"
        while url:
            body, url = get(url)
            for v in body or []:
                st = v.get("submitted_at")
                if not st or st < since or st > end:
                    continue
                login, typ = user(v.get("user"))
                vw.write(dict(id=v["id"], number=n, author=login, author_type=typ,
                              author_association=v.get("author_association"), submitted_at=st,
                              state=v.get("state"), body_len=len(v.get("body") or "")))
        vw.flush()
        done_prs.add(n)
        if k % 200 == 0:
            ck["reviews_done"] = sorted(done_prs); save_ck(out, ck)
            log(f"reviews: {k+1}/{len(prs)} PRs")
    ck["reviews_done"] = sorted(done_prs); ck["reviews_complete"] = True; save_ck(out, ck)
    log(f"{a.repo}: complete. targets {len(seen):,} seen; rows written this run: "
        f"targets {tw.n:,}, comments {cw.n:,}, review comments {rw.n:,}, reviews {vw.n:,}")


if __name__ == "__main__":
    main()
