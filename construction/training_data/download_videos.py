"""Download HealthVidQA videos at 720p (mp4 + audio merged) for offline judging
and step-generation.

Design:
  - Reads the refined HealthVidQA JSON, deduplicates by video_id so each
    YouTube video is downloaded exactly once (~14,691 calls instead of 73K).
  - 720p adaptive streams from YouTube come as separate video and audio,
    so we download both and merge with ffmpeg.
  - Atomic write: streams go to a temp dir; only on successful merge does
    the final {video_id}.mp4 appear in the output dir. A crashed run leaves
    no half-files behind that could confuse later resume.
  - Resume safety: existing {video_id}.mp4 files are skipped.
  - Failure tracking: every failure is categorized (private, age-restricted,
    geo-blocked, network, ffmpeg, other) and persisted to failed_downloads.json
    after every batch flush — Ctrl-C never loses the failure log.
  - Disk monitoring: aborts cleanly if free space drops below a threshold,
    so you don't fill the disk and corrupt other things.
  - Parallel: ThreadPoolExecutor with N workers; YouTube tolerates a small
    amount of concurrency from one IP, more is risky.
  - OAuth: if any videos require login, the script does ONE interactive OAuth
    flow on the main thread before workers start, then all workers reuse the
    cached token — no interleaved prompts.

Usage (Windows PowerShell):
  python download_videos.py ^
    --input  D:\\HealthVidQA\\HealthVidQA_refined.json ^
    --output-dir D:\\HealthVidQA\\videos ^
    --workers 3
"""

import argparse
import json
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# pytubefix is the dependency; install with: pip install pytubefix
# We import lazily inside the worker so the script's --help works even
# without pytubefix installed.


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #

# Message substrings that indicate a video is permanently gone.
# We match these against the full error message (lowercased) so we catch
# cases where pytubefix raises a generic exception (e.g. a VideoUnavailable
# subclass) whose message contains these phrases, regardless of class name.
PERMANENT_MSG_PATTERNS = (
    "is unavailable",           # VideoUnavailable generic form
    "no longer available",      # removed / account terminated
    "has been terminated",      # AccountTerminated
    "been removed",
    "video unavailable",
    "is a private video",       # owner-restricted, OAuth doesn't help
    "private video",
)

# Exception class names that are also always permanent, regardless of message.
PERMANENT_EXCEPTION_CLASSES = frozenset([
    "VideoUnavailable",
    "AccountTerminated",
    "VideoPrivate",
])

# Substring matches against str(exception). Order matters — more specific
# patterns first.
ERROR_PATTERNS = [
    ("rate_limit",     ("429", "too many requests")),
    ("age_restricted", ("age", "restricted", "sign in to confirm")),
    ("private",        ("private",)),
    ("members_only",   ("members-only", "members only", "join this channel")),
    ("login_required", ("requires login", "please sign in",
                        "sign in to confirm")),
    ("removed",        ("video unavailable", "removed", "terminated", "deleted",
                        "no longer available", "is unavailable")),
    ("geo_blocked",    ("not available in your country", "geo", "region")),
    ("livestream",     ("live event", "livestream", "premiere")),
    ("network",        ("connection", "timeout", "timed out", "resolve",
                        "network", "ssl")),
    ("regex_match",    ("regexmatcherror", "regex_search")),  # pytube parsing fail
    ("no_streams",     ("no streams", "no matching streams")),
]


def classify_error(exc):
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    blob = name + " " + msg
    for label, markers in ERROR_PATTERNS:
        for m in markers:
            if m in blob:
                return label
    return "other"


def is_rate_limit_error(exc):
    """Check if the exception indicates HTTP 429 from YouTube."""
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg


def is_permanent_error(exc):
    """Return True if this exception means the video is permanently gone.

    Checks both the exception class name AND the message text, because
    pytubefix sometimes raises VideoUnavailable subclasses or plain exceptions
    whose class name does not signal permanence but whose message does.
    """
    if type(exc).__name__ in PERMANENT_EXCEPTION_CLASSES:
        return True
    msg_lower = str(exc).lower()
    for pattern in PERMANENT_MSG_PATTERNS:
        if pattern in msg_lower:
            return True
    return False


# --------------------------------------------------------------------------- #
# Disk monitoring
# --------------------------------------------------------------------------- #

def free_gb(path):
    """Return free disk space (GB) on the volume containing `path`."""
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024 ** 3)


# --------------------------------------------------------------------------- #
# OAuth preflight — called once on the main thread before workers start
# --------------------------------------------------------------------------- #

def ensure_oauth_token(temp_root):
    """Trigger the OAuth device-code flow on the main thread so the token is
    cached before any worker thread tries to use it.

    Per pytubefix docs: "you will only receive the authentication request
    if you call the download() method." So `.streams` access is NOT enough
    to cache the token — we have to actually download something. We pick
    the smallest available stream of a short public video, write it to the
    temp dir, then delete it.

    pytubefix caches the token in the user's home directory. Once cached,
    YouTube(..., use_oauth=True, allow_oauth_cache=True) in worker threads
    will silently reuse it without prompting again.

    Returns (success, was_rate_limited).  If was_rate_limited is True, the
    caller should warn the user prominently — their IP is currently blocked
    and downloads will likely fail.
    """
    import os
    try:
        from pytubefix import YouTube
        # Short, always-public video — "Me at the zoo", the first YouTube video.
        test_url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
        yt = YouTube(test_url, use_oauth=True, allow_oauth_cache=True)

        # Pick the smallest stream available — we only care about triggering
        # the auth flow, not actually getting the video.
        stream = (yt.streams
                    .filter(progressive=True)
                    .order_by("resolution")
                    .asc()
                    .first())
        if stream is None:
            stream = yt.streams.first()
        if stream is None:
            print("   OAuth preflight: test video has no streams available.",
                  flush=True)
            return (False, False)

        oauth_test_dir = temp_root / "_oauth_test"
        oauth_test_dir.mkdir(parents=True, exist_ok=True)
        # This is what actually triggers the device-code prompt the first
        # time. Subsequent runs use the cached token silently.
        out_path = stream.download(
            output_path=str(oauth_test_dir),
            filename="oauth_probe.mp4",
        )
        # Clean up — we don't need the file.
        try:
            os.remove(out_path)
        except Exception:
            pass
        try:
            oauth_test_dir.rmdir()
        except Exception:
            pass
        return (True, False)
    except Exception as exc:
        print(f"   OAuth preflight failed: {exc}", flush=True)
        return (False, is_rate_limit_error(exc))


# --------------------------------------------------------------------------- #
# Download logic — runs inside a worker thread
# --------------------------------------------------------------------------- #

# Lock around stdout so parallel logs don't interleave mid-line.
_print_lock = threading.Lock()
def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)

# Set by main() to True after a successful OAuth preflight.
# Workers read this flag to decide whether to attempt OAuth retry.
_oauth_available = False

# ---- Rate-limit coordination -------------------------------------------- #
# When any worker hits HTTP 429, it sets `_paused_until` to a future time.
# All workers check this at the start of each download and sleep until that
# time before proceeding. This stops the cascade of guaranteed-failure
# requests once YouTube starts blocking the IP.
_rate_lock = threading.Lock()
_paused_until = 0.0          # epoch seconds; 0 = not paused
_consecutive_429 = 0         # count, used to escalate backoff
_BACKOFF_SCHEDULE = [60, 180, 300, 600, 900]  # seconds: 1m, 3m, 5m, 10m, 15m
# After this many *post-pause* 429s without an intervening success, give up:
# the block is sustained and continued requests likely make it worse.
_GIVE_UP_AFTER_N_429 = 5
_should_abort = False        # set True to tell the main loop to stop
_abort_reason = ""


def _trigger_rate_limit_pause():
    """Called when a worker sees a 429. Sets a global pause-until time that
    scales with how many post-pause 429s we've seen.

    If a 429 arrives while we're already paused (because another worker was
    mid-request when the first 429 hit), we don't escalate the backoff —
    that 429 was unavoidable in-flight, not a fresh signal.
    """
    global _paused_until, _consecutive_429, _should_abort, _abort_reason
    with _rate_lock:
        now = time.time()
        already_paused = _paused_until > now
        if already_paused:
            # In-flight collision; don't escalate, just join the existing pause.
            return None  # signals caller: don't print another pause line
        idx = min(_consecutive_429, len(_BACKOFF_SCHEDULE) - 1)
        wait_s = _BACKOFF_SCHEDULE[idx]
        _paused_until = now + wait_s
        _consecutive_429 += 1
        if _consecutive_429 >= _GIVE_UP_AFTER_N_429:
            _should_abort = True
            _abort_reason = (
                f"Hit {_consecutive_429} consecutive 429 errors with no "
                f"successful downloads in between. YouTube is rate-limiting "
                f"this IP. Stop, wait several hours (or change network), "
                f"then retry with --workers 1 --throttle 5."
            )
        return wait_s


def _note_success():
    """Called after any successful download to reset the 429 counter."""
    global _consecutive_429
    with _rate_lock:
        _consecutive_429 = 0


def _wait_if_paused():
    """Block until the global pause expires, or abort signal is set."""
    while True:
        with _rate_lock:
            if _should_abort:
                return  # let caller bail out
            remaining = _paused_until - time.time()
        if remaining <= 0:
            return
        # Sleep in small chunks so Ctrl-C remains responsive.
        time.sleep(min(remaining, 5.0))


def _is_aborting():
    with _rate_lock:
        return _should_abort


def download_one(video_id, video_url, output_dir, temp_root, max_height,
                 throttle_sec=0.0):
    """Download one video. Returns dict with status info.

    Special cases:
      - Permanently gone (unavailable / terminated): logged with
        skipped_permanent=True, never retried.
      - LoginRequired: retried once with OAuth using the pre-cached token
        (no interactive prompt — preflight already handled that on main thread).
      - HTTP 429: triggers a global pause across all workers.

    `throttle_sec` adds a deliberate delay before each request to stay
    under YouTube's rate limit when running with multiple workers.
    """
    from pytubefix import YouTube
    from pytubefix.exceptions import LoginRequired

    # Block here if another worker recently saw a 429.
    _wait_if_paused()
    if _is_aborting():
        return {
            "video_id": video_id,
            "video_url": video_url,
            "status": "failed",
            "error_type": "rate_limit",
            "error_message": "skipped: aborting due to sustained rate limiting",
            "exception_class": "Aborted",
            "skipped_permanent": False,
            "oauth_attempted": False,
        }
    if throttle_sec > 0:
        time.sleep(throttle_sec)

    final_path = output_dir / f"{video_id}.mp4"
    if final_path.exists():
        return {"video_id": video_id, "status": "skipped_exists"}

    # Per-video temp dir for stream parts and the in-progress merge.
    temp_dir = temp_root / video_id
    temp_dir.mkdir(parents=True, exist_ok=True)

    def _build_yt(use_oauth=False, client=None):
        kwargs = dict(use_oauth=use_oauth, allow_oauth_cache=True)
        if client is not None:
            kwargs["client"] = client
        try:
            return YouTube(video_url, **kwargs)
        except TypeError:
            # Older pytubefix versions don't accept the `client` kwarg.
            # Fall back to the default client.
            kwargs.pop("client", None)
            return YouTube(video_url, **kwargs)

    def _is_login_or_age_error(exc):
        """Returns True for any error that signing in might fix.

        pytubefix raises different exception types for different login-required
        cases (LoginRequired, AgeRestrictedError, sometimes generic
        VideoUnavailable subclasses), so we also match on message text.
        """
        if isinstance(exc, LoginRequired):
            return True
        msg = str(exc).lower()
        return (
            "requires login" in msg
            or "please sign in" in msg
            or "sign in to confirm" in msg
            or ("age" in msg and "restricted" in msg)
        )

    def _attempt(yt):
        """Core download logic. Raises on any error."""
        # Find best video stream (no audio) <= target height, mp4 only.
        video_streams = (
            yt.streams
              .filter(adaptive=True, file_extension="mp4", only_video=True)
              .order_by("resolution")
              .desc()
        )
        chosen_video = None
        for s in video_streams:
            try:
                h = int((s.resolution or "0p").rstrip("p"))
            except ValueError:
                continue
            if h <= max_height:
                chosen_video = s
                break

        if chosen_video is None:
            # Fallback: any progressive (combined) stream.
            prog = (yt.streams
                      .filter(progressive=True, file_extension="mp4")
                      .order_by("resolution").desc().first())
            if prog is None:
                raise RuntimeError(
                    f"No mp4 streams available at <={max_height}p")
            prog.download(output_path=str(temp_dir), filename="video.mp4")
            (temp_dir / "video.mp4").replace(final_path)
            return {
                "video_id": video_id,
                "status": "ok_progressive",
                "resolution": prog.resolution,
                "size_mb": final_path.stat().st_size / (1024 ** 2),
            }

        # Best audio stream (prefer mp4, fall back to webm).
        audio = (yt.streams
                   .filter(adaptive=True, only_audio=True, file_extension="mp4")
                   .order_by("abr").desc().first())
        if audio is None:
            audio = (yt.streams
                       .filter(adaptive=True, only_audio=True)
                       .order_by("abr").desc().first())
        if audio is None:
            raise RuntimeError("No audio streams available")

        v_path = temp_dir / "video.mp4"
        a_ext = "mp4" if audio.mime_type.endswith("mp4") else "webm"
        a_path = temp_dir / f"audio.{a_ext}"
        chosen_video.download(output_path=str(temp_dir), filename=v_path.name)
        audio.download(output_path=str(temp_dir), filename=a_path.name)

        merged_path = temp_dir / "merged.mp4"
        import subprocess
        cmd = [
            "ffmpeg", "-y",
            "-i", str(v_path),
            "-i", str(a_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            "-loglevel", "error",
            str(merged_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (code {result.returncode}): "
                f"{result.stderr.strip()[:300]}"
            )

        # Atomic move: if anything above crashed, the final .mp4 simply
        # doesn't exist and the next run re-downloads cleanly.
        merged_path.replace(final_path)
        return {
            "video_id": video_id,
            "status": "ok",
            "resolution": chosen_video.resolution,
            "size_mb": final_path.stat().st_size / (1024 ** 2),
        }

    oauth_attempted = False
    try:
        # First attempt: no OAuth, default client.
        try:
            yt = _build_yt(use_oauth=False)
            return _attempt(yt)
        except Exception as first_exc:
            # If the error is something signing in might fix, retry with OAuth.
            if not _is_login_or_age_error(first_exc):
                raise  # not a login issue; let the outer handler classify it
            if not _oauth_available:
                raise  # OAuth was not set up; can't help

        # OAuth retry. We try a couple of clients because pytubefix's default
        # OAuth client (TV) sometimes can't access age-gated content even
        # when authenticated, while WEB/ANDROID can. Order is intentional.
        oauth_attempted = True
        last_exc = None
        for client in ("WEB", "ANDROID", None):  # None = pytubefix default
            try:
                yt_oauth = _build_yt(use_oauth=True, client=client)
                return _attempt(yt_oauth)
            except Exception as exc:
                last_exc = exc
                # Only worth trying another client if it's still a login issue;
                # other errors (network, no streams) won't change.
                if not _is_login_or_age_error(exc):
                    raise
        # All OAuth clients exhausted; fall through to failure logging.
        raise last_exc

    except Exception as exc:
        permanent = is_permanent_error(exc)

        # If YouTube rate-limited us, signal all workers to pause. We don't
        # mark the video as permanent — it can be retried after the cooldown.
        if is_rate_limit_error(exc):
            wait_s = _trigger_rate_limit_pause()
            if wait_s is not None:
                # First 429 of this pause window — print pause notice.
                safe_print(
                    f"   ⏸ HTTP 429 hit — pausing all workers for {wait_s}s "
                    f"(consecutive 429s: {_consecutive_429})"
                )
                if _is_aborting():
                    safe_print(
                        "   ⛔ Sustained rate limiting detected. Aborting "
                        "remaining downloads. Wait several hours before retrying."
                    )
            # else: an in-flight 429 during an existing pause — already counted

        return {
            "video_id": video_id,
            "video_url": video_url,
            "status": "failed",
            "error_type": classify_error(exc),
            "error_message": str(exc)[:500],
            "exception_class": type(exc).__name__,
            "skipped_permanent": permanent,
            "oauth_attempted": oauth_attempted,
        }
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def collect_unique_videos(samples):
    """Dedupe by video_id, preserve first-seen video_url."""
    seen = {}
    for s in samples:
        vid = s.get("video_id")
        url = s.get("video_url")
        if not vid or not url:
            continue
        if vid not in seen:
            seen[vid] = url
    return seen  # dict[video_id -> video_url]


def save_failures(failed_path, failures):
    failed_path.parent.mkdir(parents=True, exist_ok=True)
    with failed_path.open("w", encoding="utf-8") as f:
        json.dump(list(failures.values()), f, indent=2, ensure_ascii=False)


def load_existing_failures(failed_path):
    if not failed_path.exists():
        return {}
    try:
        with failed_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {r["video_id"]: r for r in data if "video_id" in r}
    except Exception:
        return {}


def main():
    global _oauth_available

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Refined HealthVidQA JSON (post duration-filter).")
    ap.add_argument("--output-dir", required=True,
                    help="Directory to save {video_id}.mp4 files.")
    ap.add_argument("--temp-dir", default=None,
                    help="Working directory for in-progress downloads. "
                         "Defaults to <output-dir>/_tmp. Should ideally be "
                         "on the same volume as --output-dir for fast renames.")
    ap.add_argument("--workers", type=int, default=3,
                    help="Concurrent downloads. 3-4 is reasonable; more "
                         "risks YouTube throttling.")
    ap.add_argument("--max-height", type=int, default=720,
                    help="Max video resolution height. Default: 720.")
    ap.add_argument("--min-free-gb", type=float, default=50.0,
                    help="Abort if free disk space drops below this many GB. "
                         "Default: 50.")
    ap.add_argument("--flush-every", type=int, default=50,
                    help="Persist failure log after every N completed videos.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional: only attempt the first N unique videos "
                         "(for testing).")
    ap.add_argument("--no-oauth", action="store_true",
                    help="Disable OAuth entirely; login-required videos will "
                         "just be logged as failures.")
    ap.add_argument("--throttle", type=float, default=0.0,
                    help="Sleep this many seconds before each download "
                         "request. Helps avoid HTTP 429 rate limiting. "
                         "Try 1.0-3.0 if you see lots of 429s. Default: 0.")
    ap.add_argument("--retry-only-failed", action="store_true",
                    help="Only attempt videos listed in failed_downloads.json "
                         "(excluding permanent-skips). Use this when running "
                         "on a different machine to retry the failures from "
                         "a previous run, without re-downloading videos that "
                         "are already complete on the original machine.")
    args = ap.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    temp_root = Path(args.temp_dir) if args.temp_dir else (output_dir / "_tmp")
    failed_path = output_dir / "failed_downloads.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)

    # Sanity-check pytubefix is installed before doing real work.
    try:
        import pytubefix  # noqa: F401
    except ImportError:
        sys.exit("pytubefix not installed. Run: pip install pytubefix")

    # Sanity-check ffmpeg is on PATH.
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH. Install via: winget install Gyan.FFmpeg")

    print(f"Loading: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        samples = json.load(f)

    unique = collect_unique_videos(samples)
    print(f"   {len(samples)} samples -> {len(unique)} unique video_ids")

    # Load prior failures (whether or not we're using retry-only mode).
    failures = load_existing_failures(failed_path)
    n_perm_prior = sum(1 for r in failures.values() if r.get("skipped_permanent"))

    if args.retry_only_failed:
        # ----- Retry-only mode -------------------------------------------- #
        # Build todo SOLELY from failed_downloads.json, skipping permanent
        # entries.  Used when running on a fresh machine that doesn't have
        # the full set of already-downloaded .mp4 files locally — so the
        # ordinary "skip files already on disk" check would mis-classify
        # everything as needing download.
        if not failures:
            sys.exit(
                "--retry-only-failed was set, but no failed_downloads.json "
                f"was found at {failed_path}. Nothing to retry."
            )
        print(f"   --retry-only-failed: building todo from "
              f"{failed_path.name} only.")
        print(f"   {len(failures)} prior failures loaded "
              f"({n_perm_prior} permanent-skip, rest will retry).")
        todo = {}
        n_skipped_perm = 0
        n_missing_url = 0
        n_already_done = 0
        for vid, rec in list(failures.items()):
            if (output_dir / f"{vid}.mp4").exists():
                # File is already here — drop from failures, don't queue.
                failures.pop(vid, None)
                n_already_done += 1
                continue
            if rec.get("skipped_permanent"):
                n_skipped_perm += 1
                continue
            url = unique.get(vid) or rec.get("video_url")
            if not url:
                n_missing_url += 1
                continue
            todo[vid] = url
        print(f"   {n_skipped_perm} permanent-skip skipped, "
              f"{n_already_done} already on disk, "
              f"{n_missing_url} missing URL, "
              f"{len(todo)} to attempt.")
    else:
        # ----- Normal mode ------------------------------------------------ #
        # Skip videos that are already downloaded (resume safety).
        todo = {vid: url for vid, url in unique.items()
                if not (output_dir / f"{vid}.mp4").exists()}
        skipped = len(unique) - len(todo)
        print(f"   {skipped} already on disk; {len(todo)} to download.")
        print(f"   {len(failures)} prior failures loaded from "
              f"{failed_path.name} ({n_perm_prior} permanent-skip, "
              f"rest will retry).")

        # Re-attempt prior failures UNLESS permanently unrecoverable.
        n_pruned_perm = 0
        for vid, rec in list(failures.items()):
            if (output_dir / f"{vid}.mp4").exists():
                failures.pop(vid, None)
                continue
            if rec.get("skipped_permanent"):
                # Video is gone forever — do not hit YouTube again.
                # IMPORTANT: also remove it from todo, since `todo` was built
                # from the full unique-videos list above and would otherwise
                # still queue it for download.
                if vid in todo:
                    todo.pop(vid)
                    n_pruned_perm += 1
                continue
            url = unique.get(vid)
            if url and vid not in todo:
                todo[vid] = url
        if n_pruned_perm:
            print(f"   Pruned {n_pruned_perm} permanent-skip videos from "
                  f"todo -> {len(todo)} remaining.")

    if args.limit is not None:
        todo = dict(list(todo.items())[:args.limit])
        print(f"   --limit {args.limit}: trimmed to {len(todo)}")

    if not todo:
        print("Nothing to do.")
        return

    # ---------------------------------------------------------------------- #
    # OAuth preflight — single interactive flow on the main thread.
    # Workers reuse the cached token silently; no concurrent prompts.
    # ---------------------------------------------------------------------- #
    if not args.no_oauth:
        print("\nChecking OAuth token (needed for login-required videos)...")
        print("  If prompted, open the URL shown and enter the device code.")
        print("  This will be cached so future runs do not need it.")
        _oauth_available, oauth_429 = ensure_oauth_token(temp_root)
        if _oauth_available:
            print("  OAuth token ready.\n")
        elif oauth_429:
            print("  ⚠️  Your IP appears to be rate-limited by YouTube right now.")
            print("      Downloading will almost certainly fail.")
            print("      Recommended: stop this script (Ctrl-C), wait several")
            print("      hours, then retry with --workers 1 --throttle 5.")
            print("      Or: switch to a different network/VPN.\n")
        else:
            print("  OAuth unavailable; login-required videos will be logged as failures.\n")
    else:
        print("  --no-oauth set; skipping OAuth preflight.\n")
        _oauth_available = False

    # Start workers.
    n_ok = 0
    n_fail = 0
    n_skipped = 0
    completed = 0
    bytes_downloaded = 0
    start_time = time.time()
    aborted = False

    print(f"Starting downloads with {args.workers} workers, max {args.max_height}p")
    print(f"Output: {output_dir}")
    print(f"Temp:   {temp_root}")
    print(f"Min free space guard: {args.min_free_gb:.0f} GB\n")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(download_one, vid, url, output_dir,
                            temp_root, args.max_height, args.throttle): vid
                for vid, url in todo.items()
            }

            for fut in as_completed(futures):
                vid = futures[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    # Should be unreachable — download_one catches its own.
                    result = {
                        "video_id": vid,
                        "video_url": todo.get(vid),
                        "status": "failed",
                        "error_type": "exception",
                        "error_message": str(exc)[:500],
                        "exception_class": type(exc).__name__,
                        "skipped_permanent": is_permanent_error(exc),
                    }

                completed += 1
                status = result["status"]
                if status in ("ok", "ok_progressive"):
                    n_ok += 1
                    bytes_downloaded += int(
                        result.get("size_mb", 0) * 1024 * 1024)
                    failures.pop(vid, None)
                    _note_success()  # reset 429 backoff counter
                    safe_print(
                        f"   [{completed}/{len(todo)}] OK {vid} "
                        f"({result.get('resolution', '?')}, "
                        f"{result.get('size_mb', 0):.1f} MB)"
                    )
                elif status == "skipped_exists":
                    n_skipped += 1
                    failures.pop(vid, None)
                else:  # failed
                    n_fail += 1
                    failures[vid] = result
                    perm_tag = " [permanent-skip]" if result.get("skipped_permanent") else ""
                    safe_print(
                        f"   [{completed}/{len(todo)}] FAIL {vid} "
                        f"[{result.get('error_type')}]{perm_tag} "
                        f"{result.get('error_message', '')[:120]}"
                    )

                # If sustained 429 detected, cancel remaining work and exit.
                if _is_aborting() and not aborted:
                    aborted = True
                    safe_print(f"\n{_abort_reason}\n")
                    for f in futures:
                        if not f.done():
                            f.cancel()
                    break

                # Periodic flush + disk check.
                if completed % args.flush_every == 0:
                    save_failures(failed_path, failures)
                    free = free_gb(output_dir)
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta_min = ((len(todo) - completed) / rate / 60
                               if rate > 0 else 0)
                    safe_print(
                        f"   [progress] ok={n_ok} fail={n_fail} "
                        f"free_disk={free:.1f}GB rate={rate:.2f}/s "
                        f"eta={eta_min:.0f}min"
                    )
                    if free < args.min_free_gb:
                        safe_print(
                            f"   Disk free ({free:.1f}GB) below threshold "
                            f"({args.min_free_gb:.0f}GB). Aborting cleanly. "
                            f"Re-run after freeing space."
                        )
                        aborted = True
                        for f in futures:
                            if not f.done():
                                f.cancel()
                        break
    except KeyboardInterrupt:
        safe_print("\nInterrupted. Persisting state...")
    finally:
        save_failures(failed_path, failures)
        try:
            if temp_root.exists() and not any(temp_root.iterdir()):
                temp_root.rmdir()
        except Exception:
            pass

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Done. Wall time: {elapsed/60:.1f} min")
    print(f"  Successful:      {n_ok}")
    print(f"  Already on disk: {n_skipped}")
    print(f"  Failed:          {n_fail}")
    print(f"  Bytes downloaded this run: {bytes_downloaded / (1024**3):.2f} GB")
    if failures:
        by_type = {}
        n_perm = 0
        for r in failures.values():
            t = r.get("error_type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
            if r.get("skipped_permanent"):
                n_perm += 1
        print(f"\nFailure breakdown ({n_perm} permanent-skip, will not be retried):")
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"    {t}: {c}")
        print(f"\n  Failure log: {failed_path}")
        print(f"  Re-run the same command to retry non-permanent failures.")
    if aborted:
        if _abort_reason:
            print(f"\nAborted: {_abort_reason}")
        else:
            print("\nAborted due to low disk space.")


if __name__ == "__main__":
    main()