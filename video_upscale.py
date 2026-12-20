"""Optimized, resumable video upscaling pipeline.

Threaded read (PNG decode + tile prep) -> main thread inference -> threaded save (uint8 + PNG encode).
All I/O overlaps with GPU inference.

Work lives in a persistent --work-dir (frames/, upscaled/, manifest.json). Each output frame is
written atomically (tmp + rename), so a job can be interrupted at any time and resumed with
`--resume WORK_DIR`. Frames are ordered numerically, and completed frames are validated.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread

import numpy as np
from PIL import Image

from upscale import (
    MODEL_CONFIGS,
    PRE_PAD,
    _blend_weight,
    _prepare_tile,
    _unpad_tile,
    compute_tile_starts,
    load_coreml_model,
)


def frame_number(p: Path) -> int:
    """Numeric index of frame_<N>.png (width-independent: 0001, 9999, 10000, ...)."""
    return int(re.search(r"(\d+)", p.stem).group(1))


def list_frames(d: Path) -> list[Path]:
    """Frame PNGs sorted numerically (NOT lexicographically)."""
    return sorted(d.glob("frame_*.png"), key=frame_number)


def _save_frame_png(output_path, frame_out):
    """Save a frame as PNG atomically: write to .tmp then rename."""
    out_uint8 = np.clip(frame_out * 255.0, 0, 255).astype(np.uint8)
    tmp = f"{output_path}.tmp"
    Image.fromarray(out_uint8, "RGB").save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, output_path)


def is_valid_output(path: Path, size: tuple[int, int]) -> bool:
    """True if path is a complete PNG of the expected (width, height)."""
    try:
        with Image.open(path) as im:
            if im.size != size:
                return False
            im.verify()
        return True
    except Exception:
        return False


def find_pending(frames_dir: Path, output_dir: Path, out_size: tuple[int, int]):
    """Return (pending_frame_paths, done_count). Removes stale .tmp and invalid outputs."""
    for t in output_dir.glob("*.tmp"):
        t.unlink()
    frames = list_frames(frames_dir)
    existing = [(f, output_dir / f.name) for f in frames if (output_dir / f.name).exists()]
    with ThreadPoolExecutor(max_workers=8) as ex:
        ok = list(ex.map(lambda fo: is_valid_output(fo[1], out_size), existing))
    bad = {fo[0].name for fo, good in zip(existing, ok) if not good}
    for name in bad:
        (output_dir / name).unlink()
    if bad:
        print(f"Discarded {len(bad)} incomplete/corrupt output frame(s); will redo them")
    done_names = {fo[0].name for fo, good in zip(existing, ok) if good}
    pending = [f for f in frames if f.name not in done_names]
    return pending, len(done_names)


def process_frames_with_io(
    frames_dir: Path,
    output_dir: Path,
    model_name: str,
    compute_unit: str,
    fp16: bool,
    model_size: int,
    scale: int,
    tile_size: int,
    tile_overlap: int,
    model=None,
    out_key: str = None,
    paths: list[Path] | None = None,
    stop_event: threading.Event | None = None,
    done_offset: int = 0,
    total: int | None = None,
    collect_outputs: bool = False,
) -> list[np.ndarray]:
    """Pipelined: threaded read -> inference -> threaded save.

    paths: frames to process (default: all frames in frames_dir, numerically sorted).
    stop_event: when set, stops cleanly after draining in-flight saves.
    collect_outputs: keep every output array in memory and return them (benchmarks only;
        uses ~55 MB per 2880x1584 frame, so never enable for real jobs).
    """
    if model is None or out_key is None:
        model, out_key = load_coreml_model(model_name, model_size, compute_unit, fp16)

    output_dir.mkdir(exist_ok=True)
    if paths is None:
        paths = list_frames(frames_dir)
    n = len(paths)
    total = total if total is not None else n
    stop_event = stop_event or threading.Event()
    if n == 0:
        return []

    # Get frame dimensions from first file
    first_img = Image.open(paths[0]).convert("RGB")
    h, w = first_img.size[1], first_img.size[0]
    c = 3
    out_h, out_w = h * scale, w * scale
    single_tile = (h <= tile_size and w <= tile_size)

    # Precompute tile layout
    y_starts = compute_tile_starts(h, tile_size, tile_overlap)
    x_starts = compute_tile_starts(w, tile_size, tile_overlap)
    tile_specs = []
    for y0 in y_starts:
        for x0 in x_starts:
            tile_specs.append((y0, x0, min(y0 + tile_size, h), min(x0 + tile_size, w)))

    # Precompute blend weights
    blend_weights = []
    if not single_tile:
        for y0, x0, y1, x1 in tile_specs:
            th, tw = y1 - y0, x1 - x0
            blend_weights.append(_blend_weight(th, tw, y0, x0, y1, x1, h, w, scale, tile_overlap))

    # --- Read thread: decode PNGs and prepare tile inputs ---
    read_queue = Queue(maxsize=4)

    def put_or_stop(item):
        while not stop_event.is_set():
            try:
                read_queue.put(item, timeout=0.2)
                return True
            except Full:
                pass
        return False

    def read_worker():
        for fi, p in enumerate(paths):
            if stop_event.is_set():
                break
            img = Image.open(p).convert("RGB")
            rgb = np.array(img, dtype=np.float32) / 255.0
            tile_inputs = []
            if single_tile:
                chw, ph, pw, th, tw = _prepare_tile(rgb, 0, 0, h, w, model_size, PRE_PAD)
                tile_inputs.append((chw[None], ph, pw, th, tw, 0))
            else:
                for ti, (y0, x0, y1, x1) in enumerate(tile_specs):
                    chw, ph, pw, th, tw = _prepare_tile(rgb, y0, x0, y1, x1, model_size, PRE_PAD)
                    tile_inputs.append((chw[None], ph, pw, th, tw, ti))
            if not put_or_stop((fi, p.name, tile_inputs)):
                break
        put_or_stop(None)

    # --- Save pool: bounded so finished frames can't pile up in memory ---
    save_pool = ThreadPoolExecutor(max_workers=8)
    save_slots = threading.BoundedSemaphore(16)
    save_errors = []

    def on_saved(fut):
        save_slots.release()
        if fut.exception():
            save_errors.append(fut.exception())

    read_thread = Thread(target=read_worker, daemon=True)
    read_thread.start()

    outputs = [None] * n if collect_outputs else []
    # Pre-allocate input buffer (reused for every predict call)
    input_buf = np.empty((1, c, model_size, model_size), dtype=np.float32)
    t_start = time.time()
    processed = 0

    while not save_errors and not stop_event.is_set():
        try:
            item = read_queue.get(timeout=0.2)
        except Empty:
            if stop_event.is_set():
                break
            continue
        if item is None:
            break

        fi, filename, tile_inputs = item

        if single_tile:
            x, ph, pw, th, tw, ti = tile_inputs[0]
            input_buf[0] = x[0]
            result = model.predict({"input": input_buf})
            out_nchw = result[out_key][0]
            frame_out = _unpad_tile(out_nchw, ph, pw, scale, PRE_PAD).astype(np.float32)
        else:
            frame_out = np.zeros((out_h, out_w, c), dtype=np.float32)
            weight_map = np.zeros((out_h, out_w, 1), dtype=np.float32)
            for x, ph, pw, th, tw, ti in tile_inputs:
                input_buf[0] = x[0]
                result = model.predict({"input": input_buf})
                out_nchw = result[out_key][0]
                tile_out = _unpad_tile(out_nchw, ph, pw, scale, PRE_PAD)
                y0, x0 = tile_specs[ti][0], tile_specs[ti][1]
                bw = blend_weights[ti]
                oy0, ox0 = y0 * scale, x0 * scale
                frame_out[oy0:oy0 + th * scale, ox0:ox0 + tw * scale, :] += tile_out * bw
                weight_map[oy0:oy0 + th * scale, ox0:ox0 + tw * scale, :] += bw
            frame_out = np.clip(frame_out / np.maximum(weight_map, 1e-8), 0.0, 1.0).astype(np.float32)

        if collect_outputs:
            outputs[fi] = frame_out
        save_slots.acquire()
        save_pool.submit(_save_frame_png, str(output_dir / filename), frame_out).add_done_callback(on_saved)
        processed += 1
        elapsed = time.time() - t_start
        fps = processed / elapsed
        eta = (n - processed) / fps if fps > 0 else 0
        print(f"\rFrame {done_offset + processed}/{total}  {fps:.2f} fps  ETA {eta/3600:.1f}h   ",
              end="", flush=True)

    stop_event.set() if save_errors else None
    save_pool.shutdown(wait=True)  # drain in-flight saves
    read_thread.join(timeout=5)
    print()
    if save_errors:
        raise save_errors[0]
    return outputs


def _run(cmd, what):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{what} failed (exit {r.returncode}):\n{r.stderr[-2000:]}")
    return r


def _input_fingerprint(p: Path) -> dict:
    st = p.stat()
    return {"input": str(p.resolve()), "input_size": st.st_size, "input_mtime": int(st.st_mtime)}


def _write_manifest(path: Path, m: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Resumable video upscaling with pipelined I/O")
    parser.add_argument("input", nargs="?", help="Input video/GIF path (omit with --resume)")
    parser.add_argument("-o", "--output", help="Output video path (.mp4)")
    parser.add_argument("--model", default="x4plus", choices=list(MODEL_CONFIGS.keys()), help="Model name")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument("--work-dir", help="Persistent job dir (default: workspace/<input-stem>)")
    parser.add_argument("--resume", metavar="WORK_DIR", help="Resume the job in WORK_DIR using its manifest")
    parser.add_argument("--adopt", metavar="OLD_DIR",
                        help="Move frames/ and upscaled/ from an old job dir (e.g. a leftover esrgan_* temp dir) "
                             "into --work-dir, then continue it")
    parser.add_argument("--clean-work", action="store_true",
                        help="Delete the work dir after a successful encode (default: keep)")
    args = parser.parse_args()

    # ---- Resolve job settings: from the manifest (resume) or from the CLI (new job) ----
    if args.resume:
        work = Path(args.resume)
        mpath = work / "manifest.json"
        if not mpath.exists():
            sys.exit(f"No manifest.json in {work}")
        manifest = json.loads(mpath.read_text())
        input_path = Path(args.input or manifest["input"])
        output_path = Path(args.output or manifest["output"])
        args.model, args.tile_size, args.tile_overlap = (
            manifest["model"], manifest["tile_size"], manifest["tile_overlap"])
        if not input_path.exists():
            sys.exit(f"Input video not found: {input_path}")
        fp = _input_fingerprint(input_path)
        if (fp["input_size"], fp["input_mtime"]) != (manifest["input_size"], manifest["input_mtime"]):
            sys.exit("Input video changed since this job was created; refusing to resume.")
    else:
        if not args.input or not args.output:
            sys.exit("input and -o/--output are required (or use --resume WORK_DIR)")
        input_path, output_path = Path(args.input), Path(args.output)
        work = Path(args.work_dir) if args.work_dir else Path("workspace") / input_path.stem
        manifest = None

    frames_dir, upscaled_dir = work / "frames", work / "upscaled"
    work.mkdir(parents=True, exist_ok=True)

    if args.adopt:
        old = Path(args.adopt)
        for sub in ("frames", "upscaled"):
            if (work / sub).exists() and any((work / sub).iterdir()):
                sys.exit(f"{work / sub} is not empty; refusing to adopt over it")
            if (work / sub).exists():
                (work / sub).rmdir()
            os.rename(old / sub, work / sub)  # same-volume move; nothing is deleted
        print(f"Adopted {old} -> {work}")

    probe = _run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(input_path)],
                 "ffprobe")
    streams = json.loads(probe.stdout)["streams"]
    video_stream = next(s for s in streams if s["codec_type"] == "video")
    fps = video_stream["r_frame_rate"]
    w, h = int(video_stream["width"]), int(video_stream["height"])

    cfg = MODEL_CONFIGS[args.model]
    scale = cfg.get("scale", cfg.get("upscale", 4))
    model_size = args.tile_size + PRE_PAD * 2
    out_w, out_h = w * scale, h * scale

    if manifest is None:
        mpath = work / "manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text())
            if (manifest["model"], manifest["tile_size"], manifest["tile_overlap"]) != (
                    args.model, args.tile_size, args.tile_overlap) or \
                    manifest["input_size"] != input_path.stat().st_size:
                sys.exit(f"{work} holds a different job; pick another --work-dir or use --resume.")
        else:
            manifest = {**_input_fingerprint(input_path), "output": str(output_path.resolve()),
                        "model": args.model, "scale": scale, "tile_size": args.tile_size,
                        "tile_overlap": args.tile_overlap, "fps": fps, "width": w, "height": h,
                        "n_frames": None, "extracted": False}
            if args.adopt:  # adopted frames were fully extracted by the old run
                manifest["extracted"] = True
                manifest["n_frames"] = len(list_frames(frames_dir))
            _write_manifest(mpath, manifest)
    mpath = work / "manifest.json"

    # ---- Extract frames (only once; a partial extraction is redone) ----
    if not manifest["extracted"]:
        shutil_rm = __import__("shutil").rmtree
        shutil_rm(frames_dir, ignore_errors=True)
        part = work / "frames.partial"
        shutil_rm(part, ignore_errors=True)
        part.mkdir()
        print(f"Extracting frames from {input_path} ({w}x{h}, {fps} fps)...")
        _run(["ffmpeg", "-y", "-i", str(input_path), str(part / "frame_%04d.png")], "ffmpeg extract")
        os.rename(part, frames_dir)
        manifest["extracted"] = True
        manifest["n_frames"] = len(list_frames(frames_dir))
        _write_manifest(mpath, manifest)
    upscaled_dir.mkdir(exist_ok=True)
    n_frames = manifest["n_frames"]

    # ---- Work out what is left ----
    pending, done = find_pending(frames_dir, upscaled_dir, (out_w, out_h))
    print(f"Frames: {done}/{n_frames} done, {len(pending)} pending")

    stop_event = threading.Event()

    def on_signal(signum, _frame):
        if stop_event.is_set():
            sys.exit(130)  # second Ctrl+C: hard exit (atomic saves keep outputs consistent)
        print("\nInterrupt received: finishing in-flight frames, then stopping (Ctrl+C again to force)...")
        stop_event.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    if pending:
        print(f"Upscaling with {args.model} (tile={args.tile_size}, scale={scale}x)...")
        t0 = time.time()
        process_frames_with_io(
            frames_dir, upscaled_dir,
            model_name=args.model, compute_unit="CPU_AND_GPU", fp16=True,
            model_size=model_size, scale=scale,
            tile_size=args.tile_size, tile_overlap=args.tile_overlap,
            paths=pending, stop_event=stop_event, done_offset=done, total=n_frames,
        )
        elapsed = time.time() - t0
        pending, done = find_pending(frames_dir, upscaled_dir, (out_w, out_h))
        if pending:
            print(f"Interrupted. Completed: {done} / {n_frames} frames ({100 * done / n_frames:.2f}%)")
            print(f"Progress saved. Resume with:\n  uv run python video_upscale.py --resume {work}")
            sys.exit(130)
        print(f"Upscaled in {elapsed:.1f}s")

    # ---- Reassemble video (video from upscaled frames, audio from the original, if any) ----
    print("Encoding output video...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-framerate", fps,
        "-i", str(upscaled_dir / "frame_%04d.png"), "-i", str(input_path),
        "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(output_path),
    ], "ffmpeg encode")
    if not output_path.exists() or output_path.stat().st_size == 0:
        sys.exit(f"Encode produced no output; work dir kept at {work}")

    if args.clean_work:
        __import__("shutil").rmtree(work)
    print(f"Done: {w}x{h} -> {out_w}x{out_h}, saved to {output_path}")
    if not args.clean_work:
        print(f"Work dir kept at {work} (re-run with --clean-work or delete it to free disk space)")


if __name__ == "__main__":
    main()
