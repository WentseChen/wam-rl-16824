"""Builds labelled rollout videos from record-mode output (train.py --mode record).

  python compose_videos.py <out_dir> <record_dir> [<record_dir> ...]

For every recorded test scene (task, seed) it writes grids/<task>_s<seed>.mp4: one panel per method, the same scene and
initial noise, each panel frozen with a green (success) or red (failure) border when its episode ends. It also writes a
labelled copy of every episode to single/<method>/<task>_s<seed>.mp4, and index.json with every outcome.
Needs numpy, opencv-python-headless, imageio, imageio-ffmpeg."""
import json, os, sys, textwrap
import cv2, imageio.v2 as iio, numpy as np

TRAIN = {"handover_mic", "stack_blocks_three"}
ORDER = ["BC", "GRPO, action head", "FPO, action head", "ReinFlow, action head", "Video SFT", "Video SFT + RL"]
GREEN, RED, WHITE, DARK = (40, 170, 60), (210, 50, 40), (255, 255, 255), (30, 30, 30)
FPS, HOLD = 10, 20  # 2 s on the final frame


def read(path):
    r = iio.get_reader(path); f = [x for x in r]; r.close(); return f


def text(img, s, xy, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def panel(frame, label, done, ok, w, h):
    """frame: HxWx3 camera composite; adds a label bar; on the final frames a coloured border and the result."""
    bar = 26
    out = np.full((h + bar, w, 3), DARK, np.uint8)
    out[bar:] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC)
    text(out, label, (6, 18))
    if done:
        c = GREEN if ok else RED
        cv2.rectangle(out, (0, bar), (w - 1, h + bar - 1), c, 6)
        s = "SUCCESS" if ok else "FAILURE (time limit)"
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y = bar + h - 16 - th  # bottom (wrist cameras), so the head camera's final scene stays visible
        cv2.rectangle(out, (w // 2 - tw // 2 - 8, y - 4), (w // 2 + tw // 2 + 8, y + th + 4), c, -1)
        text(out, s, (w // 2 - tw // 2, y + th), 0.8, WHITE, 2)
    return out


def header(width, task, seed, instr):
    kind = "training task" if task in TRAIN else "test task (not used in RL)"
    title = [f"{task}  |  {kind}  |  seed {seed}"] if width >= 700 else [task, f"{kind}  |  seed {seed}"]
    lines = textwrap.wrap(f'Instruction: "{instr}"', width=int(width / 8.5))[:4 if width < 700 else 2]
    top = 10 + 24 * len(title)
    hdr = np.full((top + 22 * len(lines), width, 3), DARK, np.uint8)
    for k, t in enumerate(title): text(hdr, t, (10, 24 + 24 * k), 0.7 if k == 0 else 0.47, WHITE, 2 if k == 0 else 1)
    for k, l in enumerate(lines): text(hdr, l, (10, top + 16 + 22 * k), 0.5)
    return hdr


def writer(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return iio.get_writer(path, fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                          ffmpeg_params=["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])


def even(img):  # yuv420p needs even sizes
    return img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    eps = {}  # (task, seed) -> {label: dict(path, ok, instr)}
    for d in dirs:
        for key, m in json.load(open(os.path.join(d, "manifest.json"))).items():
            for i, s in enumerate(m["seeds"]):
                eps.setdefault((m["task"], s), {})[m["label"]] = dict(
                    path=os.path.join(d, m["dir"], f"{m['task']}_s{s}.mp4"), ok=m["success"][i], instr=m["instruction"][i],
                    batch=m["batch"], dir=m["dir"])
    index = []
    for (task, seed), by in sorted(eps.items()):
        labels = [l for l in ORDER if l in by] + sorted(set(by) - set(ORDER))
        vids = {l: read(by[l]["path"]) for l in labels}
        h, w = vids[labels[0]][0].shape[:2]
        n = max(len(v) for v in vids.values()) + HOLD
        cols = 3 if len(labels) > 4 else len(labels)
        rows = -(-len(labels) // cols)
        # labelled single episodes
        for l in labels:
            sw = writer(os.path.join(out, "single", by[l]["dir"], f"{task}_s{seed}.mp4"))
            hd = header(w, task, seed, by[l]["instr"])
            v = vids[l]
            for k in range(len(v) + HOLD):
                sw.append_data(even(np.vstack([hd, panel(v[min(k, len(v) - 1)], l, k >= len(v) - 1, by[l]["ok"], w, h)])))
            sw.close()
        gw = writer(os.path.join(out, "grids", f"{task}_s{seed}.mp4"))
        hd = header(cols * w, task, seed, by[labels[0]]["instr"])
        blank = np.full((h + 26, w, 3), DARK, np.uint8)
        for k in range(n):
            ps = [panel(vids[l][min(k, len(vids[l]) - 1)], l, k >= len(vids[l]) - 1, by[l]["ok"], w, h) for l in labels]
            ps += [blank] * (rows * cols - len(ps))
            grid = np.vstack([np.hstack(ps[r * cols:(r + 1) * cols]) for r in range(rows)])
            gw.append_data(even(np.vstack([hd, grid])))
        gw.close()
        index.append(dict(task=task, seed=seed, train_task=task in TRAIN, instruction=by[labels[0]]["instr"],
                          success={l: by[l]["ok"] for l in labels}, frames={l: len(vids[l]) for l in labels},
                          grid=f"grids/{task}_s{seed}.mp4"))
        print(task, seed, " ".join(f"{l}:{'S' if by[l]['ok'] else 'F'}" for l in labels), flush=True)
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
