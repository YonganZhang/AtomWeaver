#!/usr/bin/env python3
"""Build crisp 1920x1080 H.264 L5 scientific explainer video for AtomWeaver (<15 MB)."""

from __future__ import annotations

import asyncio
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("_outputs/open_release/AtomWeaver").resolve()
ASSETS = ROOT / "docs/assets"
OUT_MP4 = ASSETS / "atomweaver_explainer_1080p.mp4"
OUT_POSTER = ASSETS / "video_poster.jpg"
OUT_POSTER_PLAY = ASSETS / "video_poster_play.png"

W, H = 1920, 1080
FPS = 30
VOICE = "en-US-GuyNeural"
RATE = "+5%"

# Warm editorial palette matching Cleanroom V9 figures
BG = (252, 251, 247)       # #FCFBF7 warm paper
CARD = (255, 255, 255)
INK = (26, 32, 44)         # #1A202C
MUTED = (90, 101, 119)     # #5A6577
ROSE = (184, 82, 90)       # #B8525A
SLATE = (88, 130, 166)     # #5882A6
BORDER = (226, 232, 240)
SUB_BG = (20, 25, 34, 215)

SCENES = [
    {
        "id": "s01",
        "tag": "ATOMWEAVER  |  NATURE MACHINE INTELLIGENCE",
        "title": "One Physics-Guided Model. Zero Negative Transfer.",
        "subtitle": "Turning dormant electron micrographs into verified atomic laws",
        "narration": (
            "Atomic-resolution electron microscopy lets us watch single atoms move in real time, "
            "yet today's vision models remain fragmented across instruments while public archives strip away native physical scales. "
            "Meet AtomWeaver: a physics-guided foundation model paradigm that unifies cross-modal perception, "
            "data recovery, structural knowledge synthesis, and atomic transport law discovery."
        ),
        "mode": "hero",
    },
    {
        "id": "s02",
        "tag": "01  |  PHYSICS-GUIDED FOUNDATION MODEL",
        "title": "91.4% Non-Inferiority Across 93 Equal-Budget Benchmarks",
        "subtitle": "12-D scattering-physics routing eliminates negative transfer across 6 modalities & 6 paradigms",
        "narration": (
            "AtomWeaver pairs a provenance-isolated self-supervised visual encoder with a zero-parameter twelve-dimensional scattering-physics sensor "
            "and a parallel four-expert mixture-of-experts block. "
            "Evaluated across ninety-three equal-budget cross-instrument benchmarks, "
            "AtomWeaver matches or outperforms specialist baselines on ninety-one point four percent of tasks, "
            "reaching one hundred percent leadership in four-D STEM, EELS, atomic localization, and physical regression."
        ),
        "mode": "figure_split",
        "img": "fig1.png",
        "kpis": [
            ("91.4%", "Win / Non-Inferiority across 93 benchmarks"),
            ("100%", "Leadership in 4D-STEM, EELS, Loc & Reg"),
            ("4 Experts", "Null · Local · Meso Low-Pass · Polar FFT"),
        ],
    },
    {
        "id": "s03",
        "tag": "02  |  DATA RECOVERY & OPENEM BENCHMARK",
        "title": "Auditing Dormant Microscopy Archives at Scale",
        "subtitle": "Cryptographic provenance firewall, drift purification (-86.7% spurious noise), and OpenEM v1.2",
        "narration": (
            "Systematic auditing across two hundred seventy-three published microscopy studies reveals a striking hidden bottleneck: "
            "only about five percent of public archives retain intact native detector pixel headers. "
            "By enforcing cryptographic provenance isolation, native-header calibration, and thermal-drift purification that removes eighty-six point seven percent of spurious step noise, "
            "we release AtomWeaver-OpenEM as a calibrated, leak-free open benchmark."
        ),
        "mode": "figure_split",
        "img": "fig2.png",
        "kpis": [
            ("273", "Publisher-verified microscopy studies"),
            ("0 Overlap", "SHA-256 pretrain-to-eval firewall"),
            ("-86.7%", "Spurious thermal-drift step noise removed"),
        ],
    },
    {
        "id": "s04",
        "tag": "03  |  CROSS-DIMENSIONAL KNOWLEDGE RECOVERY",
        "title": "From Qualitative Micrographs to a 0D-to-3D Physical Atlas",
        "subtitle": "Monotonic strain convergence (14.8% → 1.1%) and 63.7% ferroelectric MPB polarization drop",
        "narration": (
            "Placing dormant static micrographs from zero-dimensional single atoms through three-dimensional nanocrystals onto one parameter-free physical ruler "
            "transforms qualitative images into quantitative structural atlases. "
            "Across twenty-four native detector channels, unconstrained local lattice distortion converges monotonically from fourteen point eight percent in zero-D dopants "
            "down to one point one percent in three-D nanocrystals, while mapping a sixty-three point seven percent ferroelectric polarization collapse across the morphotropic boundary."
        ),
        "mode": "figure_split",
        "img": "fig3.png",
        "kpis": [
            ("14.8% → 1.1%", "Local strain dispersion (0D → 3D)"),
            ("63.7%", "Ferroelectric MPB polarization drop"),
            ("24 Channels", "Native-header physical metrology"),
        ],
    },
    {
        "id": "s05",
        "tag": "04  |  ATOMIC TRANSPORT LAW RECOVERY",
        "title": "Chemical Escape Barriers & the Metadata Bottleneck",
        "subtitle": "4.5× single-atom residence advantage, reversible flux balance, and archiving standards",
        "narration": (
            "Extending quantitative recovery to calibrated operando movies uncovers deep local chemical escape barriers "
            "that confer a four point five fold intrinsic residence advantage to isolated single atoms over dimers while obeying reversible flux balance. "
            "Crucially, contrasting our model's strong generalization against public video metadata loss proves that stripped detector headers and frame clocks, "
            "not visual model capacity, represent the primary bottleneck to autonomous materials discovery."
        ),
        "mode": "dual_fig",
        "img1": "fig4.png",
        "img2": "fig5.png",
    },
    {
        "id": "s06",
        "tag": "OPEN SCIENCE  |  REPRODUCIBLE TODAY",
        "title": "Code, Frozen Weights, One-Click Colab & OpenEM v1.2",
        "subtitle": "github.com/YonganZhang/AtomWeaver  ·  yonganzhang.github.io/AtomWeaver",
        "narration": (
            "All source code, frozen V5-Ultra weights on Hugging Face, the one-click Google Colab inference notebook, "
            "and the AtomWeaver-OpenEM benchmark are openly released today. "
            "Explore the interactive portal to test zero-shot inference on your own electron micrographs."
        ),
        "mode": "cta",
    },
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if draw.textlength(test, font=font) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def paste_fit(canvas: Image.Image, img: Image.Image, box: tuple[int, int, int, int], pad: int = 12, radius: int = 14):
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=CARD, outline=BORDER, width=2)
    bw, bh = (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad
    iw, ih = img.size
    scale = min(bw / iw, bh / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = img.resize((nw, nh), Image.LANCZOS)
    px = x0 + pad + (bw - nw) // 2
    py = y0 + pad + (bh - nh) // 2
    canvas.paste(resized, (px, py))


def render_base_slide(scene: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)

    # Top accent hairline
    draw.rectangle([0, 0, W, 6], fill=ROSE)
    draw.rectangle([W // 2, 0, W, 6], fill=SLATE)

    f_tag = load_font(20, bold=True)
    f_title = load_font(44, bold=True)
    f_sub = load_font(24, bold=False)
    f_kpi_v = load_font(42, bold=True)
    f_kpi_l = load_font(20, bold=False)

    # Header
    draw.text((80, 42), scene["tag"], fill=ROSE, font=f_tag)
    draw.text((80, 76), scene["title"], fill=INK, font=f_title)
    draw.text((80, 134), scene["subtitle"], fill=MUTED, font=f_sub)
    draw.line([(80, 176), (W - 80, 176)], fill=BORDER, width=2)

    mode = scene["mode"]
    if mode == "hero":
        # 4 real frozen-weight paradigm pairs in a sleek 2x2 showcase grid
        pairs = [
            ("HRTEM Denoising (18.2 → 31.9 dB)", "demo_hrtem_denoise_in.png", "demo_hrtem_denoise_out.png"),
            ("4D-STEM PACBED (17.4 → 27.0 dB)", "demo_pacbed_restore_in.png", "demo_pacbed_restore_out.png"),
            ("3-Class Catalyst Seg (mIoU 0.80)", "demo_catalyst_seg_in.png", "demo_catalyst_seg_out.png"),
            ("Atomic Localization (91 Columns)", "demo_atomic_loc_in.png", "demo_atomic_loc_out.png"),
        ]
        f_cap = load_font(22, bold=True)
        for idx, (cap, p_in, p_out) in enumerate(pairs):
            r, c = divmod(idx, 2)
            bx0 = 80 + c * 890
            by0 = 205 + r * 365
            bx1 = bx0 + 850
            by1 = by0 + 340
            draw.rounded_rectangle([bx0, by0, bx1, by1], radius=16, fill=CARD, outline=BORDER, width=2)
            draw.text((bx0 + 24, by0 + 16), cap, fill=INK, font=f_cap)
            im_in = Image.open(ASSETS / p_in).convert("RGB").resize((265, 265), Image.LANCZOS)
            im_out = Image.open(ASSETS / p_out).convert("RGB").resize((265, 265), Image.LANCZOS)
            im.paste(im_in, (bx0 + 48, by0 + 56))
            im.paste(im_out, (bx0 + 530, by0 + 56))
            # Arrow
            draw.text((bx0 + 392, by0 + 165), "→", fill=ROSE, font=load_font(48, bold=True))
            draw.text((bx0 + 140, by0 + 322), "", fill=MUTED, font=f_kpi_l)

    elif mode == "figure_split":
        # Left KPI cards, Right crisp figure
        for i, (val, lab) in enumerate(scene["kpis"]):
            cy0 = 215 + i * 235
            draw.rounded_rectangle([80, cy0, 620, cy0 + 205], radius=18, fill=CARD, outline=BORDER, width=2)
            accent = ROSE if i % 2 == 0 else SLATE
            draw.rectangle([80, cy0 + 24, 90, cy0 + 181], fill=accent)
            draw.text((120, cy0 + 36), val, fill=accent, font=f_kpi_v)
            lines = wrap_text(draw, lab, load_font(24, bold=False), 465)
            for li, ln in enumerate(lines):
                draw.text((120, cy0 + 105 + li * 34), ln, fill=INK, font=load_font(24, bold=False))
        fig = Image.open(ASSETS / scene["img"]).convert("RGB")
        paste_fit(im, fig, (660, 205, W - 80, 935), pad=16, radius=18)

    elif mode == "dual_fig":
        f1 = Image.open(ASSETS / scene["img1"]).convert("RGB")
        f2 = Image.open(ASSETS / scene["img2"]).convert("RGB")
        paste_fit(im, f1, (80, 205, 940, 935), pad=14, radius=18)
        paste_fit(im, f2, (980, 205, W - 80, 935), pad=14, radius=18)

    elif mode == "cta":
        cards = [
            ("GitHub Code & Colab", "github.com/YonganZhang/AtomWeaver", "Pure-PyTorch V5-Ultra model + 1-click Google Colab zero-shot inference notebook.", ROSE),
            ("Hugging Face Weights", "huggingface.co/ZhangYA9989/AtomWeaver-V5-Ultra", "Pretrained SSL encoder + 4 frozen task checkpoints (BM180, BM070, BM204, BM007).", SLATE),
            ("OpenEM v1.2 Benchmark", "huggingface.co/datasets/ZhangYA9989/AtomWeaver-OpenEM", "93 equal-budget benchmarks, cryptographic firewall, 24-ch atlas & 273 verified studies.", ROSE),
            ("Interactive Project Portal", "yonganzhang.github.io/AtomWeaver/", "Live before/after swipe inspector, MoE routing telemetry & full manuscript suite.", SLATE),
        ]
        for idx, (head, url, desc, acc) in enumerate(cards):
            r, c = divmod(idx, 2)
            x0 = 80 + c * 890
            y0 = 230 + r * 320
            x1 = x0 + 850
            y1 = y0 + 280
            draw.rounded_rectangle([x0, y0, x1, y1], radius=20, fill=CARD, outline=BORDER, width=2)
            draw.rectangle([x0, y0, x1, y0 + 10], fill=acc)
            draw.text((x0 + 36, y0 + 38), head, fill=INK, font=load_font(34, bold=True))
            draw.text((x0 + 36, y0 + 96), url, fill=acc, font=load_font(23, bold=True))
            for li, ln in enumerate(wrap_text(draw, desc, load_font(23, bold=False), 770)):
                draw.text((x0 + 36, y0 + 150 + li * 34), ln, fill=MUTED, font=load_font(23, bold=False))

    return im


def draw_subtitle(frame: Image.Image, text: str) -> Image.Image:
    out = frame.convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(26, bold=False)
    lines = wrap_text(draw, text, font, W - 240)[:2]
    lh = 36
    box_h = 26 + lh * len(lines)
    y0 = H - box_h - 24
    draw.rounded_rectangle([100, y0, W - 100, H - 24], radius=14, fill=SUB_BG)
    for i, ln in enumerate(lines):
        tw = draw.textlength(ln, font=font)
        draw.text(((W - tw) / 2, y0 + 13 + i * lh), ln, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(out, overlay).convert("RGB")


def split_caption_chunks(text: str, total_dur: float) -> list[tuple[float, float, str]]:
    parts = [p.strip() for p in text.replace(";", ".").split(".") if p.strip()]
    weights = [max(1, len(p)) for p in parts]
    s_w = sum(weights)
    chunks, t = [], 0.0
    for p, wt in zip(parts, weights):
        d = total_dur * (wt / s_w)
        chunks.append((t, t + d, p + "."))
        t += d
    return chunks


def make_ambient_pad(duration_sec: float, sr: int = 24000, out_wav: Path = None) -> Path:
    n = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    # Warm gentle Cmaj9 ambient harmonic pad at very low level
    freqs = [130.81, 196.00, 246.94, 293.66, 329.63]
    sig = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        lfo = 0.65 + 0.35 * np.sin(2.0 * math.pi * (0.07 + 0.02 * i) * t + i)
        sig += (0.20 / len(freqs)) * lfo * np.sin(2.0 * math.pi * f * t)
    # Smooth fade in/out
    fade = min(int(2.0 * sr), n // 4)
    sig[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    sig[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    pcm = np.clip(sig * 32767.0 * 0.16, -32767, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


async def synthesize_all(work_dir: Path) -> list[tuple[dict, Path, float]]:
    out = []
    for sc in SCENES:
        mp3 = work_dir / f"{sc['id']}.mp3"
        comm = edge_tts.Communicate(sc["narration"], voice=VOICE, rate=RATE)
        await comm.save(str(mp3))
        dur = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp3)],
                text=True,
            ).strip()
        )
        out.append((sc, mp3, dur))
        print(f"Synthesized {sc['id']}: {dur:.2f}s")
    return out


def make_play_poster(base_img: Image.Image) -> None:
    base_img.save(OUT_POSTER, quality=92)
    poster = base_img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # Subtle center vignette + frosted play circle
    cx, cy, r = W // 2, H // 2 + 20, 74
    d.ellipse([cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6], fill=(20, 25, 34, 90))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 232), outline=(184, 82, 90, 255), width=5)
    tri = [(cx - 22, cy - 30), (cx - 22, cy + 30), (cx + 34, cy)]
    d.polygon(tri, fill=(184, 82, 90, 255))
    Image.alpha_composite(poster, ov).convert("RGB").save(OUT_POSTER_PLAY, optimize=True)


def main():
    with tempfile.TemporaryDirectory(prefix="aw_video_") as td:
        work = Path(td)
        items = asyncio.run(synthesize_all(work))

        # Concatenate voiceover with 0.45s clean pauses between scenes
        seg_mp4s = []
        total_dur = 0.0
        for idx, (sc, mp3, dur) in enumerate(items):
            pad_dur = dur + 0.55
            total_dur += pad_dur
            slide = render_base_slide(sc)
            if idx == 0:
                make_play_poster(slide)

            chunks = split_caption_chunks(sc["narration"], dur)
            # Render 1 frame per subtitle chunk with subtle Ken Burns zoompan via ffmpeg
            chunk_mp4s = []
            for ci, (t0, t1, ctext) in enumerate(chunks):
                cdur = (t1 - t0) + (0.55 if ci == len(chunks) - 1 else 0.0)
                img_path = work / f"{sc['id']}_c{ci}.png"
                draw_subtitle(slide, ctext).save(img_path)
                cmp4 = work / f"{sc['id']}_c{ci}.mp4"
                n_frames = max(1, int(round(cdur * FPS)))
                # Subtle 1.0 -> 1.022 smooth zoom
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-loop", "1", "-i", str(img_path),
                        "-vf", f"scale=1920:1080,zoompan=z='1+0.00018*on':d={n_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps={FPS},format=yuv420p",
                        "-t", f"{cdur:.3f}",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-an",
                        str(cmp4),
                    ],
                    check=True,
                )
                chunk_mp4s.append(cmp4)

            clist = work / f"{sc['id']}_chunks.txt"
            clist.write_text("\n".join(f"file '{p}'" for p in chunk_mp4s) + "\n")
            sc_vid = work / f"{sc['id']}_vid.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(clist), "-c", "copy", str(sc_vid)], check=True)

            # Pad audio to match exact video length
            sc_mux = work / f"{sc['id']}_mux.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(sc_vid), "-i", str(mp3),
                    "-filter_complex", f"[1:a]apad=pad_dur=0.60[a]",
                    "-map", "0:v", "-map", "[a]",
                    "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                    "-shortest", str(sc_mux),
                ],
                check=True,
            )
            seg_mp4s.append(sc_mux)

        flist = work / "all_scenes.txt"
        flist.write_text("\n".join(f"file '{p}'" for p in seg_mp4s) + "\n")
        raw_concat = work / "raw_concat.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(flist), "-c", "copy", str(raw_concat)], check=True)

        # Mix subtle ambient background pad beneath narration
        actual_dur = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(raw_concat)],
                text=True,
            ).strip()
        )
        bgm_wav = make_ambient_pad(actual_dur + 1.0, out_wav=work / "bgm.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(raw_concat), "-i", str(bgm_wav),
                "-filter_complex", "[0:a]volume=1.0[v];[1:a]volume=0.22[b];[v][b]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
                "-movflags", "+faststart",
                str(OUT_MP4),
            ],
            check=True,
        )
        sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"[VIDEO PASS] {OUT_MP4}: {actual_dur:.1f}s, {sz_mb:.2f} MB")


if __name__ == "__main__":
    main()
