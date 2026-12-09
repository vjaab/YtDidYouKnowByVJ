---
name: reanimate
description: Clone any reference motion graphic (MP4, GIF, or screen recording) into a reusable Hyperframes (HTML/CSS/GSAP) or Remotion (React/SVG) scene inside shorts_studio/ with FFmpeg keyframe extraction and frame-by-frame visual verification.
---

# Reanimate — Motion-Graphic Cloning Workflow

Adapted from `kunguma-vishnu/reanimate` for this repository's `shorts_studio/` (Hyperframes + Remotion) pipeline.

> **When to use:** Interactive design-time workflow when the user provides a reference MP4, GIF, or screen recording of a motion graphic they want turned into a reusable template for Shorts (9:16) or Longform (16:9). Do **not** run in automated daily GitHub Actions CI.

## Step 1 — Extract Reference Keyframes
Use FFmpeg to extract 6–8 evenly spaced frames + probe duration/resolution:
```bash
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,duration -of default=noprint_wrappers=1 <reference_video>
mkdir -p /tmp/reanimate_ref
ffmpeg -y -i <reference_video> -vf "fps=2,scale=540:-1" /tmp/reanimate_ref/frame_%03d.png
```

## Step 2 — Deconstruct the Animation
Inspect the extracted frames with `read_file` and document:
1. **Palette & Backdrop**: Background hex, accent colors, grid/glow/noise texture.
2. **Typography**: Font weight, case, stroke/shadow, line height, safe-zone placement.
3. **Motion Choreography**: Entrance easing (spring/overshoot/slide/scale), hold beats, secondary ambient motion, and exit transition.
4. **Vector / UI Elements**: Cards, progress bars, SVG paths (`strokeDashoffset`), badges, or charts.

## Step 3 — Reconstruct in `shorts_studio/`
Choose the best target based on where the graphic will be used:
- **Overlay (Hook / Timed Card / CTA Endcard)** → Add/edit HTML+CSS+GSAP template in `shorts_studio/scripts/build_hyperframes_overlays.mjs`.
- **Full-Scene Background Template** → Add a CPU-fast pure SVG/CSS React component in `shorts_studio/src/components/AnimationSkillScenes.tsx` (avoid heavy CSS `blur()` or WebGL so GitHub Actions SwiftShader renders fast), register the `MotionTemplate` in `shorts_studio/src/types.ts` and `MotionSceneBackground.tsx`, and wire keyword/rotation selection in `shorts_video_composer.py`.

## Step 4 — Frame-by-Frame Visual Verification
1. Verify TypeScript: `cd shorts_studio && npx tsc --noEmit`.
2. Render a short test preview or still frames from `shorts_studio/`.
3. Extract matching timestamps from the rendered output via FFmpeg into `/tmp/reanimate_out/` and inspect side-by-side against `/tmp/reanimate_ref/` with `read_file`.
4. Iterate on spacing, timing, or contrast until the clone matches the reference cleanly, then clean up `/tmp/reanimate_*`.
