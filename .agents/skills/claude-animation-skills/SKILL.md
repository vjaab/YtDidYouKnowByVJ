---
name: claude-animation-skills
description: Visual and motion-graphics style presets (minimalistic-graphics, breakdown, map-route, live-graph, stick-figure, kurzgesagt, dan-koe) implemented as CPU-fast Remotion SVG/CSS scenes for 9:16 Shorts and 16:9 Longform videos and thumbnails.
---

# Claude Animation Skills (Remotion + Hyperframes Integration)

Adapted from `artemnovitckii/claude-animation-skills` for deterministic, zero-WebGL CPU-fast rendering inside `shorts_studio/` (GitHub Actions CI compatible).

## Available Motion Scene Templates (`shorts_studio/src/components/AnimationSkillScenes.tsx`)
- `minimalistic_graphics` (`/minimalistic-graphics`, `/dan-koe`): Pure `#050505` dark background with self-drawing white line-art curves, concentric rings, and compounding step dots.
- `exploded_breakdown` (`/breakdown`): Isometric layered exploded-view hardware/architecture diagram with animated dashed leader lines and labels.
- `map_route` (`/map-route`): Dark stylized city/global grid with self-drawing glowing route path, animated origin/destination pin drops, and live ETA countdown.
- `live_graph` (`/graph`): Smooth animated Bezier line chart with tracking dot and live-counting metric header.
- `stick_figure` (`/stick-figure`, `/zach-d-films`): Vector stick-figure explainer reacting to a kinetic tech/idea node with pulsing impact rings.
- `kurzgesagt` (`/kurzgesagt`): Bold flat-vector cosmic/layered geometric illustration with orbiting satellites and high-contrast rings.

## Thumbnail Aesthetic (`shorts_studio/src/ThumbnailStudio.tsx`)
- `dan_koe_minimal`: Pure `#050505` dark backdrop with white line-art compounding arc, concentric focus rings, crisp white typography, and rim-lit avatar cutout.

## Automatic Routing
`assign_hyperframes_remotion_visuals()` in `shorts_video_composer.py` automatically selects these templates based on chunk keywords (hardware/architecture, global/country routes, benchmarks/graphs, habits/compounding, "what if" human explainers, scale/science) while preventing back-to-back template repeats.
