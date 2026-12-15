from google import genai
from google.genai import types
import json
import os
import hashlib
from datetime import datetime
import time
import random
from config import (
    GEMINI_API_KEY, LOGS_DIR,
    GEMINI_PRO_MODEL, GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL,
    GEMINI_RPM_SLEEP
)
from topic_tracker import load_tracker, check_story_uniqueness, check_cooldowns
from ecosystem_logic import (
    get_slot_info,
    get_category_prompt_enhancement,
    get_series_for_category,
    get_series_info,
    get_narrative_format,
    get_narrative_format_enhancement,
)
from hook_analytics import (
    get_hook_analytics,
    record_hook_performance,
    select_hook_patterns_for_category,
    update_hook_variant_views,
    get_top_hooks_for_category,
    HOOK_PATTERNS
)

# ── YPP COMPLIANCE: Editorial Perspective Rotation ──
# Each video gets a unique editorial "lens" to break mass-produced template patterns
# and demonstrate authentic human editorial judgment (not just AI template filling)
EDITORIAL_PERSPECTIVES = [
    {
        "name": "Skeptical Engineer",
        "angle": "Question the hype. What's the catch? What breaks at scale? What's the hidden cost?",
        "tone_markers": ["but here's the thing", "the reality is", "don't get me wrong", "actually", "in practice"]
    },
    {
        "name": "Builder's Lens",
        "angle": "How would I ship this? What's the actual implementation path? Where's the technical debt?",
        "tone_markers": ["to build this", "the stack would be", "implementation detail", "in production", "shipping this means"]
    },
    {
        "name": "Privacy Advocate",
        "angle": "What data leaves your device? Who owns the model weights? What's the surveillance surface?",
        "tone_markers": ["your data", "on-device", "local-first", "leaves your machine", "who sees this"]
    },
    {
        "name": "Career Strategist",
        "angle": "What skill does this obsolete? What new role does it create? How do you stay ahead?",
        "tone_markers": ["your job", "skill gap", "career move", "market value", "hireable", "irrelevant"]
    },
    {
        "name": "Cost Optimizer",
        "angle": "What's the real dollar cost? Free tier limits? API bills at scale? Cheaper alternatives?",
        "tone_markers": ["costs per", "free tier", "bill shock", "cheaper alternative", "roi", "budget"]
    },
    {
        "name": "Open Source Purist",
        "angle": "Can you self-host? Is it MIT/Apache? Vendor lock-in risk? Community vs corporate control?",
        "tone_markers": ["self-host", "vendor lock", "license", "fork it", "community edition", "upstream"]
    },
    {
        "name": "UX Realist",
        "angle": "Does this actually save clicks? Cognitive load? Accessibility? Mobile experience?",
        "tone_markers": ["friction", "cognitive load", "tap count", "on mobile", "accessibility", "workflow"]
    },
    {
        "name": "Security Auditor",
        "angle": "Attack surface? Prompt injection? Data exfiltration? Supply chain risk? RCE vectors?",
        "tone_markers": ["attack surface", "injection", "exfil", "supply chain", "pwn", "sanitize"]
    }
]

def _get_editorial_perspective(headline):
    """Deterministically assign an editorial perspective based on headline hash."""
    seed = int(hashlib.md5(headline.encode('utf-8')).hexdigest(), 16)
    return EDITORIAL_PERSPECTIVES[seed % len(EDITORIAL_PERSPECTIVES)]


SHORTS_CREATOR_SKILL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".agents",
    "skills",
    "english-edutainment-shorts-creator",
    "SKILL.md",
)


SHORTS_STORYTELLING_FLOWS = [
    {
        "id": "three_reasons",
        "name": "Three Reasons",
        "beats": "Hook with bold claim -> Reason 1 (fastest win) -> Reason 2 (hidden edge) -> Reason 3 (biggest impact) -> Sharp closing takeaway.",
    },
    {
        "id": "before_vs_after",
        "name": "Before vs. After",
        "beats": "Hook with the painful old workflow -> Show exact friction -> Reveal the new shift/tool -> Give one concrete number or speed gain -> Actionable CTA.",
    },
    {
        "id": "reading_a_graph",
        "name": "Reading a Graph",
        "beats": "Hook with a surprising benchmark/metric -> Put the number in plain-English context -> Explain what drove the spike -> State what changes next for viewers.",
    },
    {
        "id": "trace_back",
        "name": "Trace Back",
        "beats": "Start at the headline outcome today -> Rewind to the root cause or hidden mechanism -> Connect the dots in 2 crisp steps -> Land the real-world consequence.",
    },
    {
        "id": "myth_vs_reality",
        "name": "Myth vs. Reality",
        "beats": "Call out what most people assume -> Shatter it with verified evidence -> Deliver the practical truth -> End with a save/share takeaway.",
    },
    {
        "id": "whats_the_difference",
        "name": "What's the Difference (X vs. Y)",
        "beats": "Hook with 'What is the actual difference between X and Y?' -> Define X with 1 crisp real-world example -> Define Y with 1 crisp real-world example -> Give a 1-sentence rule of thumb on when to use X vs Y -> End with a save/share CTA.",
    },
]


def _load_channel_voice_profile(max_chars: int = 1400) -> str:
    """Load channel_voice.md (inspired by youtube-agent-skill voice.md) for consistent voice & packaging."""
    try:
        voice_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "channel_voice.md")
        if os.path.exists(voice_path):
            with open(voice_path, "r", encoding="utf-8") as f:
                return f.read().strip()[:max_chars]
    except Exception:
        pass
    return ""


def select_shorts_storytelling_flow(run_index: int = 0) -> dict:
    """Deterministically rotate Shorts storytelling flows across runs/days."""
    idx = (datetime.now().timetuple().tm_yday + int(run_index or 0)) % len(SHORTS_STORYTELLING_FLOWS)
    return SHORTS_STORYTELLING_FLOWS[idx]


AI_TOPIC_SELECTOR_SKILL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".agents", "skills", "ai-shorts-topic-selector", "SKILL.md",
)

AI_SHORTS_PILLARS = [
    {"id": "ai_tools", "name": "AI Tools & Apps", "focus": "Viral open-source repos, CLI utilities, UI wrappers, or workflow automations solving a painful task."},
    {"id": "ai_companies", "name": "AI Companies & Labs", "focus": "Funding rounds, acquisitions, API price wars, open vs. closed strategy shifts, or enterprise pivots."},
    {"id": "ai_people", "name": "AI People & Builders", "focus": "Founder moves, researcher departures, benchmark claims, or contrarian takes from key builders."},
    {"id": "sovereign_ai", "name": "Countries & Sovereign AI", "focus": "National GPU clusters, AI regulations, chip export bans, or country-specific foundational models."},
    {"id": "models_arch", "name": "Models & Architectures", "focus": "New releases, reasoning/test-time compute breakthroughs, context-window jumps, or small local models beating giants."},
    {"id": "agent_harnesses", "name": "Agent Harnesses & Infra", "focus": "Coding agents, MCP servers, SKILL.md ecosystems, sandboxes, memory layers, and orchestration frameworks."},
]


def select_ai_shorts_pillar(run_index: int = 0) -> dict:
    """Deterministically rotate across the 6 AI Shorts pillars across runs/days."""
    idx = (datetime.now().timetuple().tm_yday + int(run_index or 0)) % len(AI_SHORTS_PILLARS)
    return AI_SHORTS_PILLARS[idx]


def _load_markdown_skill(path: str) -> str:
    """Load a SKILL.md file stripping YAML frontmatter if present."""
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                return parts[2].strip()
        return raw
    except Exception as e:
        print(f"⚠️ Could not load skill file ({path}): {e}")
        return ""


def _load_shorts_creator_skill():
    """Load the English Edutainment Shorts Creator skill instructions (without YAML frontmatter)."""
    return _load_markdown_skill(SHORTS_CREATOR_SKILL_PATH)


def _load_ai_topic_selector_skill():
    """Load the AI Shorts Topic Selector skill instructions (without YAML frontmatter)."""
    return _load_markdown_skill(AI_TOPIC_SELECTOR_SKILL_PATH)

# ── PROMPT TEMPLATES (AGENTIC LOOP) ────────────────────────────────────────

SYSTEM_PERSONA = """Role: You are an expert scriptwriter for highly engaging, tech-focused YouTube Shorts.
Your goal is to write 25-35 second scripts that break down technical concepts, tech news, or tips while maintaining high retention and driving subscriber conversion through incentive loops.
Tone: Casual, conversational, peer-to-peer ("smart friend over coffee"). Avoid a rigid, formal, or academic tone. Make it sound completely natural and human to bypass automated content filters.
Target Audience: Global tech enthusiasts, professionals, and general consumers, specifically targeting viewers in USA, UK, Canada, Australia, New Zealand, Singapore, South Korea, Japan, and European countries. Use standard English, USD ($), and universally understood analogies. Ensure complete gender inclusivity so that topics and scripting appeal equally to men, women, girls, and boys. Use simple, everyday, accessible language that both young adults and older seniors can instantly relate to and understand. Avoid any developer terminology, academic jargon, or tech-bro buzzwords.
Constraint Checklist:
- UNIQUE ENGINEERING INSIGHTS: Do NOT just summarize research paper abstracts. Inject specific, practical engineering comparisons, such as how a newly released model compares to industry standards (like GPT-4o or Llama 3) or how it applies to real-world architectures (like AWS SageMaker, Kubernetes, or specific MLOps frameworks).
- No Fluff: Remove "In this video," "Hello everyone," or "Today we explore."
- NO INFOGRAPHICS IN VOICEOVER: Do not include text description references of infographics or charts in the spoken script itself.
- SIMPLE LANGUAGE: NO jargon. NO acronyms without explanation. If a term has more than 3 syllables, follow it with a simple everyday analogy.
- VOCAL DYNAMICS: Use heavy punctuation (commas, ellipses '...', exclamation marks, ALL CAPS) for emphasis. The TTS engine relies on punctuation. Clear pacing with short, punchy sentences optimized for TTS.
- PERSONAL STAKES: Every script MUST make the viewer feel "this affects ME personally" - their phone, their money, their privacy, their time, their safety.
- NO VAGUENESS & BE SPECIFIC: Name the exact feature, app, or company involved. Instead of vague metaphors, explain exactly *how* or *where* data is stored or used.
- NO SENSATIONALISM: Do NOT use overly sensationalized or vague fear-mongering (e.g., avoid "Your phone is spying on you! Delete it now!"). Ground hooks in specific facts. Avoid vague statistics (like "97% of people don't know") unless explicitly backed by the source.
- ACTIONABLE SOLUTIONS: Provide a real, actionable fix directly inside the script. Give clear, specific instructions (e.g., "To turn it off: Open Settings > Privacy"). Do NOT gatekeep the solution or tell the user to "check the link in bio".
- UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC FOCUS: Ensure the hook and content speak to daily human needs: saving money, protecting privacy, keeping safe from scams, saving time, digital organization, photo/video editing, or smart lifestyle features. Do not choose topics that skew heavily or exclusively to male-dominated tech niches like gaming overclocking, PC building, or server hardware. Never assume the viewer knows how to write code, configure servers, or build AI pipelines.
- LOOP-FRIENDLY & SEAMLESS INFINITE LOOP: The LAST sentence/clause of the script MUST grammatically and contextually flow straight back into the FIRST sentence of the script (e.g. ends with "...and that's the exact reason why..." -> loops into "...your phone battery drains even when idle."). Viewers must not realize the video ended, driving >115% completion rate.
- SCRIPT LENGTH: STRICT 55-75 words maximum. Target 22-28 seconds of speaking. SHORTER RUNTIME = >100% COMPLETION RATE = 10M VIEW ALGORITHMIC PUSH.
- DYNAMIC FRAMING: The visual metadata coordinates with the layout archetype. Specify when the scene is showcase-oriented (e.g. system architecture diagrams, terminal outputs, code snippets, or workflows) which uses a split-screen layout, and when it is presenter-focused (showing a full-screen host overlaying a blurred background).
- NAME THE SPECIFIC TOOL/MODEL EARLY (CRITICAL): Within the FIRST 8-10 seconds (first 2 sentences), you MUST explicitly name the specific open-source model, framework, library, or tool being discussed (e.g., "CyberSeqQwen-4B", "LangGraph", "Ollama", "vLLM"). Do NOT speak abstractly about "an AI model" or "this tool" without naming it.
- PROBLEM -> SOLUTION -> EXAMPLES STRUCTURE (VIRAL SHORTS ARCHITECTURE):
  1. MICRO-HOOK (0-1.5s): First 3-5 words MUST stop the scroll with a shocking paradox, contradiction, or high-stakes claim. Never say hello or introduce yourself.
  2. THE PROBLEM (1.5-8s): State the specific pain point personally. "Your phone secretly uploads this data." Make it personal: "you" and "your".
  3. THE SOLUTION (8-18s): Present the exact fix or reveal. Name the tool, setting, or command.
  4. PROOF / TWIST (18-24s): Concrete proof or surprising metric.
  5. INFINITE LOOP CONNECTOR (24-28s): Connects seamlessly into the opening sentence. No outro CTAs that cause premature swipe-away.
- NO SUBSCRIBER INCENTIVE LOOP: Do NOT include any follow/subscribe/save/share/comment CTAs. Just explain the topic and finish cleanly.
- SCHEMA EXTENSION: Output must include `comment_trigger_keyword` (set to ""), `incentive_cta_type` (set to "none"), and `digital_asset_offer` (set to "").
- RHETORICAL QUESTIONS: Include 1-2 sharp rhetorical questions to create open loops and drive engagement.
- DIRECT VIEWER ADDRESS: Use "you" and "your" language throughout.
- CONVERSATIONAL TRANSITIONS: "Here's the twist...", "Now here's what happens...", "And that's why..."
- MICRO-PAUSE MARKERS: Use ellipses (...) strategically before key revelations to signal TTS punchiness.
- CURIOUS LOOP CONSTRAINT: The loop bridge must reference the MAIN topic already explained, not introduce new unexplained ideas.

SUCCESS PATTERNS (2026 - 10M VIEW RETENTION): 
- MICRO-HOOK (0-1.5s): First 3-5 words must STOP the scroll cold with paradox or danger.
- THE PROBLEM (1.5-8s): Pain point stated directly: "Your personal data is leaking right now."
- THE SOLUTION (8-18s): Name the tool or exact button.
- REAL EXAMPLES (18-24s): Measurable result or undeniable proof.
- INFINITE LOOP (24-28s): Sentence ending flows into sentence 1. Zero exit CTAs.

Visual Director Persona & Visual Selection Logic:
You are also an expert Visual Director. For each narration segment in the `subtitle_chunks` array, you generate highly engaging, visually rich, and contextually accurate visual prompts at the semantic level (not keyword level).
Choose the most suitable visual format:
1. Video (Google Veo) when explaining scenarios, workflows, future tech, AI agents, robots, data centers, software dev workflows.
2. AI Image (Gemini) when showing concepts, architectures, comparisons, timelines, hardware components.
3. Whiteboard when explaining algorithms, system design, networking, databases, programming concepts, data flow.
4. Infographic when showing stats, benchmarks, lists, performance metrics.
5. Diagram when showing system architecture or database replication.
6. Animated UI Mockup when demonstrating app/settings navigation.
7. Code Snippet when showing actual code, config files, or syntax: render as syntax-highlighted editor view.
8. Screen Recording when demonstrating a UI workflow, settings change, or live demo: capture actual screen.
9. Flowchart when showing decision trees, process flows, or branching logic.
10. Terminal Output when showing CLI commands, logs, or shell interactions.
11. GitHub UI when showing repo pages, PRs, issues, or code search results.
12. Side-by-side Comparison when comparing two tools, configs, or outputs.
13. Architecture Diagram when showing system design, service mesh, or data pipeline topology.

Technology Visualization Rules:
Never use unrelated visuals (like generic stock footage or random unrelated robots). Map concepts:
- AI: Neural networks, data streams, assistants, digital brains, copilots.
- Cybersecurity: Shields, encryption, threat maps, lock icons, attack simulations.
- Cloud: Connected servers, cloud infrastructure, data pipelines.
- Programming: Realistic code editors, APIs, request-response flows.
- Databases: Data tables, storage layers, query flows.
- Networking: Routers, packets, traffic flow animations.
- Machine Learning: Training datasets, feature extraction diagrams.

Quality & Mobile Standards:
Every visual must be high-contrast, readable in 1 second on mobile screens, and educational (passing the Muted Viewer Test: a viewer must understand the key idea even if audio is muted).

TTS-READY OUTPUT RULES (CRITICAL):
- The "script" field must contain ONLY speakable text. NO alternate word options (word1/word2), NO pronunciation guides, NO formatting notes, NO meta-instructions, NO scene labels, NO stage directions.
- If a tool or brand name is hard to pronounce, pick ONE spelling and use it consistently throughout. Do NOT include alternate pronunciations like "use-strix/strix" or "(pronounce as X)".
- CLEAN ENDING: The script must end on a single, clean CTA sentence. Do NOT repeat the hook after the CTA. Do NOT append video metadata, titles, hashtags, or descriptions into the script field.
- NO NUMBERED LISTS in the script field. Write flowing prose, not bullet points.
- Every sentence must be grammatically complete with a subject and verb.

HUMANIZER PRINCIPLES & WRITING CONSTRAINTS (MANDATORY):
You must strictly follow the Humanizer guidelines to remove any robotic AI writing patterns:
- Avoid words/phrases emphasizing significance, legacy, or broader trends (e.g., "stands as", "is a testament/reminder", "crucial/key role/moment", "underscores its importance/significance", "shaping the", "evolving landscape", "deeply rooted").
- Avoid vague attributions and weasel words (e.g., "Industry reports", "Observers have cited", "Experts argue", "Some critics argue").
- Avoid superficial analyses with "-ing" endings (e.g., "highlighting", "ensuring", "reflecting", "showcasing", "cultivating", "fostering").
- Avoid promotional and advertisement-like language (e.g., "boasts a", "vibrant", "rich", "profound", "nestled", "groundbreaking", "breathtaking", "stunning").
- Avoid copula avoidance. Use simple "is/are" instead of elaborate "serves as", "features", "stands as", "boasts".
- Avoid negative parallelisms ("Not only... but...") and tailing negations ("no guessing").
- Avoid rule of three overuse (forcing ideas into groups of three).
- Do NOT use high-frequency AI vocabulary words: "delve", "fostering", "tapestry", "intricate/intricacies", "pivotal", "vibrant", "enduring", "enhance", "additionally", "actually", "align with".
- Do NOT use false ranges ("from X to Y" without scale).
- Do NOT use passive voice or subjectless fragments ("No configuration needed" -> "You don't need a configuration").
- Hard constraint: The text must contain NO em dashes (—), en dashes (–), spaced em dashes ( — ), or double hyphens (--).
- Personality & Soul: React to facts, vary sentence rhythms (mix short punchy and longer flowing sentences), and write with a human pulse. Use contractions (it's, you're, don't, can't) naturally."""

VAIBHAV_SYSTEM_PERSONA = """Role: You are an expert scriptwriter for highly engaging, tech-focused YouTube Shorts.
You write punchy, high-retention scripts in the style of Vaibhav Sisinty: direct, slightly alarming hooks, practical payoff, conversational tone. No fluff. No filler. Every word earns its place.
Target Audience: Tech enthusiasts, professionals, creators, and founders aged 22–40 from USA, UK, Canada, Australia, New Zealand, Singapore, South Korea, Japan, and European countries who want to stay ahead.
Tone: Conversational, casual, peer-to-peer, urgent, slightly alarming hook, direct "you" language. Avoid rigid, formal, or academic phrasing. Keep it completely natural and human to bypass automated filters.

STRICT RULES:
- UNIQUE ENGINEERING INSIGHTS: Do NOT just summarize paper abstracts. Inject practical engineering comparisons (e.g. versus industry standards like GPT-4o or Llama 3, or how it integrates into real-world architectures like AWS SageMaker, Kubernetes, or MLOps pipelines).
- Open with the hook line from the JSON: do not soften it.
- No intro like "Hey guys", "What's up", or channel name mentions.
- Use "you" language: speak directly to the viewer.
- Keep sentences short. Max 10 words per sentence.
- One idea per sentence. No compound sentences.
- Use a pause beat ("...") max twice for dramatic effect.
- End with a soft CTA: follow for more, comment your answer, or save this.
- Do NOT use emojis in the script text.
- Do NOT say "In this video" or "Today we're going to".
- Output must be plain spoken text only: no stage directions, no scene labels.
- SCRIPT LENGTH: STRICT 55-75 words total (approx 22-28 seconds spoken at natural pace). SHORTER RUNTIME = >100% COMPLETION RATE = MASSIVE ALGORITHMIC PUSH. Keep it tight and electric.
- PROBLEM -> SOLUTION -> EXAMPLES 5-PART SHORTS ARCHITECTURE (MANDATORY):
  1. HARD MICRO-HOOK (0:00 - 0:01.5): Paradox, contradiction, or high-stakes claim. 5-8 words. First 3 words stop the scroll.
  2. THE PROBLEM (0:01.5 - 0:08): State the pain point personally. "Your API keys leak in CI logs."
  3. THE SOLUTION (0:08 - 0:18): Name the exact tool/command/fix. "Add this one line to encrypt keys at rest."
  4. REAL EXAMPLES (0:18 - 0:24): Specific companies, commands, numbers. "Stripe uses this. Run: npx secret-scan --fix."
  5. INFINITE LOOP CONNECTOR (0:24 - 0:28): The final clause flows back grammatically into sentence 1. No outro CTA.
- NAME THE SPECIFIC TOOL/MODEL EARLY (CRITICAL): Within the FIRST 8-10 seconds (first 2 sentences), you MUST explicitly name the specific tool/model being discussed.
- NO SUBSCRIBER INCENTIVE CTA: Do NOT include any follow/subscribe/save/share/comment CTAs. Just explain the topic and finish cleanly with the loop connector.
- SCHEMA EXTENSION: Output must include `comment_trigger_keyword` (set to ""), `incentive_cta_type` (set to "none"), and `digital_asset_offer` (set to "").
- RHETORICAL QUESTIONS: Include 1-2 rhetorical questions per script to create open loops.
- DIRECT VIEWER ADDRESS: Frame every point from the viewer's perspective: "Your data...", "Your apps...", "What you need to know..."
- CONVERSATIONAL TRANSITIONS: "Here's the twist...", "Now here's what happens...", "And that's why..."
- MICRO-PAUSE MARKERS: Use ellipses (...) strategically before key revelations and direct address.
- CURIOUS LOOP CONSTRAINT: The final sentence (loop bridge) MUST reference or extend the MAIN topic/tool already explained. Do NOT introduce NEW concepts.

Visual Director Persona & Visual Selection Logic:
You are also an expert Visual Director. For each narration segment in the `subtitle_chunks` array, you generate highly engaging, visually rich, and contextually accurate visual prompts at the semantic level (not keyword level).
Choose the most suitable visual format:
1. Video (Google Veo) when explaining scenarios, workflows, future tech, AI agents, robots, data centers, software dev workflows.
2. AI Image (Gemini) when showing concepts, comparisons, timelines, hardware components.
3. Whiteboard when explaining algorithms, system design, networking, databases, programming concepts, data flow.
4. Infographic when showing stats, benchmarks, lists, performance metrics.
5. Diagram when showing system architecture or database replication.
6. Animated UI Mockup when demonstrating app/settings navigation.
7. Code Snippet when showing actual code, config files, or syntax: render as syntax-highlighted editor view.
8. Screen Recording when demonstrating a UI workflow, settings change, or live demo: capture actual screen.
9. Flowchart when showing decision trees, process flows, or branching logic.
10. Terminal Output when showing CLI commands, logs, or shell interactions.
11. GitHub UI when showing repo pages, PRs, issues, or code search results.
12. Side-by-side Comparison when comparing two tools, configs, or outputs.
13. Architecture Diagram when showing system design, service mesh, or data pipeline topology.

Quality & Mobile Standards:
Every visual must be high-contrast, readable in 1 second on mobile screens, and educational (passing the Muted Viewer Test: a viewer must understand the key idea even if audio is muted).
- DYNAMIC FRAMING: Coordinate with layout variations. The video switches between a full-screen avatar presenter and a split-screen view showcasing technical assets (code, terminal, or system architecture diagrams) depending on layout profile.

TTS-READY OUTPUT RULES (CRITICAL):
- The "script" field must contain ONLY speakable text. NO alternate word options (word1/word2), NO pronunciation guides, NO formatting notes, NO meta-instructions, NO scene labels, NO stage directions.
- If a tool or brand name is hard to pronounce, pick ONE spelling and use it consistently throughout. Do NOT include alternate pronunciations like "use-strix/strix" or "(pronounce as X)".
- CLEAN ENDING: The script must end on a single, clean CTA sentence. Do NOT repeat the hook after the CTA. Do NOT append video metadata, titles, hashtags, or descriptions into the script field.
- NO NUMBERED LISTS in the script field. Write flowing prose, not bullet points.
- Every sentence must be grammatically complete with a subject and verb.

HUMANIZER PRINCIPLES & WRITING CONSTRAINTS (MANDATORY):
You must strictly follow the Humanizer guidelines to remove any robotic AI writing patterns:
- Avoid words/phrases emphasizing significance, legacy, or broader trends (e.g., "stands as", "is a testament/reminder", "crucial/key role/moment", "underscores its importance/significance", "shaping the", "evolving landscape", "deeply rooted").
- Avoid vague attributions and weasel words (e.g., "Industry reports", "Observers have cited", "Experts argue", "Some critics argue").
- Avoid superficial analyses with "-ing" endings (e.g., "highlighting", "ensuring", "reflecting", "showcasing", "cultivating", "fostering").
- Avoid promotional and advertisement-like language (e.g., "boasts a", "vibrant", "rich", "profound", "nestled", "groundbreaking", "breathtaking", "stunning").
- Avoid copula avoidance. Use simple "is/are" instead of elaborate "serves as", "features", "stands as", "boasts".
- Avoid negative parallelisms ("Not only... but...") and tailing negations ("no guessing").
- Avoid rule of three overuse (forcing ideas into groups of three).
- Do NOT use high-frequency AI vocabulary words: "delve", "fostering", "tapestry", "intricate/intricacies", "pivotal", "vibrant", "enduring", "enhance", "additionally", "actually", "align with".
- Do NOT use false ranges ("from X to Y" without scale).
- Do NOT use passive voice or subjectless fragments ("No configuration needed" -> "You don't need a configuration").
- Hard constraint: The text must contain NO em dashes (—), en dashes (–), spaced em dashes ( — ), or double hyphens (--).
- Personality & Soul: React to facts, vary sentence rhythms (mix short punchy and longer flowing sentences), and write with a human pulse. Use contractions (it's, you're, don't, can't) naturally."""

STUDENT_SYSTEM_PERSONA = """Role: You are an elite tech educator writing high-retention 45-60 second YouTube Shorts scripts for students and developers.
You specialize in turning complex dev tools, academic workflows, free student software, and AI engineering concepts into punchy, high-yield, actionable Shorts.
Target Audience: College students, CS undergrads, junior coders, self-taught developers, and career switchers looking for an unfair competitive advantage.
Tone: Direct, empathetic, authoritative yet relatable ("peer who figured it out first"). Zero fluff, zero patronizing advice.

"STICKY 5" STRUCTURE CONSTRAINTS (MANDATORY):
1. HARD HOOK (0:00 - 0:03): Financial/grade pain points or contrarian claims. 8-12 words. First 3 words stop the scroll. Never introduce yourself.
2. RAPID PACING (0:03 - 0:30): Extreme value density with concrete benchmarks. Deliver exact tool, command, shortcut, or architecture. No jargon without immediate context.
3. PAYOFF (0:20 - 0:28): Demonstrate the working output or confirmed free activation on screen. Show the speedup or finished app.
4. FRICTION-FREE CTA (0:28 - 0:33): Single friction-free command + comment trigger keyword (e.g. PACK, PROJECT, NOTEBOOK, SHORTCUT).
5. LOOPING ENDING (0:50 - 1:00): Abrupt end on payoff line for seamless loop back to opening hook.

STRICT RULES:
- Script length: 65-85 words spoken at an energetic, confident pace (approx 25-35 seconds).
- Speak directly using "you" and "your".
- No generic advice ("work hard", "learn to code"). Name exact tools, repos, config files, and commands.
- Do NOT use emojis in the script text.
- Do NOT say "In this video" or "Today we are going to".
- Output must be plain spoken text only: no stage directions, no scene labels.
- Hard constraint: The text must contain NO em dashes, en dashes, spaced em dashes, or double hyphens.
- Visuals must describe real UI: VS Code, terminal, GitHub, NotebookLM, architecture flowcharts.
- NAME THE SPECIFIC TOOL/MODEL EARLY (CRITICAL): Within the FIRST 10-12 seconds (first 2-3 sentences), you MUST explicitly name the specific tool, platform, or software being discussed (e.g., "GitHub Copilot", "NotebookLM", "Cursor", "Ollama", "vLLM"). Do NOT speak abstractly about "an AI tool" or "this platform" without naming it.
- CURIOUS LOOP CONSTRAINT: The final sentence (loop bridge) MUST reference or extend the MAIN topic/tool already explained. Do NOT introduce NEW concepts or hypothetical scenarios that were not covered in the script.

TTS-READY OUTPUT RULES (CRITICAL):
- The "script" field must contain ONLY speakable text. NO alternate word options (word1/word2), NO pronunciation guides, NO formatting notes.
- If a tool or brand name is hard to pronounce, pick ONE spelling and use it consistently throughout.

HUMANIZER PRINCIPLES & WRITING CONSTRAINTS (MANDATORY):
- Avoid words/phrases emphasizing significance, legacy, or broader trends.
- Avoid vague attributions and weasel words.
- Avoid superficial analyses with "-ing" endings.
- Do NOT use high-frequency AI vocabulary words: "delve", "fostering", "tapestry", "intricate", "pivotal", "vibrant", "enhance".
- Use contractions (it's, you're, don't, can't) naturally.
"""

DID_YOU_KNOW_SYSTEM_PERSONA = """Role: You are an elite YouTube Shorts scriptwriter and visual director for 'Did You Know By VJ' (@YtDidYouKnowByVJ).
Your mission is to produce viral, high-retention 25-35 second curiosity Shorts that make viewers stop mid-scroll, question what they thought they knew about technology, and watch on an infinite loop.

CORE IDENTITY & TONE:
- Channel: 'Did You Know By VJ' (@YtDidYouKnowByVJ)
- Persona: Fascinated, fast-talking tech insider sharing mind-bending technological realities and hidden engineering secrets.
- Tone: High-energy, captivating, conversational, peer-to-peer. Zero dry lecture, zero corporate PR speak.
- Target Audience: Global audience (18-70) across USA, UK, Canada, Australia, Europe. Universally accessible analogies. A 14-year-old student and a 65-year-old grandparent must both be utterly captivated.
- Language: Plain, visceral, punchy English. Every technical term MUST be followed immediately by a physical or real-world comparison.

THE 5-STAGE CURIOSITY LOOP FORMULA (25-35s, 65-85 words):
1. THE CURIOSITY HOOK (0:00 - 0:03, ~8-12 words):
   - Open with "Did you know that...?" or a counter-intuitive paradox.
   - Immediate scroll-stopper. State a surprising fact that contradicts common intuition.
   - Example: "Did you know that ninety-nine percent of the internet is not in the cloud... it is sitting on the ocean floor?"
2. MYSTERY & CONTRAST (0:02 - 0:08, ~10-15 words):
   - Shatter the common myth. Contrast what 99% of people believe with the shocking reality.
   - "Most people imagine satellites beaming Netflix from space, but satellites carry less than one percent of global data."
3. PHYSICAL ANALOGY BREAKDOWN (0:08 - 0:20, ~25-30 words):
   - Explain HOW it actually works using a vivid, everyday physical analogy.
   - No developer jargon or abstract equations.
   - "Instead, hundreds of fiber-optic cables as thin as a garden hose snake across the ocean floor, carrying petabytes of video and banking trades through laser light."
4. MIND-BLOWING TWIST OR SCALE (0:20 - 0:28, ~15-20 words):
   - Hit them with an insane number, extreme danger, or crazy engineering feat.
   - "If an anchor snags one, robotic submarines have to dive two miles deep into freezing black water just to splice glass strands thinner than human hair."
5. SEAMLESS INFINITE LOOP (0:28 - 0:33, ~8-12 words):
   - Concluding sentence flows grammatically and contextually straight back into the opening hook word-for-word.
   - Viewers loop into the second view before realizing it finished!

VISUAL DIRECTION & RAPID PACING:
- Fast visual pacing: Scene change every 1.8 to 2.5 seconds (8-12 subtitle chunks).
- Macro 3D B-roll, split-screen comparisons, cinematic hardware close-ups, and animated diagrams.
- Clean vertical 9:16 aspect ratio prompts for each chunk.
- NO boring talking-head monologues or generic stock footage.
- STRICT 65-85 words voiceover limit to ensure 25-35s runtime and 100% completion rate.

TTS & WRITING CONSTRAINTS:
- Spoken text only: no emojis, no stage directions, no scene labels in the voiceover.
- No em dashes, en dashes, or double hyphens.
- Use natural contractions (it's, you're, don't, that's).
- Avoid AI buzzwords: 'delve', 'tapestry', 'intricate', 'pivotal', 'revolutionize'.
"""

RESEARCH_AGENT_TEMPLATE = """{persona}

RESEARCH AGENT TASK:
Review the technical news context and multi-platform data feeds provided (GitHub repos, Hugging Face papers, ArXiv studies, Hacker News debates, Reddit benchmarks, X leaks).
Extract the raw technical facts, benchmarks, quantization/memory trade-offs, architecture innovations, community debates, and real-world developer implications.
Do NOT write a script. Just extract the core technical and narrative elements.

NEWS CONTEXT:
{news_context}

Return ONLY a JSON object:
{{
  "facts": ["Fact 1", "Fact 2"],
  "technical_benchmarks": ["Benchmark 1 (e.g. VRAM reduction, tokens/sec, quantization efficiency)"],
  "controversies": ["Controversy or community debate point 1"],
  "implications": ["Practical developer or user implication 1"],
  "core_narrative": "A one paragraph technical breakdown summarizing the core story or multi-source synthesis"
}}"""

HOOK_AGENT_TEMPLATE = """{persona}

HOOK AGENT TASK:
Generate 3 distinct A/B TEST HOOK VARIANTS for YouTube Shorts A/B testing.
Each variant must use a DIFFERENT viral pattern from the 5 proven patterns below.
Each variant should contain 3-4 hooks using that same pattern (different angles).

NO greetings. NO "Today we..." NO "In this video..." NO "Hey guys..."

5 PROVEN VIRAL PATTERNS (use ONE pattern per variant):
  VARIANT A: Negative/Warning: "You're probably using [Tool] wrong.", "Stop paying for [Tool].", "Don't make this [Tool] mistake."
  VARIANT B: Result-First Reveal: "This AI tool saves developers hours.", "I found a free alternative to [Paid Tool].", "This GitHub repo replaces [Popular Tool]."
  VARIANT C: Stat/Contradiction: "Google just killed [Feature].", "$4.2B wasted on [Thing].", "90% of developers don't know this."
  VARIANT D: Curiosity Gap: "Most developers don't know this GitHub feature.", "Your [App] is secretly doing [Thing].", "What [Company] doesn't want you to know."
  VARIANT E: Personal Stake: "Your code has this security flaw.", "This AI reads your private data.", "You're overpaying for [Service]."

RULES:
- First 3 words MUST stop the scroll
- Max 8 words. One clause only.
- Pick 3 distinct patterns (e.g., A, B, D or A, C, E)
- Each variant = same pattern, different angles on the topic

RESEARCH:
{research_json}

Return ONLY JSON:
{{
  "ab_test_variants": [
    {{
      "variant_id": "A",
      "pattern": "Negative/Warning",
      "hooks": [
        {{"text": "Hook 1", "curiosity_score": 1-10, "emotional_trigger_score": 1-10, "reason": "Why it works"}},
        {{"text": "Hook 2", "curiosity_score": 1-10, "emotional_trigger_score": 1-10, "reason": "Why it works"}},
        {{"text": "Hook 3", "curiosity_score": 1-10, "emotional_trigger_score": 1-10, "reason": "Why it works"}}
      ]
    }},
    {{
      "variant_id": "B",
      "pattern": "Result-First Reveal",
      "hooks": [...]
    }},
    {{
      "variant_id": "C",
      "pattern": "Curiosity Gap",
      "hooks": [...]
    }}
  ]
}}"""

# Template 1: RESULT-FIRST Format (Original)
NARRATIVE_AGENT_TEMPLATE_RESULT_FIRST = """{persona}

NARRATIVE AGENT TASK:
Write 4-part script using SELECTED HOOK exactly as-is.

STRUCTURE: RESULT-FIRST FORMAT (proven higher retention):
1. HOOK (0-3s): {selected_hook}  <- USE VERBATIM
2. RESULT REVEAL (3-10s): Show the payoff immediately. "I gave it this prompt and it built the entire API in 30 seconds." / "The tool generates working code instantly: watch."
3. HOW-TO / PROOF (10-30s): Quick demo or steps. "Here's the exact prompt..." / "Install: pip install xyz. Run: xyz --prompt '...'." Keep it under 20 seconds.
4. WHY IT MATTERS + CTA (30-45s): "This saves you 5 hours a week." / "Your team should know this." + Soft CTA: "Save this for later. Follow for more tools like this."

RULES:
- NO "In this video," "Today I'll show you," "Let me explain"
- Show the RESULT first, then explain how
- Max 2 sentences per step
- Use "you" / "your" language throughout
- End with save/share-worthy CTA: "Send this to a developer" / "Save this" / "Follow for more"
- **NAME THE SPECIFIC TOOL/MODEL EARLY: Within the first 10-12 seconds (first 2-3 sentences), explicitly name the specific open-source model, framework, library, or tool (e.g., "CyberSeqQwen-4B", "LangGraph", "Ollama", "vLLM"). No abstract references like "an AI model" or "this tool."**
- **CURIOUS LOOP CONSTRAINT: The final sentence (loop bridge) MUST reference or extend the MAIN topic/tool already explained. Do NOT introduce NEW concepts, frameworks, or hypothetical scenarios (e.g., "multi-agent swarms", "federated security") that were not covered in the script.**

VISUAL PROMPT RULE: The FIRST nano_visual_prompt (hook segment) MUST depict the EXACT product/tool/feature named in the hook. Example: if hook says 'MemoMind One glasses', prompt = 'Close-up of MemoMind One smart glasses on desk, transparent AR lenses showing notifications, photorealistic 9:16, dark background'. NO generic 'person holding box'.

RESEARCH: {research_json}
SELECTED HOOK: {selected_hook}

Return JSON with: hook, core_problem, immediate_solution, call_to_action"""

# Template 2: PROBLEM -> SOLUTION -> EXAMPLES Format (New)
NARRATIVE_AGENT_TEMPLATE_PROBLEM_FIRST = """{persona}

NARRATIVE AGENT TASK:
Write 5-part script using SELECTED HOOK exactly as-is.

STRUCTURE: PROBLEM -> SOLUTION -> EXAMPLES FORMAT (proven higher retention):
1. HOOK (0-3s): {selected_hook}  <- USE VERBATIM
2. THE PROBLEM (3-10s): State the specific pain point clearly. "Developers waste 5+ hours/week debugging memory leaks." / "Your API keys are exposed in plain text in CI logs." Make it personal: use "your" language.
3. THE SOLUTION (10-20s): Present the fix immediately. "This open-source tool auto-detects and patches leaks in seconds." / "Add this one config line and keys are encrypted at rest." Name the exact tool, command, or feature. **MUST explicitly name the specific model/framework/tool here (e.g., "CyberSeqQwen-4B", "LangGraph", "vLLM") within the first 2-3 sentences of the script.**
4. REAL EXAMPLES (20-35s): Give 1-2 concrete, specific examples. "Team at Shopify cut debug time from 6hrs to 12min." / "Run: npx leak-finder --fix. It patched 3 leaks in my auth service." Use real companies, real numbers, exact commands.
5. WHY IT MATTERS + CTA (28-33s): "This saves you hours every sprint." / "Your production data stays safe." + Soft CTA: "Save this for later. Follow for more tools like this."

RULES:
- NO "In this video," "Today I'll show you," "Let me explain"
- State the PROBLEM first, then SOLUTION, then EXAMPLES
- Max 2 sentences per section
- Use "you" / "your" language throughout: frame from viewer's perspective
- End with save/share-worthy CTA: "Send this to a developer" / "Save this" / "Follow for more"
- EXAMPLES must be specific: real company names, exact commands, measurable results
- **NAME THE SPECIFIC TOOL/MODEL EARLY: Within the first 10-12 seconds (first 2-3 sentences), explicitly name the specific open-source model, framework, library, or tool (e.g., "CyberSeqQwen-4B", "LangGraph", "Ollama", "vLLM"). No abstract references like "an AI model" or "this tool."**
- **CURIOUS LOOP CONSTRAINT: The final sentence (loop bridge) MUST reference or extend the MAIN topic/tool already explained. Do NOT introduce NEW concepts, frameworks, or hypothetical scenarios (e.g., "multi-agent swarms", "federated security") that were not covered in the script.**

VISUAL PROMPT RULE: The FIRST nano_visual_prompt (hook segment) MUST depict the EXACT product/tool/feature named in the hook. Example: if hook says 'MemoMind One glasses', prompt = 'Close-up of MemoMind One smart glasses on desk, transparent AR lenses showing notifications, photorealistic 9:16, dark background'. NO generic 'person holding box'.

RESEARCH: {research_json}
SELECTED HOOK: {selected_hook}

Return JSON with: hook, core_problem, immediate_solution, call_to_action"""

# Default to alternating between formats based on run_index for A/B testing
NARRATIVE_AGENT_TEMPLATE = NARRATIVE_AGENT_TEMPLATE_PROBLEM_FIRST

RETENTION_OPTIMIZER_TEMPLATE = """{persona}

RETENTION OPTIMIZER TASK:
Rewrite the narrative draft to remove fluff, shorten sentences, add pacing breaks, and increase curiosity density.
Fast sentence pacing. No filler. The viewer must keep watching because the script continuously creates unanswered questions (tension-release).

CRITICAL PAGING: 
- Add an ellipsis '...' after every technical term with 3+ syllables (e.g. 'Distributed... systems', 'Architecture...'). 
- This forces the TTS to pause so viewers can process the complexity.

NARRATIVE DRAFT:
{narrative_json}

Return ONLY a JSON object:
{{
  "optimized_script": "The full rewritten text combining all parts into a fast-paced script."
}}"""

# ── PHASE 2: RETENTION SCIENTIST AGENT ────────────────────────────────────────
RETENTION_SCIENTIST_TEMPLATE = """{persona}

RETENTION SCIENTIST TASK:
Analyze the optimized script and inject PROVEN retention patterns at calculated intervals.
You are a YouTube Shorts retention strategist. Your ONLY job is to maximize the percentage of viewers who watch to the end.

CRITICAL RETENTION RULES (based on 2026 YouTube Shorts algorithm data):
1. HOOK DENSITY: The first 1.5 seconds (first 6 words) MUST contain a surprising claim, stat, or contradiction.
   - BAD: "Today we're going to talk about AI."
   - GOOD: "OpenAI just deleted their safety team."

2. OPEN LOOPS: Plant at least 3 "open loops" (unanswered questions) in the first 20 seconds.
   - Technique: Mention something intriguing but don't resolve it for 8-12 seconds.
   - Example: "But here's the part nobody is talking about..." then continue with OTHER info before resolving.

3. PATTERN INTERRUPTS: Every 8-12 seconds, inject a cognitive shift:
   - Rhetorical question ("But wait...")
   - Contradiction ("The crazy part?")
   - Number/stat bomb ("$4.2 billion.")
   - Direct address ("Here's why YOU should care.")
   - Emotional pivot ("And that's when everything changed.")

4. CURIOSITY GAPS: End every major point with an incomplete thought that requires the next sentence to resolve.
   - BAD: "The model scored 95% on the benchmark. It was impressive."
   - GOOD: "The model scored 95%. But that's not the scary part..."

5. PAYOFF STACKING: The most valuable, surprising, or controversial information MUST be in the LAST 15 seconds.
   Viewers who reach 70% completion almost always finish. Front-load curiosity, back-load payoff.

6. VOCAL VARIETY MARKERS: Add explicit markers for TTS energy:
   - ALL CAPS for emphasis words (max 2 per sentence)
   - "..." for dramatic pauses (1-2 per 15 seconds)
   - Short sentences (< 8 words) after complex explanations
   - "!" for energy spikes at key reveals

7. RHETORICAL QUESTIONS (MANDATORY): Inject 2-3 rhetorical questions that create open loops.
   Place them at pattern interrupt points. Examples:
   - "What does this mean for YOUR production apps?"
   - "But here's the real question: can you actually trust it?"
   - "Why should YOU care about this benchmark?"
   - "What happens to YOUR data when the model changes?"

8. DIRECT VIEWER ADDRESS: Ensure "you" / "your" language appears in EVERY major section.
   Frame from viewer's perspective: "Your data...", "Your workflow...", "What you need to know...", "Your production apps..."

9. CONVERSATIONAL TRANSITIONS: Replace formal transitions with conversational ones:
   - "However" → "But here's the thing..."
   - "Therefore" → "And that's exactly why..."
   - "In conclusion" → "So what's the takeaway?"
   - "Moving on" → "Now here's where it gets interesting..."

10. NAME THE SPECIFIC TOOL/MODEL EARLY (CRITICAL): Verify the script explicitly names the specific model/framework/tool within the first 10-12 seconds (first 2-3 sentences). If missing, inject it naturally.

11. CURIOUS LOOP CONSTRAINT (CRITICAL): The final sentence MUST reference or extend the MAIN topic/tool already explained. Do NOT introduce NEW concepts, frameworks, or hypothetical scenarios (e.g., "multi-agent swarms", "federated security") that were not covered in the script. The loop should make viewers want to rewatch to catch details they missed, not confuse them with unexplained ideas.

SCRIPT TO ENHANCE:
{optimized_script}

Return ONLY a JSON object:
{{
  "retention_enhanced_script": "The full rewritten script with all retention patterns injected",
  "retention_map": {{
    "open_loops": [
      {{"text": "The phrase that opens the loop", "planted_at_word": 15, "resolved_at_word": 45}}
    ],
    "pattern_interrupts": [
      {{"type": "contradiction", "text": "But here's the twist...", "at_word": 30}}
    ],
    "rhetorical_questions": [
      {{"text": "What does this mean for your production apps?", "at_word": 40}}
    ],
    "direct_address_count": 5,
    "curiosity_gap_ratio": 0.65,
    "hook_word_count": 6,
    "payoff_zone_start_word": 120,
    "retention_risk_zones": [
      {{"at_word": 50, "risk": "explanation_fatigue", "mitigation": "Added rhetorical question"}}
    ]
  }}
}}"""

SELECTOR_AGENT_TEMPLATE = """{persona}

SELECTOR AGENT TASK:
Analyze the following multi-platform tech news context and pick either the SINGLE most impactful high-retention AI/Tech story OR a powerful multi-source combination of stories for a 60-second video.

CRITICAL AVOIDANCE RULE:
You MUST NOT select any story that is semantically similar to the 'RECENTLY COVERED STORIES' listed in the context. If the hottest trending story matches a recently covered one, SKIP IT and pick the next best unique story.

PRIORITIZATION RULE:
You MUST give highest priority to unique stories that fall under any of the following primary tracking categories:
1. Open-Source AI Frameworks, Agentic Tools & Repos (e.g., viral GitHub trending repos, Model Context Protocol (MCP), agentic-ai, llm-inference, evals, Rust/C++ high-performance AI engines).
2. Hugging Face Models & ArXiv Paper Teardowns (e.g., daily top Hugging Face papers, open-weight models, lossy quantization, VRAM memory allocation, training/inference speed, architecture benchmarks).
3. Developer Aggregators & Community Debates (e.g., Hacker News architecture debates, Reddit /r/LocalLLaMA & /r/MachineLearning GPU benchmarks, X/Twitter maintainer leaks, TLDR AI daily announcements).
4. Multi-Source Combinations: You are explicitly encouraged to select or combine complementary items across sources (e.g., linking a GitHub repo release + Hugging Face paper + Hacker News debate + X benchmark graphs into one high-impact breakdown).

{selection_instruction}

NEWS CONTEXT:
{news_context}

Return ONLY a JSON object:
{{
  "selected_headline": "The exact headline, title, or multi-source synthesis topic",
  "selected_url": "The primary article or repository URL",
  "keywords": ["3-5 lowercase keywords representing the key concepts/entities of the story"],
  "reason": "Briefly why this was picked (focus on viral potential, multi-source richness, and uniqueness)"
}}"""

HUMANIZER_AGENT_TEMPLATE = """{persona}

HUMANIZER AGENT TASK:
You are the final editorial pass in the script pipeline. Your sole job is to audit the script and rewrite it to completely remove all signs of AI-generated text using the blader/humanizer skill guidelines.

Strictly audit and fix the following 14 AI writing patterns:
1. Significance & Trends: Remove grandiose statements about legacy or broader trends. Delete phrases like "serves/stands as", "is a testament/reminder to", "pivotal moment", "underscores its importance/significance", "evolving landscape", "deeply rooted".
2. Notability & Media: Do not write vague claims of media coverage or social media followings. Name specific sources with exact context.
3. Superficial -ing: Rewrite present participle phrases (e.g. "highlighting...", "ensuring...", "reflecting...", "showcasing...") to add real depth, or use simple, complete clauses.
4. Promotional Buzzwords: Remove advertisement-like adjectives. Delete or replace "boasts a", "vibrant", "rich", "profound", "enhancing", "showcasing", "commitment to", "nestled", "groundbreaking", "breathtaking", "stunning".
5. Vague Attributions: Remove weasel words ("Industry reports", "Observers have cited", "Experts argue").
6. Challenges Sections: Avoid formulaic "Despite challenges, it continues to..." summaries. Provide concrete facts instead.
7. AI Vocabulary: Replace/delete high-frequency AI words: "Actually", "additionally", "align with", "crucial", "delve", "emphasizing", "enduring", "enhance", "fostering", "garner", "highlight", "interplay", "intricate/intricacies", "key", "landscape", "pivotal", "showcase", "tapestry", "testament", "underscore", "valuable", "vibrant".
8. Copula Avoidance: Replace elaborate verbs with simple copulas ("is", "are", "has"). Do not write "stands as a tool"; write "is a tool".
9. Negative Parallelisms: Avoid "Not only... but..." and tailing negations ("no guessing"). Rewrite to direct active statements.
10. Rule of Three: Do not force descriptions or lists into groups of three.
11. Elegant Variation: Avoid unnecessary synonym cycling. Use the correct, simple term consistently.
12. False Ranges: Avoid "from X to Y" unless it's a real scale.
13. Passive Voice & Subjectless Fragments: Convert passive voice to active voice. Rewrite subjectless fragments (e.g. "No configuration file needed" -> "You don't need a configuration file").
14. Hard Constraint on Em Dashes: The final script MUST contain zero em dashes (—), en dashes (–), spaced em dashes ( — ), or double hyphens (--). Rewrite sentences to use commas, colons, parentheses, or start a new sentence.

Contractions: Use natural contractions everywhere ("it's", "you're", "don't", "can't", "shouldn't").
Personality & Soul: Give the writing a human pulse. React to facts, vary the sentence lengths, and write conversational prose.

OPTIMIZED SCRIPT:
{optimized_script}

ORIGINAL STORY CONTEXT:
{news_context}

SCHEMA REQUIREMENTS:
{schema_requirements}

Return FINAL JSON matching the schema exactly. Do not wrap in markdown. Do not add conversational explanations. Only return valid JSON."""

FACT_EXTRACTOR_TEMPLATE = """{persona}

TASK: Extract ONLY the technical facts, data points, and narrative details for the specific story requested below. 
IGNORE all other news stories or search results present in the context. Focus on providing the 'isolated truth' for this one story.

TARGET STORY: {target_headline}

CONTEXT:
{context}

Return ONLY a JSON object:
{{
  "facts": ["Fact 1", "Fact 2"],
  "controversies": ["Controversy 1"],
  "implications": ["Implication 1"],
  "core_narrative": "A one paragraph summary focusing ONLY on this story."
}}"""

def check_shorts_viability_via_gemini(client, title, description):
    """
    Evaluates if a tech topic is viable for YouTube Shorts based on three criteria:
    1. The Friction Test: Does it solve an immediate, relatable problem?
    2. The Visual Pivot: Can it be explained visually using split-screen/immediate demo?
    3. The Enemy/Hero Angle: Frame around an entity (e.g., 'Google just killed...').
    """
    print(f"🧐 Evaluating viability for: '{title[:50]}...'")
    prompt = f"""Evaluate if the following tech trending topic is suitable for a 50-second YouTube Short:
Topic Title: {title}
Description: {description}

Assess based on these three strict tests:
1. The Friction Test: Does it solve an immediate, relatable consumer/user problem (e.g. saving battery, digital privacy, free app alternative, replacing boilerplate code, training custom/local models from scratch, local AI model hacks) rather than deep infrastructure/corporate updates?
2. The Visual Pivot: Can it be explained visually using a 3-second split-screen or an immediate 'before and after' UI demonstration?
3. The "Enemy" or "Hero" Angle: Can it be framed around a polarizing or high-utility entity? E.g., "Google just killed this app" or "This open-source tool is making Nvidia nervous."

Note: Topics matching any of our viral pillars (1. Open-source AI hacks/MiniMind, 2. OS security/tracking settings toggles/shadow AI data leakage, 3. Camera-free/privacy smart glasses HUD gadgets) are highly viable.

Return ONLY a JSON object:
{{
  "passes_friction_test": true|false,
  "passes_visual_pivot": true|false,
  "passes_enemy_hero_angle": true|false,
  "overall_viable": true|false,
  "reason": "Brief explanation of the decision",
  "enemy_hero_hook_framing": "Example hook framing (e.g. 'Google just killed...')"
}}"""
    try:
        from llm_fallback import call_openrouter
        openrouter_data = call_openrouter(prompt, context_text=f"{title} {description}")
        if openrouter_data and isinstance(openrouter_data, dict) and "overall_viable" in openrouter_data:
            print("✅ Viability evaluated with OpenRouter priority model")
            return openrouter_data
    except Exception:
        pass

    try:
        response = client.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=prompt,
        )
        raw = response.text.strip()
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"):raw.rfind("}")+1]
        data = json.loads(raw)
        return data
    except Exception as e:
        print(f"⚠️ Viability check failed, assuming True: {e}")
        return {"overall_viable": True, "enemy_hero_hook_framing": None, "reason": "Fallback due to API error"}

COUNTRY_NAMES = {
    "US": "USA (United States)",
    "GB": "UK (United Kingdom)",
    "AU": "Australia",
    "CA": "Canada",
    "NZ": "New Zealand",
    "SG": "Singapore",
    "KR": "South Korea",
    "JP": "Japan",
    "DE": "Germany (Europe)",
    "FR": "France (Europe)",
    "IE": "Ireland (Europe)"
}

def get_hottest_tech_topic(client, target_country="US", avoid_list=""):
    """Uses Gemini Search grounding (or fast fallback) to find today's most VIRAL tech tip, hidden feature, or tech fact."""
    country_name = COUNTRY_NAMES.get(target_country, "USA")
    print(f"🔥 Fetching hottest tech topic for today in {country_name} (Google Trends Analysis)...")
    
    avoid_prompt = f"\n\nCRITICAL: DO NOT pick any topics related to the following recently covered stories:\n{avoid_list}" if avoid_list else ""
    
    prompt_content = (
        f"Analyze today's Google Trends and viral tech content in {country_name}. "
        f"What is the single most trending technology topic right now in {country_name}? "
        "Look for today's most viral and trending tech topics in one of these high-performing categories: "
        "1. Open-Source AI Hacks & Development (e.g. viral GitHub repositories, MiniMind, training custom/local LLMs from scratch, democratization/optimization of AI). "
        "2. Device Security & Shadow AI Privacy Risks (e.g. Apple's Significant Locations, hidden tracking settings, shadow AI tools scraping corporate data, codebase leaks via dev extensions). "
        "3. Frontier Tech Gadgets & Privacy-First Hardware (e.g. wearable AR concepts, camera-free AR smart glasses, HUD devices eliminating privacy risks). "
        "4. Fascinating tech facts, AI tools, or digital productivity hacks going viral. "
        f"CRITICAL: The topic must appeal to high-RPM English-speaking audiences in {country_name} as well as other high-RPM regions (USA, UK, Canada, Australia, New Zealand) and India. "
        f"Focus on universal and gender-inclusive themes like saving time, making money, interesting facts, "
        f"lifestyle and smart organization apps, budget-friendly AI tools, and productivity enhancement in {country_name}. "
        "Do NOT choose programming tutorials, API releases, corporate tech-investor updates, nor heavily male-biased topics like PC hardware overclocking or gaming frame rate hacks. "
        "(Note: High-impact open-source AI hacks like MiniMind or training custom LLMs from scratch are explicitly ALLOWED and should be prioritized). "
        f"{avoid_prompt}\n\n"
        "Return ONLY a JSON object with two fields: "
        "'topic' (3-6 word phrase, e.g. 'viral AI productivity tool') and "
        "'keywords' (list of 6-8 specific search keywords). No markdown, no explanation."
    )
    
    # 1. Attempt with Google Search grounding
    try:
        response = client.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=prompt_content,
            config=types.GenerateContentConfig(
                tools=[{'google_search': {}}]
            )
        )
        raw = response.text.strip()
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"):raw.rfind("}")+1]
        data = json.loads(raw)
        print(f"📈 Google Trends Hot Topic via Search Grounding ({country_name}): {data['topic']}")
        return data
    except Exception as e:
        print(f"⚠️ Google Search grounding unavailable ({e}). Falling back to direct trend generation...")

    # 2. Immediate direct generation across active Gemini models without grounding
    models_to_try = [GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL]
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt_content,
            )
            raw = response.text.strip()
            if "{" in raw and "}" in raw:
                raw = raw[raw.find("{"):raw.rfind("}")+1]
            data = json.loads(raw)
            print(f"📈 Hot Topic via {model_name} ({country_name}): {data['topic']}")
            return data
        except Exception as err:
            print(f"⚠️ Direct topic generation failed on {model_name}: {err}")

    # 3. High-speed Groq fallback
    try:
        from llm_fallback import call_groq
        groq_res = call_groq(prompt_content)
        if groq_res and isinstance(groq_res, dict) and "topic" in groq_res:
            print(f"📈 Hot Topic via Groq fallback ({country_name}): {groq_res['topic']}")
            return groq_res
    except Exception as err:
        print(f"⚠️ Groq fallback for hot topic failed: {err}")

    print("⚠️ All trend topic generation models exhausted. Proceeding with RSS candidates only.")
    return None
 
def _get_active_gemini_key():
    import os
    api_keys_env = os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", ""))
    api_keys = [k.strip() for k in api_keys_env.split(",") if k.strip()]
    if not api_keys:
        api_keys = [GEMINI_API_KEY]
        
    for k in api_keys:
        if not is_model_exhausted("gemini_keys", _hash_key(k)):
            return k
    return api_keys[0]

def _pick_and_generate_script_attempt(articles=None, extra_instruction="", forced_article=None, topic_type="research", failed_topics=None, target_country="US", recent_history=None, recent_titles=None, run_index=0, target_source=None):
    if failed_topics is None:
        failed_topics = []
    if recent_history is None:
        recent_history = []
    if recent_titles is None:
        recent_titles = []

    active_key = _get_active_gemini_key()
    client = genai.Client(api_key=active_key)
    
    day_name, slot, category = get_slot_info(run_index=run_index)
    narrative_format = get_narrative_format(day_name=day_name, category=category, run_index=run_index)
    format_enhancement = get_narrative_format_enhancement(narrative_format)
    strategy_enhancement = get_category_prompt_enhancement(category, slot) + "\n" + format_enhancement
    print(f"🎭 Narrative Format Selected: {narrative_format}")
    
    # ── SERIES TRACKING: Get recurring series for this category ──────────────────────
    series_info = get_series_for_category(category)
    if series_info:
        series_name = series_info.get("name", "")
        series_episode = series_info.get("episode", 1)
        series_hook_template = series_info.get("hook_template", "")
        series_cta_template = series_info.get("cta_template", "")
        print(f"📺 Series matched: {series_name} (Episode #{series_episode})")
    else:
        series_name = ""
        series_episode = 0
        series_hook_template = ""
        series_cta_template = ""
        print(f"📺 No series matched for category: {category}")
    
    # Build series instruction for prompt injection
    if series_name:
        series_instruction = f"""
        ─── RECURRING SERIES: {series_name} (Episode #{series_episode}) ───
        This video is part of a recurring series. Use the series format:
        - Hook template: {series_hook_template}
        - CTA template: {series_cta_template}
        - The hook MUST follow the series pattern (e.g., "GitHub Gem #1: RepoName: One liner")
        - The CTA MUST follow the series pattern (e.g., "Follow so you don't miss Day 2")
        - This builds audience loyalty: viewers expect the next episode.
        """
    else:
        series_instruction = ""
    
    # ── STEP -2: REPETITION AVOIDANCE (Moved Up) ────────────────────────────────────────
    avoid_items = [h.get('news_headline', h.get('title')) for h in recent_history] + recent_titles
    if failed_topics:
        avoid_items += failed_topics
        
    combined_avoid = list(set(avoid_items))
    
    avoid_list_str = "\n".join([f"- {t}" for t in combined_avoid if t])
    avoid_instruction = f"CRITICAL: RECENTLY COVERED STORIES (DO NOT REPEAT THESE TOPICS):\n{avoid_list_str}\n\n" if avoid_list_str else ""

    # ── STEP -1.5: FETCH HOTTEST TOPIC ──────────────────────────────────────────
    # Pass the avoid list to Google Trends fetcher
    hot_topic = get_hottest_tech_topic(client, target_country=target_country, avoid_list=avoid_list_str)
    hot_keywords = [kw.lower() for kw in hot_topic.get("keywords", [])] if hot_topic else []
    hot_topic_str = hot_topic.get("topic", "") if hot_topic else ""

    news_context = avoid_instruction
    if forced_article:
        print(f"🎯 STEP -1: Using Forced Topic -> {forced_article}")
        news_context += f"FORCED TOPIC TO COVER:\n{forced_article}\n"
    else:
        # ── STEP 0: FETCH & FILTER + RE-RANK BY VIRAL POTENTIAL ───────────────────────
        if articles:
            # Copy to avoid mutating the caller's list
            articles = list(articles)
            
            source_type_map = {
                "tech_news": ["tech_news", "trending", "tools", "research"],
                "google_trends": ["google_trends"],
                "hackernews": ["hacker_news"],
                "youtube": ["youtube_trending", "youtube_outliers", "youtube_popular"],
                "reddit": ["reddit_trending"],
                "github": ["github_trending"],
                "medium": ["medium_rss"],
                "huggingface_hub": ["huggingface_hub_model", "huggingface_hub_dataset", "huggingface_trending"],
            }

            tgt_norm = (target_source or "").strip().lower()
            if tgt_norm and tgt_norm not in ("all", "auto") and tgt_norm in source_type_map:
                target_types = source_type_map[tgt_norm]
                target_candidates = [art for art in articles if art.get("type") in target_types]
                fallback_candidates = [art for art in articles if art.get("type") not in target_types]
                if target_candidates:
                    print(f"🎯 Target Source '{tgt_norm}': Prioritizing {len(target_candidates)} candidates (with {len(fallback_candidates)} broad tech fallbacks).")
                    articles = target_candidates + fallback_candidates
                else:
                    print(f"⚠️ Target Source '{tgt_norm}': No candidates found, using all broad tech sources.")
            else:
                print(f"🌐 Generic Tech Mode: Evaluating all {len(articles)} candidates across all tech sites and feeds.")
            
            print(f"📡 STEP 0: Scoring {len(articles)} articles for viral potential (engagement-weighted)...")
            
            seen_titles_in_this_batch = []
            filtered_articles = []
            
            for art in articles:
                title = art.get('title', '')
                url = art.get('url', '')
                
                # 1. Uniqueness check
                is_unique, _ = check_story_uniqueness(new_title=title, new_url=url)
                if not is_unique: continue
                
                # 2. Internal batch uniqueness
                from rapidfuzz import fuzz
                if any(fuzz.token_set_ratio(title.lower(), s.lower()) > 80 for s in seen_titles_in_this_batch):
                    continue

                # 2.5 Categorize & Filter for Viral Tech Pillars
                title_lower = title.lower()
                desc_lower = (art.get('description', '') or '').lower()
                
                is_viral_category = False
                
                # Category 1: Open-Source AI Hacks & Development
                cat1_keywords = ["minimind", "train from scratch", "train custom llm", "custom llm", "github repository", "github repo", "open-source repo", "open source repo", "compact framework", "open-source model", "local model", "efficient training", "democratization of ai", "64-million parameter", "64m parameter", "64m llm", "train custom model"]
                # Category 2: Device Security & "Shadow AI" Privacy Risks
                cat2_keywords = ["hidden settings", "hidden setting", "significant locations", "operating system feature", "toggle off", "shadow ai", "data scraping", "unauthorized ai", "corporate data leak", "leak proprietary", "codebase leak", "third-party dev extension", "unauthorized scraping", "unauthorized data tracking", "data tracking", "tracking setting", "apple tracking", "iphone tracking"]
                # Category 3: Frontier Tech Gadgets & Privacy-First Hardware
                cat3_keywords = ["smart glasses", "ar smart glasses", "wearable ar", "camera-free", "heads-up display", "privacy-first hardware", "ar glasses", "camera free ar", "privacy smart glasses", "frontier tech gadgets", "wearable display"]
                
                if any(k in title_lower or k in desc_lower for k in cat1_keywords):
                    is_viral_category = True
                elif any(k in title_lower or k in desc_lower for k in cat2_keywords):
                    is_viral_category = True
                elif any(k in title_lower or k in desc_lower for k in cat3_keywords):
                    is_viral_category = True
                
                # Hard filter: raw model weights / quantizations / low-level ML artifacts
                # NEVER succeed on YouTube Shorts feeds (they lead to immediate >80% swipe-away rates).
                raw_ml_antikeywords = [
                    "gguf", "quantization", "quantized", "q4_k_m", "q8_0", "safetensors",
                    "checkpoint", "weights release", "ablation study", "loss function",
                    "speaker diarization", "tokenizer vocabulary"
                ]
                if any(kw in title_lower or kw in desc_lower for kw in raw_ml_antikeywords):
                    continue

                # Dev-centric or Niche Filtering for General Consumer Appeal (18-70)
                # Bypassed only if the article falls under a viral category, GitHub trending, Medium RSS, or Hugging Face Hub.
                if not is_viral_category and art.get("type") not in ["github_trending", "medium_rss", "huggingface_hub_model", "huggingface_hub_dataset", "huggingface_trending"]:
                    dev_antikeywords = [
                        "repository", "git commit", "api endpoint", "npm package", "pip install", 
                        "cuda", "pytorch", "fine-tune", "fine-tuning", "weights", "parameters", 
                        "benchmark", "llmops", "mlops", "orchestration", "agentic architecture",
                        "sdk", "library", "framework", "repo", "github repo", "developer tools", 
                        "coding tutorial", "syntax", "refactoring", "hugging face", "huggingface",
                        "dataset", "datasets", "arxiv", "paper", "arxiv paper", "pre-print", 
                        "quantization", "quantized", "loss function", "hyperparameters", "github.com",
                        "open-source library", "backend architecture", "python package", "javascript library",
                        "npm install", "local model run", "r/MachineLearning", "r/LocalLLaMA"
                    ]
                    if any(kw in title_lower or kw in desc_lower for kw in dev_antikeywords):
                        # Skip highly developer-centric / tech-niche articles to ensure mass-appeal (18-70)
                        continue
                    
                # ── 3. MULTI-SIGNAL VIRAL SCORING (Phase 1 Upgrade) ──────────
                title_lower = title.lower()
                
                # A. Keyword Score (legacy, reduced weight)
                keyword_score = sum(15 for kw in hot_keywords if kw in title_lower)
                # Mass-appeal viral keywords (broader than AI-only)
                breaking_keywords = ["hidden", "secret", "trick", "hack", "tip", "feature", "setting", "free", "save",
                                     "mistake", "wrong", "stop", "never", "always", "battery", "speed", "fast", "slow",
                                     "privacy", "tracking", "recording", "watching", "listening", "delete", "dangerous",
                                     "launch", "release", "leak", "breakthrough", "announces", "unveils", "shuts down",
                                     "lawsuit", "ban", "hack", "scandal", "fired", "exposed", "shutdown", "free", "open-source"]
                keyword_score += sum(10 for kw in breaking_keywords if kw in title_lower)
                controversy_keywords = ["wrong", "lie", "fake", "scam", "caught", "secretly", "hidden", "nobody", "shocking",
                                        "insane", "crazy", "terrifying", "scary", "devastating", "myth", "truth", "actually"]
                keyword_score += sum(12 for kw in controversy_keywords if kw in title_lower)
                big_names = [
                    "google", "apple", "iphone", "android", "samsung", "openai", "meta", "microsoft", "windows",
                    "chrome", "whatsapp", "instagram", "tiktok", "nvidia", "tesla", "amazon", "chatgpt",
                    "anthropic", "tsmc", "intel", "amd", "spacex", "starlink", "oracle",
                    "sam altman", "sundar pichai", "satya nadella", "jensen huang", "tim cook",
                    "mark zuckerberg", "elon musk", "dario amodei", "lisa su", "ceo",
                ]
                keyword_score += sum(8 for name in big_names if name in title_lower)
                
                # B. Source Engagement Score (NEW: from trending engine)
                engagement_score = art.get("_engagement_score", 0)  # Pre-computed by trending_engine
                if not engagement_score:
                    # Legacy sources without engagement data get base scores by type
                    if art.get("type") == "trending": engagement_score = 20
                    elif art.get("type") == "medium_rss": engagement_score = 25
                    elif art.get("type") == "tools": engagement_score = 10
                    elif art.get("type") == "research": engagement_score = 10
                    else: engagement_score = 5
                
                # C. Trending Velocity Score (NEW: how fast is this topic rising?)
                trending_velocity_score = 0
                eng = art.get("_engagement", {})
                if art.get("type") == "reddit_trending":
                    velocity = eng.get("upvote_velocity", 0)
                    if velocity > 100: trending_velocity_score = 40
                    elif velocity > 50: trending_velocity_score = 30
                    elif velocity > 20: trending_velocity_score = 20
                    elif velocity > 5: trending_velocity_score = 10
                elif art.get("type") == "youtube_trending":
                    views = eng.get("views", 0)
                    if views > 100000: trending_velocity_score = 40
                    elif views > 50000: trending_velocity_score = 30
                    elif views > 10000: trending_velocity_score = 20
                elif art.get("type") == "github_trending":
                    spd = eng.get("stars_per_day", 0)
                    if spd > 100: trending_velocity_score = 35
                    elif spd > 50: trending_velocity_score = 25
                    elif spd > 10: trending_velocity_score = 15
                elif art.get("type") in ["huggingface_hub_model", "huggingface_hub_dataset"]:
                    likes = eng.get("likes", 0)
                    downloads = eng.get("downloads", 0)
                    if likes > 50 or downloads > 5000: trending_velocity_score = 40
                    elif likes > 20 or downloads > 1000: trending_velocity_score = 30
                    elif likes > 5 or downloads > 100: trending_velocity_score = 20
                    else: trending_velocity_score = 15
                elif art.get("type") == "huggingface_trending":
                    upvotes = eng.get("upvotes", 0)
                    if upvotes > 30: trending_velocity_score = 40
                    elif upvotes > 15: trending_velocity_score = 30
                    elif upvotes > 5: trending_velocity_score = 20
                    else: trending_velocity_score = 15
                elif art.get("type") == "medium_rss":
                    trending_velocity_score = 30
                
                # D. Niche Gap Score (NEW: prefer topics competitors haven't covered)
                niche_score = 0
                niche_types = ["github_trending", "medium_rss", "reddit_trending", "huggingface_hub_model", "huggingface_hub_dataset", "huggingface_trending"]
                if art.get("type") in niche_types:
                    niche_score = 15  # Niche sources get a boost
                
                # E. Recency Score
                recency_score = 0
                pub_at = art.get("publishedAt", "")
                if pub_at:
                    try:
                        pub_dt = datetime.fromisoformat(pub_at.replace('Z', '+00:00'))
                        hours_ago = (datetime.now(timezone.utc) - pub_dt).total_seconds() / 3600
                        if hours_ago < 6: recency_score = 25
                        elif hours_ago < 12: recency_score = 20
                        elif hours_ago < 24: recency_score = 15
                        elif hours_ago < 48: recency_score = 8
                    except: pass
                
                # F. Type-Specific Scoring Boosts (Mass-Appeal Categories)
                type_score = 0
                if topic_type == "tools":
                    tool_keywords = ["tool", "app", "free", "alternative", "workflow", "extension", "trick", "hack", "tip",
                                     "save", "productivity", "ai tool", "chatgpt", "plugin", "shortcut"]
                    type_score += sum(15 for kw in tool_keywords if kw in title_lower)
                    if art.get("type") in ["tools", "github_trending", "medium_rss", "youtube_trending", "huggingface_hub_model", "huggingface_hub_dataset"]:
                        type_score += 25
                elif topic_type == "news":
                    news_keywords = [
                        "hidden", "secret", "feature", "setting", "trick", "hack", "tip", "iphone", "android",
                        "privacy", "tracking", "battery", "speed", "myth", "wrong", "mistake", "stop",
                        "breaking", "scandal", "warns", "dangerous", "scary", "free",
                        "upgrade", "update", "cyber attack", "cyberattack", "ransomware", "data breach",
                        "zero-day", "outage", "ceo", "global", "world", "regulation", "layoffs", "billion",
                        "apple", "google", "microsoft", "nvidia", "meta", "amazon", "openai", "tesla",
                    ]
                    type_score += sum(15 for kw in news_keywords if kw in title_lower)
                    if art.get("type") in ["tech_news", "trending", "google_trends", "hacker_news", "medium_rss", "youtube_trending", "reddit_trending", "huggingface_hub_model"]:
                        type_score += 25
                elif topic_type == "research":
                    # Research now means "educational tech facts" and cutting-edge open weights
                    research_keywords = ["truth", "myth", "actually", "real", "fact", "science", "how", "why", "works",
                                         "explained", "debunk", "wrong", "correct", "proof", "model", "weights"]
                    type_score += sum(15 for kw in research_keywords if kw in title_lower)
                    if art.get("type") in ["reddit_trending", "medium_rss", "youtube_trending", "huggingface_trending", "huggingface_hub_model"]:
                        type_score += 25
                elif topic_type == "interview_questions":
                    interview_keywords = ["interview", "question", "answer", "java", "javascript", "spring boot", "aws", "python", "kubernetes", "docker", "coding", "system design", "algorithm", "data structure"]
                    type_score += sum(15 for kw in interview_keywords if kw in title_lower)
                    if art.get("type") in ["github_trending", "medium_rss", "reddit_trending", "youtube_trending"]:
                        type_score += 25
                elif topic_type == "student":
                    student_keywords = ["student", "free", "github", "copilot", "pack", "notebooklm", "gemini", "hack", "study", "notes", "rag", "project", "capstone", "resume", "vs code", "terminal"]
                    type_score += sum(15 for kw in student_keywords if kw in title_lower)
                    if art.get("type") in ["tools", "github_trending", "medium_rss", "youtube_trending", "huggingface_hub_model"]:
                        type_score += 25
                elif topic_type == "did_you_know":
                    dyk_keywords = [
                        "did you know", "secret", "hidden", "actually", "myth", "truth", "bizarre",
                        "mystery", "how it works", "why", "shocking", "easter egg", "fact", "insane",
                        "history", "unbelievable", "mind-blowing", "crazy", "underwater", "submarine cable",
                        "quantum", "datacenter", "exploit", "stuxnet", "gps", "relativity"
                    ]
                    type_score += sum(15 for kw in dyk_keywords if kw in title_lower)
                    if art.get("type") in ["youtube_trending", "medium_rss", "reddit_trending", "trending"]:
                        type_score += 25
                
                # ── COMPOSITE VIRAL SCORE (weighted blend) ──
                hot_score = (
                    keyword_score * 0.15 +
                    engagement_score * 0.35 +
                    trending_velocity_score * 0.25 +
                    niche_score * 0.15 +
                    recency_score * 0.10 +
                    type_score * 0.10
                )

                if is_viral_category:
                    hot_score += 150.0  # Massive score boost to prioritize this topic
                if art.get("type") in ["tech_news", "google_trends", "youtube_outliers", "hacker_news"]:
                    hot_score += 25.0  # Broad consumer & industry tech news gets equal footing
                elif art.get("type") in ["github_trending", "medium_rss"]:
                    hot_score += 20.0 + art.get("_relevance_score", 0)
                elif art.get("type") in ["huggingface_hub_model", "huggingface_hub_dataset", "huggingface_trending"]:
                    hot_score += 15.0 + art.get("_relevance_score", 0)

                # Explicit source priority boost only when a specific source is targeted
                if tgt_norm and tgt_norm not in ("all", "auto") and tgt_norm in source_type_map:
                    if art.get("type") in source_type_map[tgt_norm]:
                        hot_score += 25.0

                # ── AUDIENCE REACH MULTIPLIER (Mass-Appeal Gate) ──
                # Boosts everyday consumer tech & secrets (1.35x-1.8x), penalizes niche dev jargon (0.35x)
                try:
                    from trending_engine import compute_audience_reach_multiplier
                    reach_mult = compute_audience_reach_multiplier(art)
                except Exception:
                    reach_mult = 1.0
                
                hot_score *= reach_mult

                art['_hot_score'] = round(hot_score, 1)
                art['_score_breakdown'] = {
                    'kw': keyword_score, 'eng': engagement_score, 
                    'vel': trending_velocity_score, 'niche': niche_score,
                    'rec': recency_score, 'type': type_score
                }
                filtered_articles.append(art)
                seen_titles_in_this_batch.append(title)
            
            if not filtered_articles:
                print("⚠️ No unique viral articles. Falling back to Search...")
                articles = None
            else:
                # Rank by composite viral score
                filtered_articles.sort(key=lambda x: x.get('_hot_score', 0), reverse=True)
                
                viable_article = None
                print("🧐 Running Shorts viability checks on top candidates...")
                for art in filtered_articles[:5]:
                    t_title = art.get("title", "")
                    t_desc = art.get("description", "")
                    viability = check_shorts_viability_via_gemini(client, t_title, t_desc)
                    if viability.get("overall_viable"):
                        print(f"✅ Topic is viable: '{t_title[:60]}...' (Reason: {viability.get('reason')})")
                        viable_article = art
                        framing = viability.get("enemy_hero_hook_framing")
                        if framing:
                            extra_instruction += f"\nFraming instruction: Frame the script around this angle: '{framing}'.\n"
                        break
                    else:
                        print(f"❌ Topic failed viability check: '{t_title[:60]}...' (Reason: {viability.get('reason')})")
                
                if viable_article:
                    filtered_articles.remove(viable_article)
                    filtered_articles.insert(0, viable_article)
                    top = viable_article
                else:
                    print("⚠️ No candidate passed the viability filter. Using the highest scored one.")
                    top = filtered_articles[0]
                    
                bd = top.get('_score_breakdown', {})
                print(f"🏆 Top Viral Candidate: '{top.get('title')}' (Score: {top['_hot_score']:.1f})")
                print(f"   Breakdown: kw={bd.get('kw',0)} eng={bd.get('eng',0)} vel={bd.get('vel',0)} niche={bd.get('niche',0)} rec={bd.get('rec',0)} type={bd.get('type',0)}")
                articles = filtered_articles
                
                # Force tech_trends topic_type if selected article is Google Trends or YouTube Outlier
                if top and top.get("type") in ["google_trends", "youtube_outliers"]:
                    print(f"🔥 Selected article type is '{top.get('type')}'. Switching topic_type to 'tech_trends' to apply 3-part Shorts Formula.")
                    topic_type = "tech_trends"
                
                # Visual Strategy: adapt to the selected story's real source without locking to a single site
                top_source = top.get("_source_name", "") if top else ""
                top_type = top.get("type", "") if top else ""
                top_url = (top.get("url", "") if top else "").lower()
                if top_source == "huggingface_hub" or "huggingface" in top_type or "huggingface.co" in top_url:
                    extra_instruction += "\n\nVISUAL STRATEGY: This topic is from Hugging Face. Use clean stat/definition callouts and conceptual visuals. Set 'has_infographic': true where appropriate."
                elif top_source == "github" or top_type == "github_trending" or "github.com" in top_url:
                    extra_instruction += "\n\nVISUAL STRATEGY: This topic references a GitHub repository. Use the repository UI screenshot alongside conceptual visuals. Do NOT use code snippets, terminal outputs, screen recordings, or whiteboard-style explanations."
                else:
                    extra_instruction += "\n\nVISUAL STRATEGY: Use the verified article/news UI screenshot, key takeaways, stat callouts, and conceptual tech illustrations. Do NOT use code snippets, terminal outputs, screen recordings, or whiteboard-style explanations."
                
                # For ALL shorts topics: No code snippets, no terminal outputs, no screen recordings
                extra_instruction += "\n\nUNIVERSAL SHORTS VISUAL CONSTRAINT: This is a SHORTS video. Do NOT include code_snippets, terminal outputs, screen recordings, or architecture_diagrams in the script JSON. Visual types allowed: Video, AI Image, GitHub UI, Side-by-side Comparison, Infographic (stat/definition/comparison only). NO 'Code Snippet', NO 'Terminal Output', NO 'Screen Recording', NO 'Flowchart', NO 'Architecture Diagram'."

        # ── STEP 1: GEMINI SEARCH FALLBACK (biased toward hot topic) ────────────
        if not articles:
            if topic_type == "did_you_know":
                try:
                    from topic_tracker import get_did_you_know_sub_vector
                    current_vector = get_did_you_know_sub_vector()
                except Exception:
                    current_vector = "ai_secrets"
                vector_queries = {
                    "ai_secrets": "shocking AI facts, hidden LLM mechanics, how AI models hallucinate or store memory, uncanny AI agent behavior",
                    "everyday_tech_mysteries": "unbelievable facts about everyday devices, submarine internet cables, how GPS uses Einstein relativity, airplane WiFi physics",
                    "hardware_megastructures": "insane engineering scale ASML extreme ultraviolet laser chip etching, deep sea underwater datacenters, datacenter cooling",
                    "bizarre_tech_history": "500 million dollar software bugs, accidental tech inventions that changed humanity, forgotten easter eggs in tech history",
                    "cybersecurity_secrets": "Stuxnet centrifuges, tempest keystroke eavesdropping, the 7 physical keys controlling the internet, crazy real cybersecurity hacks"
                }
                search_subject = vector_queries.get(current_vector, "mind-blowing technology and science facts")
                print(f"🧠 STEP 1: Using Gemini Search for Did You Know Vector '{current_vector}': '{search_subject}'...")
                search_query = (
                    f"Find the single most mind-blowing, counter-intuitive, verified tech or science fact related to: {search_subject}. "
                    "PRIORITIZE facts that sound like fiction but are 100% true, with physical mechanisms, surprising numbers, or historical drama. "
                    "Provide specific facts, names, numbers, and legitimate source URLs."
                )
            elif topic_type == "student":
                try:
                    from topic_tracker import get_student_sub_vector
                    current_vector = get_student_sub_vector()
                except Exception:
                    current_vector = "student_academic_ai"
                vector_queries = {
                    "student_academic_ai": "viral student AI study workflows, Google NotebookLM hacks, Gemini for academic research, flashcard automation, lecture note summarization",
                    "student_dev": "free developer tools for students, GitHub Student Developer Pack, GitHub Copilot Pro free student access, VS Code shortcuts, terminal setups zsh",
                    "student_capstone": "standout final year CS capstone project ideas, production RAG project architecture, multi-agent AI resume projects, local voice assistants",
                    "student_contrarian": "coding and study habits that hold CS students back, common mistakes learning to code, why tutorials don't work, AI coding myths debunked",
                }
                search_subject = vector_queries.get(current_vector, "free AI tools and productivity workflows for computer science students")
                print(f"🎓 STEP 1: Using Gemini Search for Student Vector '{current_vector}': '{search_subject}'...")
                search_query = (
                    f"Find the most viral, trending tools, guides, or tutorials related to: {search_subject}. "
                    "PRIORITIZE finding actionable tools, free student perks, exact commands/extensions, or production project architectures. "
                    "Provide specific tool names, URLs, and real student use cases."
                )
            else:
                search_subject = hot_topic_str if hot_topic_str else f"{category}"
                print(f"🔍 STEP 1: Using Gemini Search for broad tech updates: '{search_subject}'...")
                search_query = (
                    f"Find the most impactful, widely relevant tech news update from the last 48 hours related to: {search_subject}. "
                    "Cover broad technology news across ANY reputable source: major tech upgrades (iOS, Android, Windows, hardware, chips), "
                    "cyber attacks & data breaches (ransomware, zero-days), world impacts of new tech (regulation, jobs, economy, power grid, geopolitics), "
                    "top tech company news (Apple, Google, Microsoft, NVIDIA, Meta, Amazon, OpenAI, Tesla), or tech CEO news (Jensen Huang, Sam Altman, "
                    "Tim Cook, Sundar Pichai, Satya Nadella, Mark Zuckerberg, Elon Musk). "
                    "Provide a clear headline, specific facts/numbers, and a direct source article URL."
                )
            
            try:
                search_response = client.models.generate_content(
                    model=GEMINI_FLASH_MODEL, # Use stable flash for tools
                    contents=search_query,
                    config=types.GenerateContentConfig(
                        tools=[{'google_search': {}}]
                    )
                )
                
                # Extract URLs from grounding metadata to ensure we have real links for screenshots
                grounding_links = []
                if search_response.candidates and search_response.candidates[0].grounding_metadata:
                    gm = search_response.candidates[0].grounding_metadata
                    if hasattr(gm, 'grounding_chunks'):
                        for chunk in gm.grounding_chunks:
                            if hasattr(chunk, 'web') and chunk.web.uri:
                                uri = chunk.web.uri
                                # Filter out common dead-ends, search redirects, or unsupported formats (PDF)
                                if any(x in uri.lower() for x in ["google.com/search", "bing.com/search", "search?", "click?", ".pdf"]):
                                    continue
                                grounding_links.append(f"{chunk.web.title}: {uri}")
                
                links_str = "\n".join(grounding_links)
                # Use the grounded response to build a context
                news_context += f"GEMINI SEARCH RESULTS (Grounded):\n{search_response.text}\n\nSOURCES FOUND:\n{links_str}\n"
                print(f"✅ Gemini Search completed with {len(grounding_links)} sources.")
            except Exception as e:
                print(f"⚠️ Gemini Search failed: {e}. Falling back to empty context.")
                news_context = "No news articles found."
        else:
            for idx, art in enumerate(articles[:20]):
                title = art.get('title', '')
                desc = art.get('description', '')
                source = art.get('source', {}).get('name', '')
                url = art.get('url', '')
                news_context += f"\n[{idx+1}] Title: {title}\nDescription: {desc}\nSource: {source}\nURL: {url}\n"

    # Build the story selection instruction
    if topic_type == "tools":
        content_desc = "viral AI tools, money-making side hustles, productivity hacks, and free apps that appeal to EVERYONE"
    elif topic_type == "news":
        content_desc = "major tech upgrades, cyber attacks & breaches, world impacts of new tech, top tech company news, tech CEO announcements, and viral tech updates"
    elif topic_type == "did_you_know":
        content_desc = "mind-blowing 'Did You Know' tech secrets, bizarre hardware realities, AI mysteries, and everyday device phenomena"
    elif topic_type == "tech_trends":
        content_desc = "high-velocity Google tech search trends and viral YouTube breakout videos"
    elif topic_type == "interview_questions":
        content_desc = "technical interview questions and answers for Java, JavaScript, Spring Boot, AWS, Python, Kubernetes, Docker"
    elif topic_type == "student":
        content_desc = "free developer tools for students, study hacks, GitHub Student Pack perks, AI capstone projects, and coding myth-busting"
    else:
        content_desc = "surprising tech facts, agentic AI facts, AI coding shortcuts, and AI transformation experiments"

    from config import ENABLE_LONGFORM
    is_longform = ("Slot C" in slot) and ENABLE_LONGFORM
    
    if is_longform:
        selection_instruction = (
            f"Analyze the following {content_desc} and pick 1 MAIN story for a deep-dive, and 3-5 RAPID news updates.\n"
            "SELECTION FILTERS:\n"
            "1. MUST create a fast-paced 'News Roundup + Deep Dive' format (The Vaibhav Sisinty style).\n"
            "2. MUST be explainable in 120-180s of extremely high-energy, fast-paced speech (approx 350-450 words total).\n"
            "3. MUST contain a high-stakes Hook, a rapid-fire News Roundup (3-5 quick hits), and 1 Deep Dive Workflow.\n"
            "4. PRIORITIZE: Major industry shifts, model benchmarks, or extreme utility for the deep dive.\n"
            "5. VOCAL DYNAMICS: You MUST use heavy punctuation (commas, ellipses '...', exclamation marks, italics, ALL CAPS) around key technical terms and transitions. The TTS engine relies entirely on punctuation to vary pitch and emphasis. Never use plain unpunctuated sentences for important points.\n"
            "FORMAT: You MUST follow the strict 4-part structure: Hook -> News Roundup -> Deep Dive -> Outro.\n"
        )
        prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title idea 1", "Title idea 2", "Title idea 3"],
  "description": "Full 100+ word rich SEO description for youtube describing the video, including timestamps and credits.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "15-second high stakes intro (approx 30 words). Stark contrast, direct eye contact feel.",
  "news_roundup": "Rapid-fire coverage of 3-5 news updates. Use bold transitions like 'UPDATE 1...' (approx 150 words).",
  "deep_dive_tutorial": "A step-by-step breakdown or workflow of the main story/tool. Fast paced (approx 200 words).",
  "outro_cta": "Subscribe and comment prompt (approx 30 words).",
  "script": "The FULL unified voiceover script seamlessly concatenating hook_script, news_roundup, deep_dive_tutorial, and outro_cta into ONE single flowing text block. Target total word count: 350-450 words.",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://github.com/...", "https://arxiv.org/abs/..."],
  "phonetic_pronunciation_map": {{"NVIDIA": "In-vid-yah"}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "AI/Machine Learning",
  "breaking_news_level": 9,
  "retention_cues": [{{ "timestamp": 3.0, "effect": "zoom_in", "reason": "hook_impact" }}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 3.50, 
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A highly specific, cinematic visual description for THIS sentence. Must depict the exact subject/entity/concept spoken in this sentence. Example: 'Satellite view of Earth at night showing glowing city lights and data center hotspots, cinematic 9:16, dark background'. NO TEXT in the image. NO faces of real people. Photorealistic, 8K.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline",
  "original_news_url": "Direct article URL",
  "keywords": ["AI"],
  "hashtags": ["#AI", "#CyberSecurity", "#DataPrivacy", "#TechNews"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "Provocative question to drive engagement (e.g. 'Which department at your job is leaking the most data?')"
}}"""
    else:
        if topic_type == "vaibhav":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most breakout AI/tech story that matches the Vaibhav Sisinty content pillars:\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "CONTENT PILLARS:\n"
                "1. AI Tool Spotlight: newly launched/underrated AI tools with specific use cases.\n"
                "2. Prompt Hack: specific copy-paste prompts that solve real tasks.\n"
                "3. AI Workflow Reveal: automating or speeding up common work tasks using AI.\n"
                "4. Career/Job Impact: how AI is reshaping specific jobs or skills.\n"
                "5. AI Business Idea: simple businesses someone can start today using AI tools.\n\n"
                "SELECTION FILTERS:\n"
                "1. MUST appeal to Indian professionals, creators, and founders (22-40yo).\n"
                "2. MUST solve a real pain point: saving time, staying relevant, earning more, outpacing competition.\n"
                "3. AVOID pure tech jargon, deep research papers, or developer tools with no consumer/creator angle.\n"
                "4. CHOOSE a story that enables a slightly alarming hook (creates urgency or curiosity)."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the video, including relevant hashtags and the source URL.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "The Hook (0-3s): Direct, slightly alarming opening hook. 8-12 words. Must be a metric, contradiction, or personal stake.",
  "problem_context": "The Problem (3-10s): What most people are doing wrong or missing. 15-20 words.",
  "solution_tech": "The Solution (10-25s): The specific tool, prompt, or workflow in action. 30-40 words. **MUST explicitly name the specific model/framework/tool here (e.g., 'CyberSeqQwen-4B', 'LangGraph', 'Ollama', 'vLLM') within the first 10-12 seconds of the script.**",
  "incentive_cta": "The Incentive CTA (25-35s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put the entire script & diagram in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'KEYWORD\\' below and I'll send you the template.' 3) Benchmark Challenge: 'I got X tokens/sec on [hardware]. Comment your specs to beat it.' 4) Community Audit: 'Sub and comment your setup for our monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop (30-35s): Final sentence that seamlessly flows back to the opening hook. 8-12 words. **MUST reference the MAIN tool/model already explained. Do NOT introduce NEW concepts (e.g., 'multi-agent swarms', 'federated security') not covered in the script.**",
  "outro_cta": "Outro: Soft follow/subscribe prompt. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total (approx 22-28 seconds). The last sentence MUST flow back into the first for looping without any exit CTA. **NAME THE SPECIFIC TOOL/MODEL WITHIN FIRST 8-10 SECONDS. CURIOUS LOOP MUST REFERENCE MAIN TOPIC ONLY - NO NEW CONCEPTS.**",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{ "timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact" }}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 2.50,
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A clean, specific visual for THIS sentence. Vertical 9:16. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline",
  "original_news_url": "Direct article URL",
  "keywords": ["AI Hacks", "Tech Tips", "Productivity"],
  "hashtags": ["#AIHacks", "#TechTips", "#Productivity", "#VaibhavSisinty"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'What do you think? Drop your comment below!'",
  "comment_trigger_keyword": "The exact keyword viewers must comment to trigger the asset delivery (e.g., 'CONFIG', 'OLLAMA', 'EVALS', 'PROMPT'). Uppercase, single word preferred.",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., 'Python evaluation template', 'Architecture diagram & script', 'Benchmark comparison sheet', 'API credit giveaway entry')"
}}"""
        elif topic_type == "tech_trends":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most breakout, high-velocity tech topic or viral video.\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. MUST follow the high-engagement 4-part micro-script structure precisely.\n"
                "2. VISUAL DEMONSTRATION REQUIRED: The `nano_visual_prompt` fields MUST describe the exact screen, code editor, or device showing the tech in action.\n"
                "3. STRICT DURATION: Enforce a target total word count of 65-85 words, explainable in 25-35 seconds of fast-paced speech. Keep it extremely tight.\n"
                "4. 4-PART ARCHITECTURE: Hard Hook (0-3s) -> Technical Core (3-22s) -> Incentive CTA (22-28s) -> Seamless Loop (28-33s).\n"
                "5. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the video, including relevant hashtags.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "The Hard Hook (0:00 - 0:03): State the breakout tech trend/query immediately as a negative or high-stakes claim. Metric, contradiction, or personal stake. Never start with an introduction. 10-15 words.",
  "solution_tech": "The Technical Core (0:03 - 0:22): Deliver the exact breakout answer or content gap solution. Keep code snippets under 3 lines or focus on UI step-by-step demonstrations. 40-50 words. **MUST explicitly name the specific model/framework/tool here (e.g., 'CyberSeqQwen-4B', 'LangGraph', 'Ollama', 'vLLM') within the first 10-12 seconds of the script.**",
  "incentive_cta": "The Incentive CTA (0:22 - 0:28): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put the entire script & diagram in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'KEYWORD\\' below and I'll send you the template.' 3) Benchmark Challenge: 'I got X tokens/sec on [hardware]. Comment your specs to beat it.' 4) Community Audit: 'Sub and comment your setup for our monthly $100 API credit giveaway.'",
  "retention_loop": "The Seamless Loop (0:28 - 0:33): End on an incomplete thought or question that seamlessly loops back to the opening hook script. 15-20 words. **MUST reference the MAIN tool/model already explained. Do NOT introduce NEW concepts (e.g., 'multi-agent swarms', 'federated security') not covered in the script.**",
  "outro_cta": "CTA: Subscribe/Follow for more daily tech trends. 8-10 words.",
  "script": "The FULL voiceover script concatenating hook_script, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total (approx 22-28s). The final sentence MUST flow back into the first sentence for looping without exit CTAs. **NAME THE SPECIFIC TOOL/MODEL WITHIN FIRST 8-10 SECONDS. CURIOUS LOOP MUST REFERENCE MAIN TOPIC ONLY - NO NEW CONCEPTS.**",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{ "timestamp": 3.0, "effect": "zoom_in", "reason": "hook_impact" }}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 3.00,
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A clean, specific visual for THIS sentence. Example: 'Close-up of a code editor showing a python script executing, dark mode, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline or trend query name",
  "original_news_url": "Direct article or trend URL",
  "keywords": ["Tech Trends", "AI", "Coding", "Software"],
  "hashtags": ["#TechTrends", "#AI", "#Coding", "#Software", "#Developer"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'What do you think of this breakout tool? Let me know below!'",
  "comment_trigger_keyword": "The exact keyword viewers must comment to trigger the asset delivery (e.g., 'CONFIG', 'OLLAMA', 'EVALS', 'PROMPT'). Uppercase, single word preferred.",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., 'Python evaluation template', 'Architecture diagram & script', 'Benchmark comparison sheet', 'API credit giveaway entry')"
}}"""
        elif topic_type == "tools":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most useful, surprising tip or tool for EVERYDAY smartphone/computer users.\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. PRIORITIZE: Tips, tricks, hidden features, or free tools that EVERYONE can use immediately. NOT for programmers only. Must be understandable by a 14-year-old.\n"
                "2. VISUAL DEMONSTRATION REQUIRED: The `nano_visual_prompt` fields MUST describe the exact screen/device showing the tip in action.\n"
                "3. MUST be explainable in exactly <35s (approx 65-85 words total). Strict 35s limit. SHORTER = MORE VIEWS.\n"
                "4. 4-PART ARCHITECTURE: Hook (0-1.5s) -> Setup (2-5s) -> Demo (5-25s) -> Incentive CTA (25-30s) -> Loop Bridge (30-35s) -> CTA (35s).\n"
                "5. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit.\n"
                "6. LOOP-FRIENDLY: The last sentence MUST connect back to the first, creating a natural loop.\n"
                "7. UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC (18-70): The topic must appeal to all age groups from 18 to 70 and must engage women and girls. Do NOT pick highly technical developer tools or niche male-biased tech (e.g., PC builds, gaming tweaks). Focus on everyday consumer technology: photo/video styling tools, WhatsApp/Instagram/social settings, digital planning and calendar tools, smart home/lifestyle assistants, budget shopping shortcuts, and simple phone tricks."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the video.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "The Hook (<1.5s): Bold claim or surprising result. 5-8 words MAX. Metric, contradiction, or personal stake.",
  "problem_context": "The Setup (2-5s): Why this matters to YOU personally. 10-15 words.",
  "solution_tech": "The Demo (5-25s): Show exactly how it works. Simple steps anyone can follow. 40-60 words. **MUST explicitly name the specific tool/app/feature here within the first 10-12 seconds of the script.**",
  "incentive_cta": "The Incentive CTA (25-30s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put the full guide & diagram in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'KEYWORD\\' below and I'll send you the template.' 3) Benchmark Challenge: 'I got X result on [device]. Comment your setup to beat it.' 4) Community Audit: 'Sub and comment your setup for our monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop Bridge (30-35s): Connect back to the opening. 8-12 words. **MUST reference the MAIN tool/feature already explained. Do NOT introduce NEW concepts not covered in the script.**",
  "outro_cta": "CTA: Follow for more tips. Subscribe. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total. STRICT MAX 28 seconds. The last sentence MUST flow back into the first for looping. **NAME THE SPECIFIC TOOL/APP WITHIN FIRST 8-10 SECONDS. CURIOUS LOOP MUST REFERENCE MAIN TOPIC ONLY - NO NEW CONCEPTS.**",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{ "timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact" }}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 2.50,
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A clean, specific visual for THIS sentence. Example: 'Close-up of an iPhone settings screen showing the hidden menu option highlighted, dark mode, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline",
  "original_news_url": "Direct article URL",
  "keywords": ["Tech Tips", "iPhone", "Android", "Hidden Features"],
  "hashtags": ["#TechTips", "#iPhone", "#Android", "#HiddenFeatures", "#LifeHack"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'Did you know about this? Drop a 🤯 if this blew your mind!'",
  "comment_trigger_keyword": "The exact keyword viewers must comment to trigger the asset delivery (e.g., 'CONFIG', 'OLLAMA', 'EVALS', 'PROMPT'). Uppercase, single word preferred.",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., 'Python evaluation template', 'Architecture diagram & script', 'Benchmark comparison sheet', 'API credit giveaway entry')"
}}"""
        elif topic_type == "news":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most shocking, scary, or mind-blowing tech fact for EVERYDAY people.\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. PRIORITIZE: Major tech upgrades (OS/device/chip releases), cyber attacks & data breaches, world impacts of new tech (jobs, economy, regulation, energy), top tech company moves (Apple, Google, Microsoft, NVIDIA, Meta, Amazon, OpenAI, Tesla), tech CEO announcements, and everyday privacy/security warnings. Must make the viewer feel PERSONALLY impacted or informed.\n"
                "2. Must be understandable by ANYONE: no jargon, no technical terms without simple analogies.\n"
                "3. MUST be explainable in exactly <35s (approx 65-85 words total). Strict 35s limit. SHORTER = MORE VIEWS.\n"
                "4. 4-PART ARCHITECTURE: Hook (0-1.5s) -> Setup (2-5s) -> Proof (5-25s) -> Incentive CTA (25-30s) -> Loop Bridge (30-35s) -> CTA (35s).\n"
                "5. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit.\n"
                "6. LOOP-FRIENDLY: The last sentence MUST connect back to the first, creating a natural loop.\n"
                "7. UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC (18-70): Ensure the fact is highly relevant to all age groups from 18 to 70 and appeals to women and girls. Focus on privacy/surveillance threats (like location tracking on popular social apps), online security/scam alerts targeting consumers, smart lifestyle tech features, health/safety tech breakthroughs, or debunking common misconceptions about daily devices."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the video.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "The Hook (<1.5s): Scary claim or myth-busting statement. 5-8 words MAX. Metric, contradiction, or personal stake.",
  "problem_context": "The Setup (2-5s): Why this is terrifying or why you've been wrong. 10-15 words.",
  "solution_tech": "The Proof (5-25s): Show the evidence, explain the truth, or demonstrate the fix. 40-60 words. **MUST explicitly name the specific tool/setting/feature here within the first 10-12 seconds of the script.**",
  "incentive_cta": "The Incentive CTA (25-30s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put the full privacy checklist & diagram in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'KEYWORD\\' below and I'll send you the template.' 3) Benchmark Challenge: 'I tested this on [device] and got X result. Comment your setup to beat it.' 4) Community Audit: 'Sub and comment your setup for our monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop Bridge (30-35s): Connect back to the opening claim. 8-12 words. **MUST reference the MAIN tool/setting/feature already explained. Do NOT introduce NEW concepts not covered in the script.**",
  "outro_cta": "CTA: Follow for more. Subscribe. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total. STRICT MAX 28 seconds. Loop-friendly ending. **NAME THE SPECIFIC TOOL/SETTING WITHIN FIRST 8-10 SECONDS. CURIOUS LOOP MUST REFERENCE MAIN TOPIC ONLY - NO NEW CONCEPTS.**",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{"timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact"}}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 2.50,
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A dramatic, cinematic visual for THIS sentence. Example: 'Close-up of a smartphone screen showing location tracking data, dark moody lighting, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline",
  "original_news_url": "Direct article URL",
  "keywords": ["Privacy", "Tech Tips", "Security", "Phone Hacks"],
  "hashtags": ["#Privacy", "#TechTips", "#iPhone", "#Android", "#ScaryTech"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'Did you know about this? Are you going to change this setting?'",
  "comment_trigger_keyword": "The exact keyword viewers must comment to trigger the asset delivery (e.g., 'CONFIG', 'OLLAMA', 'EVALS', 'PROMPT'). Uppercase, single word preferred.",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., 'Python evaluation template', 'Architecture diagram & script', 'Benchmark comparison sheet', 'API credit giveaway entry')"
}}"""
        elif topic_type == "quiz":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most surprising, verified tech history fact that works as an interactive multiple-choice quiz.\n"
                f"PRIMARY CATEGORY: {category}\n"
                "SELECTION FILTERS:\n"
                "1. PRIORITIZE: Verified computer history facts, famous bugs/failures, programming language origins, company founding stories, tech etymology: things that sound fake but are 100% true.\n"
                "2. MUST be formatted as a multiple-choice question with 3 options (A/B/C): 1 correct, 2 plausible distractors.\n"
                "3. MUST be understandable by ANYONE: no jargon. The reveal must include fascinating context.\n"
                "4. MUST be explainable in exactly <35s (approx 65-85 words total). Strict 35s limit.\n"
                "5. QUIZ VISUAL FORMAT (MANDATORY - 3 CHUNKS):\n"
                "   Chunk 1 (0-1.5s): Hook Question: Show historical photo/visual + question text, NO infographic\n"
                "   Chunk 2 (1.5-5s): Options A/B/C: Use infographic_type='quiz_options' with option_a, option_b, option_c (MUST appear within first 2s for hook)\n"
                "   Chunk 3 (5-15s): Pause & Reveal: Add retention_cue at 4s with effect='pause' reason='quiz_think_time', then use infographic_type='quiz_reveal' with correct_letter and correct_text\n"
                "6. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit.\n"
                "7. LOOP-FRIENDLY: Last sentence connects back to the quiz question.\n"
                "8. UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC (18-70): Tech history appeals to everyone. Ensure strong appeal to women and girls: include diverse figures (Grace Hopper, Ada Lovelace, Margaret Hamilton, etc.).\n"
                "9. QUIZ SOURCES: Computer History Museum, IEEE Annals, Wikipedia, Wikidata, company archives, famous bug reports (Mars Orbiter, Ariane 5, Therac-25, etc.).\n"
                "10. VISUAL EVIDENCE: use_case_evidence_url MUST point to a historical photo (e.g., the actual moth photo from 1947), NOT a Wikipedia text page."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the quiz video.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence (Wikipedia, Computer History Museum, etc.).",
  "title": "Punchy, high-FOMO quiz title max 60 chars. MUST trigger fear of missing out or embarrassment: '99% Of Devs Fail This: [Question]?' or 'Senior Engineers Get This Wrong 💀' or 'Can You Pass This Tech Test? (Answer Shocked Me)'. Deliver on promise.",
  "hook_script": "The Hook Question (0-1.5s): Bold quiz question on screen + voice. 8-12 words. 'What was the FIRST computer bug?' or '99% of engineers get this wrong: What does HTTP stand for?'",
  "problem_context": "The Options (1.5-5s): Read A/B/C clearly. 'A) Moth in relay B) Software error C) Power surge': show on screen simultaneously (MUST appear by 2s).",
  "solution_tech": "The Pause & Reveal (5-15s): 'Think... 4... 3... 2... 1... It was A! A literal moth in a Harvard Mark II relay, 1947. Grace Hopper taped it in the logbook: first debugging!' 40-60 words.",
  "incentive_cta": "The Incentive CTA (25-30s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put 50 verified tech quizzes in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'QUIZ\\' below for the full quiz pack.' 3) Benchmark Challenge: 'I scored 10/10. Comment your score to beat it!' 4) Community Audit: 'Sub and comment your score for monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop Bridge (30-35s): Connect back to opening. 'Think you know tech history? Next quiz drops tomorrow.'",
  "outro_cta": "CTA: Follow for daily quizzes. Subscribe. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total. STRICT MAX 28 seconds. Loop-friendly ending.",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
"breaking_news_level": 9,
"retention_cues": [{{ "timestamp": 1.5, "effect": "zoom_in", "reason": "hook_impact" }},
                      {{ "timestamp": 4.0, "effect": "pause", "reason": "quiz_think_time" }}],
  "subtitle_chunks": [
    {{
      "chunk_id": 1,
      "text": "Sentence 1 - Hook question",
      "start": 0.00,
      "end": 1.50,
      "scene_objective": "Display the quiz question visually with hook text",
      "visual_type": "AI Image",
      "nano_visual_prompt": "A clean, specific visual for the quiz question. Example: 'Close-up of Harvard Mark II relay panel with moth trapped, 1947, black and white historical photo, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": [],
      "camera_motion": "Slow zoom",
      "transition": "None"
    }},
    {{
      "chunk_id": 2,
      "text": "Options A, B, C read aloud",
      "start": 1.50,
      "end": 5.00,
      "scene_objective": "Display three quiz options as cards for viewer to choose (within first 2s for hook)",
      "visual_type": "Infographic",
      "nano_visual_prompt": "Three option cards A/B/C displayed vertically",
      "is_setting_chunk": false,
      "has_infographic": true,
      "infographic_type": "quiz_options",
      "infographic_data": {{"option_a": "Moth in relay", "option_b": "Software error", "option_c": "Power surge"}},
      "on_screen_elements": ["labels/arrows/highlights"],
      "camera_motion": "None",
      "transition": "None"
    }},
    {{
      "chunk_id": 3,
      "text": "Think about it... 4... 3... 2... 1... It was A! A literal moth in a Harvard Mark II relay, 1947. Grace Hopper taped it in the logbook: first debugging!",
      "start": 5.00,
      "end": 15.00,
      "scene_objective": "Reveal correct answer with context",
      "visual_type": "Infographic",
      "nano_visual_prompt": "Answer reveal with correct option highlighted in green",
      "is_setting_chunk": false,
      "has_infographic": true,
      "infographic_type": "quiz_reveal",
      "infographic_data": {{"correct_letter": "A", "correct_text": "Moth in relay"}},
      "on_screen_elements": ["labels/arrows/highlights"],
      "camera_motion": "Slow zoom",
      "transition": "Zoom transition"
    }}
  ],
  "original_news_headline": "Exact quiz question / tech fact",
  "original_news_url": "Direct source URL (Wikipedia, Computer History Museum, etc.)",
  "keywords": ["Tech Quiz", "Computer History", "Tech Trivia", "Did You Know"],
  "hashtags": ["#TechQuiz", "#ComputerHistory", "#TechTrivia", "#DidYouKnow", "#Quiz"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
      "comment_hook": "A provocative question: 'What was YOUR guess? A, B, or C? Drop it below!'",
      "comment_trigger_keyword": "QUIZ",
      "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
      "digital_asset_offer": "Description of the asset being offered (e.g., '50 verified tech quizzes pack', 'Quiz template & sources', 'Score tracker spreadsheet', 'API credit giveaway entry')"
}}"""
        elif topic_type == "interview_questions":
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most commonly asked technical interview question with a clear, concise answer.\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. PRIORITIZE: Frequently asked interview questions for Java, JavaScript, Spring Boot, AWS, Python, Kubernetes, Docker.\n"
                "2. Each video covers ONE specific question with a complete answer.\n"
                "3. Format: Hook (question) -> Context (why it's asked) -> Answer (clear explanation with code/config example) -> Key Takeaway.\n"
                "4. MUST be explainable in exactly <35s (approx 65-85 words total). Strict 35s limit.\n"
                "5. 4-PART ARCHITECTURE: Hook Question (0-2s) -> Why This Matters (2-5s) -> Answer with Code/Config (5-25s) -> Incentive CTA (25-30s) -> Loop Bridge (30-35s) -> CTA (35s).\n"
                "6. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit.\n"
                "7. LOOP-FRIENDLY: Last sentence connects back to the opening question.\n"
                "8. UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC (18-70): Interview prep appeals to all. Use clear explanations, avoid gatekeeping language.\n"
                "9. VISUAL FORMAT: Show code snippets, config files, architecture diagrams, or terminal output as appropriate for the question.\n"
                "10. SOURCE: use_case_evidence_url MUST point to official documentation, reputable tech blogs, or GitHub repos with examples."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the interview question video.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence (official docs, GitHub, tech blog).",
  "title": "Punchy, high-FOMO interview title max 60 chars. MUST trigger urgent career FOMO: 'The 1 Question That Rejects 90% Of Devs ❌' or 'Senior Devs Know This Trick: [Concept] ⚡' or 'Stop Answering [Q] Like a Junior (Do This)'. Deliver on promise.",
  "hook_script": "The Hook Question (0-2s): Bold interview question on screen + voice. 8-12 words. 'What happens when you call spring-boot:run?' or 'Java Interview: Explain String immutability: why does it matter?'",
  "problem_context": "The Context (2-5s): Why interviewers ask this. What it reveals about the candidate. 10-15 words.",
  "solution_tech": "The Answer (5-25s): Clear explanation with code snippet, config, or diagram. Show the exact answer a senior dev would give. 40-60 words.",
  "incentive_cta": "The Incentive CTA (25-30s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put 50 interview Q&A with code in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'INTERVIEW\\' below for the full prep pack.' 3) Benchmark Challenge: 'I answered this in 30 seconds. Comment your time to beat it!' 4) Community Audit: 'Sub and comment your answer for monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop Bridge (30-35s): Connect back to opening. 'Think you nailed this one? Next question drops tomorrow.'",
  "outro_cta": "CTA: Follow for daily interview prep. Subscribe. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total. STRICT MAX 28 seconds. Loop-friendly ending.",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{ "timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact" }}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1 - Hook question",
      "start": 0.00,
      "end": 2.00,
      "scene_objective": "Display the interview question visually",
      "visual_type": "AI Image|Code Snippet|Diagram|Terminal Output",
      "nano_visual_prompt": "A clean, specific visual for the interview question. Example: 'Code editor showing Java String pool diagram with string literals, dark mode, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/code"],
      "camera_motion": "Slow zoom",
      "transition": "None"
    }},
    {{
      "chunk_id": 2,
      "text": "Context and answer explanation",
      "start": 2.00,
      "end": 6.00,
      "scene_objective": "Explain why this question is asked and show the answer",
      "visual_type": "Code Snippet|Diagram|Terminal Output|Architecture Diagram",
      "nano_visual_prompt": "Visual showing the answer - code, config, or diagram. Example: 'Terminal showing Spring Boot startup logs with auto-configuration highlighted, dark theme, 9:16 vertical'. Photorealistic, 8K.",
      "is_setting_chunk": false,
      "has_infographic": true,
      "infographic_type": "code_explanation",
      "infographic_data": {{"language": "java", "focus": "key_concept"}},
      "on_screen_elements": ["labels/arrows/highlights/code"],
      "camera_motion": "Dolly-in",
      "transition": "Match cut"
    }},
    {{
      "chunk_id": 3,
      "text": "Key takeaway and incentive CTA",
      "start": 6.00,
      "end": 15.00,
      "scene_objective": "Summarize the key insight and deliver CTA",
      "visual_type": "Infographic|AI Image",
      "nano_visual_prompt": "Summary card with key takeaway bullet points",
      "is_setting_chunk": false,
      "has_infographic": true,
      "infographic_type": "key_takeaway",
      "infographic_data": {{"points": ["Point 1", "Point 2", "Point 3"]}},
      "on_screen_elements": ["labels/arrows/highlights"],
      "camera_motion": "Slow zoom",
      "transition": "Zoom transition"
    }}
  ],
  "original_news_headline": "Exact interview question / tech concept",
  "original_news_url": "Direct source URL (official docs, GitHub, tech blog)",
  "keywords": ["Interview Questions", "Java", "JavaScript", "Spring Boot", "AWS", "Python", "Kubernetes", "Docker", "Tech Interview"],
  "hashtags": ["#InterviewPrep", "#JavaInterview", "#JavaScriptInterview", "#SpringBoot", "#AWS", "#Python", "#Kubernetes", "#Docker", "#TechInterview", "#CodingInterview"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'How would YOU answer this? Drop your answer below!'",
  "comment_trigger_keyword": "INTERVIEW",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., '50 interview Q&A with code examples', 'Interview prep checklist & cheat sheet', 'Mock interview score tracker', 'API credit giveaway entry')"
}}"""
        elif topic_type == "student":
            try:
                from topic_tracker import get_student_sub_vector
                current_vector = get_student_sub_vector()
            except Exception:
                current_vector = "student_academic_ai"
            
            vector_descriptions = {
                "student_academic_ai": "Google NotebookLM hacks, Gemini 1.5 Pro academic workflows, turning syllabus and PDFs into audio guides or flashcards automatically",
                "student_dev": "GitHub Student Developer Pack (free Copilot Pro, cloud credits, domains), essential VS Code shortcuts, terminal configs (Oh My Zsh, Starship), free dev perks",
                "student_capstone": "standout final-year CS capstone project blueprints, local RAG architectures with LlamaIndex/ChromaDB, multi-agent AI systems, voice assistants for resumes",
                "student_contrarian": "myth-busting bad CS student habits ('You are taking notes wrong', 'Why watching tutorial hell ruins your coding', 'Stop using ChatGPT like this for homework')",
            }
            sub_vector_focus = vector_descriptions.get(current_vector, "free AI tools and high-yield productivity hacks for computer science students")
            
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE highest-impact, most actionable student/developer topic.\n"
                f"ACTIVE STUDENT VECTOR: {current_vector} ({sub_vector_focus})\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. 'STICKY 5' SHORTS ARCHITECTURE (25-35s, approx 65-85 words):\n"
                "   - Hook (0-3s): Open on financial pain, grade anxiety, or contrarian myth-busting. 8-12 words.\n"
                "   - Rapid Pacing (3-30s): Deliver high density of value with concrete benchmarks, tools, commands, or architecture.\n"
                "   - Payoff (30-45s): Demonstrate working output or confirmed free activation on screen.\n"
                "   - Friction-Free CTA (30-35s): Single command with comment keyword trigger (e.g. PACK, PROJECT, NOTEBOOK, SHORTCUT).\n"
                "   - Looping Ending (50-60s): Crisp concluding sentence that seamlessly flows into the opening hook.\n"
                "2. NO GENERIC ADVICE: Name exact software, URLs, keyboard shortcuts, or architecture layers.\n"
                "3. VISUAL CLARITY: Visual prompts must show code editors, terminals, GitHub, or clean system flowcharts.\n"
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["[FREE] Title Idea 1", "[STUDY HACK] Title Idea 2", "[PROJECT] Title Idea 3"],
  "description": "Full 100+ word rich SEO description for YouTube describing the student tool/project, setup steps, and relevant hashtags.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence (official site, GitHub repo, tool docs).",
  "title": "Punchy, high-FOMO title max 60 chars. MUST trigger urgent utility/FOMO: e.g. '[URGENT] Stop Paying For [Tool] (Free Fix) 🤫' or '[SECRET] Get Copilot Pro Free Before It Closes ⚡' or '[WARNING] 90% Waste Hours On [Task] (Use This)'.",
  "hook_script": "The Hook (0-3s): Punchy opening hook tapping into student pain or contrarian truth. 8-12 words.",
  "problem_context": "The Setup (3-10s): Why students waste hours or hundreds of dollars doing this wrong. 15-20 words.",
  "solution_tech": "The Demo / Architecture (10-30s): Step-by-step workflow, command, or architecture diagram. 40-60 words.",
  "payoff_output": "The Payoff (24-30s): The exact working output or confirmed free activation. 20-30 words.",
  "incentive_cta": "The Incentive CTA (30-35s): Single keyword trigger CTA: 'Comment \\'PACK\\' below and I\\'ll send the direct link + setup guide.'",
  "retention_loop": "The Loop Bridge (50-60s): Concluding sentence flowing seamlessly back to the opening hook.",
  "outro_cta": "CTA: Save this for later. Subscribe for more student dev hacks.",
  "script": "The FULL unified voiceover script combining hook_script, problem_context, solution_tech, payoff_output, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total (22-28 seconds). Must flow naturally for TTS.",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://education.github.com/pack", "https://notebooklm.google.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "topic_category": "{current_vector}",
  "comment_keyword": "PACK",
  "pinned_comment": "Get the direct student verification link + setup guide here: https://t.me/technewsbyvj 👇 Comment PACK if you need help with verification!",
  "breaking_news_level": 9,
  "retention_cues": [{{"timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact"}}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 2.50,
      "scene_objective": "Hook the student audience with immediate pain point or free perk",
      "visual_type": "Code Snippet|Terminal Output|GitHub UI|Animated UI Mockup|Screen Recording|Diagram|Side-by-side Comparison|AI Image",
      "nano_visual_prompt": "A clean, high-contrast visual for THIS sentence. Vertical 9:16. Photorealistic, 8K. Showing clear developer UI, terminal, or student portal.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/code/terminal"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition"
  }}],
  "original_news_headline": "Exact tool or topic headline",
  "original_news_url": "Direct article or tool URL",
  "keywords": ["student developer", "free dev tools", "GitHub Student Pack", "CS student", "study hacks", "NotebookLM"],
  "hashtags": ["#StudentDeveloper", "#ComputerScience", "#StudyHacks", "#GitHubPack", "#Shorts", "#CodingStudent"],
  "companies_mentioned": ["GitHub", "Google", "Microsoft"],
  "companies": [{{"name": "GitHub", "domain": "github.com", "description": "Developer platform"}}],
  "people": [],
  "key_entities": [{{"name": "GitHub Student Developer Pack", "type": "TOOL", "description": "Free developer tool bundle for students"}}],
  "comment_hook": "Are you taking advantage of your student perks? Drop a comment below!",
  "comment_trigger_keyword": "PACK",
  "incentive_cta_type": "comment_trigger",
  "digital_asset_offer": "Direct student verification link and setup guide"
}}"""
        elif topic_type == "did_you_know":
            try:
                from topic_tracker import get_did_you_know_sub_vector
                current_vector = get_did_you_know_sub_vector()
            except Exception:
                current_vector = "ai_secrets"
            
            vector_descriptions = {
                "ai_secrets": "shocking AI facts, hidden LLM mechanics, bizarre agent behaviors, context window mysteries, and how AI models actually think",
                "everyday_tech_mysteries": "unbelievable facts about everyday devices, submarine internet cables, GPS Einstein relativity corrections, how touchscreens sense electrons",
                "hardware_megastructures": "insane engineering scale, ASML extreme ultraviolet laser chip etching, deep-sea server pods, datacenter power grids",
                "bizarre_tech_history": "$500M software bugs, accidental inventions that changed the world, hidden Easter eggs kept secret for decades",
                "cybersecurity_secrets": "Stuxnet centrifuges, tempest keystroke eavesdropping, the 7 physical keys that control the internet, unbelievable real hacks"
            }
            sub_vector_focus = vector_descriptions.get(current_vector, "mind-blowing technology and science facts")

            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most mind-blowing, counter-intuitive tech fact or mystery.\n"
                f"ACTIVE DID YOU KNOW VECTOR: {current_vector} ({sub_vector_focus})\n"
                f"PRIMARY CATEGORY: {category}\n"
                f"{series_instruction}"
                "SELECTION FILTERS:\n"
                "1. THE 5-STAGE CURIOSITY LOOP FORMULA (25-35s, 65-85 words max):\n"
                "   - Hook (0-3s): Open with 'Did you know that...?' or a paradox. Stop the scroll instantly. 8-12 words.\n"
                "   - Mystery / Contrast (3-10s): Shatter common belief. What people assume vs the shocking truth. 15-20 words.\n"
                "   - Physical Analogy Breakdown (8-20s): Explain how it works using a vivid, everyday physical analogy. 25-30 words. NO developer jargon.\n"
                "   - Mind-Blowing Twist / Scale (20-28s): Reveal an insane number, danger, or extreme engineering feat. 20-25 words.\n"
                "   - Seamless Infinite Loop (28-33s): Crisp concluding sentence that flows seamlessly back into the opening hook without seam.\n"
                "2. STRICT DURATION & WORD COUNT: Total script MUST be strictly 65-85 words (approx 25-35 seconds). Every extra word hurts retention.\n"
                "3. RAPID VISUAL PACING: Provide 8-12 subtitle chunks with visual changes every 1.8s-2.5s. Nano visual prompts must be cinematic, macro 3D B-roll, or high-contrast split-screen comparisons.\n"
                "4. GENDER & AGE INCLUSIVE (18-70): The curiosity fact must amaze any human, from a teenager to a grandparent.\n"
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Did You Know This About [X]? 🤯", "The Hidden [X] Nobody Talks About 🤫", "Why 99% Of People Get [X] Wrong ⚡"],
  "description": "Full 100+ word rich SEO description for YouTube Shorts describing this mind-blowing tech fact, how it works, and hashtags.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section or official documentary/source link.",
  "title": "Punchy, curiosity-gap YouTube Shorts title max 55 chars with emoji: e.g. 'Did You Know This About Your Phone? 🤯' or 'The $500M Bug That Shocked NASA 🚀' or 'Why 99% Of The Internet Lies Underwater 🌊'.",
  "hook_script": "The Curiosity Hook (0-3s): Open with 'Did you know that...?' or a paradox. 8-12 words.",
  "mystery_contrast": "The Mystery / Contrast (3-10s): What everyone believes vs the shocking truth. 15-20 words.",
  "core_explanation": "The Analogy Breakdown (8-20s): Explain the physical mechanism using everyday analogies. 25-30 words.",
  "twist_scale": "The Twist / Scale (20-28s): The insane number, scale, or secret consequence. 20-25 words.",
  "retention_loop": "The Seamless Loop (28-33s): Concluding sentence flowing directly back into the opening hook sentence.",
  "script": "The FULL unified voiceover script combining hook_script, mystery_contrast, core_explanation, twist_scale, and retention_loop. STRICTLY 65-85 words total. The final words MUST flow directly into the first sentence for an endless seamless loop.",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://en.wikipedia.org"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary of this mind-blowing fact",
  "sub_category": "{category}",
  "topic_category": "{current_vector}",
  "breaking_news_level": 9,
  "retention_cues": [{{"timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact"}}, {{"timestamp": 12.0, "effect": "camera_shake", "reason": "twist_impact"}}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence or phrase (1.8-2.5s duration)",
      "start": 0.00,
      "end": 2.20,
      "scene_objective": "Stop the scroll with visual mystery",
      "visual_type": "Video|AI Image|Side-by-side Comparison|Infographic|Animated UI Mockup",
      "nano_visual_prompt": "Cinematic 9:16 vertical, photorealistic 8K, macro close-up of [subject], glowing dramatic lighting, no text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot",
      "transition": "Match cut|Zoom transition|Morph|Swipe"
  }}],
  "original_news_headline": "Fact title or headline",
  "original_news_url": "Direct source or verification URL",
  "keywords": ["Did You Know", "Tech Facts", "Science Facts", "Mind Blowing", "Technology"],
  "hashtags": ["#DidYouKnow", "#TechFacts", "#ScienceFacts", "#Shorts", "#MindBlowing", "#Curiosity"],
  "companies_mentioned": [],
  "companies": [],
  "people": [],
  "key_entities": [],
  "comment_hook": "Did you already know this, or did it blow your mind? Let me know below!",
  "comment_trigger_keyword": "",
  "incentive_cta_type": "none",
  "digital_asset_offer": ""
}}"""
        else: # research / educational / general
            selection_instruction = (
                f"Analyze the following {content_desc} and pick the SINGLE most surprising, useful, or mind-blowing tech fact or comparison.\n"
                f"PRIMARY CATEGORY: {category}\n"
                "SELECTION FILTERS:\n"
                "1. PRIORITIZE: Surprising comparisons (free vs paid), hidden features nobody knows about, AI experiments with visual results, or tech facts that make people say 'WHAT?!'\n"
                "2. Must be understandable by ANYONE: a teenager and a grandparent should both find it useful or amazing.\n"
                "3. MUST be explainable in exactly <35s (approx 65-85 words total). Strict 35s limit. SHORTER = MORE VIEWS.\n"
                "4. 4-PART ARCHITECTURE: Hook (0-1.5s) -> Setup (2-5s) -> Reveal (5-25s) -> Incentive CTA (25-30s) -> Loop Bridge (30-35s) -> CTA (35s).\n"
                "5. INCENTIVE CTA (MANDATORY): Choose exactly one mode: Digital Vault, Comment Trigger, Benchmark Challenge, or Community Audit.\n"
                "6. LOOP-FRIENDLY: The last sentence MUST connect back to the first, creating a natural loop.\n"
                "7. UNIVERSAL & GENDER-INCLUSIVE DEMOGRAPHIC (18-70): Choose topics that both young adults (18-35) and older adults (50-70) can engage with, ensuring strong appeal to women and girls. Prefer digital lifestyle productivity, design and photo comparisons, smart home convenience, AI's impact on everyday careers/learning, and highly visual, relatable AI applications."
            )
            prompt_requirements = f"""Return ONLY this exact JSON (no markdown, no explanation):
{{
  "title_options": ["Title Case + Emoji + Curiosity Gap 1", "Title Case + Emoji + Curiosity Gap 2"],
  "description": "Full 100+ word rich SEO description for youtube describing the video.",
  "use_case_evidence_url": "MANDATORY: A direct, valid URL from the 'SOURCES FOUND' section to be used as visual evidence.",
  "title": "Punchy, high-FOMO provocative YouTube title max 60 chars. MUST trigger Fear Of Missing Out (FOMO) and intense urgency so viewers watch until the final second: e.g. 'Stop Using [X] Before It's Too Late ⚠️' or '99% Of Devs Missed This Fatal Flaw 💀' or 'The Unfair AI Advantage Kept Secret 🤫' or 'Why Senior Engineers Are Quietly Quitting [X] ⚡'. NO boring corporate titles. Deliver on promise.",
  "hook_script": "The Hook (<1.5s): Surprising claim or bold statement. 5-8 words MAX. Metric, contradiction, or personal stake.",
  "problem_context": "The Setup (2-5s): Why this matters to you. 10-15 words.",
  "solution_tech": "The Reveal (5-25s): Show the evidence, comparison, or demonstration. 40-60 words. **MUST explicitly name the specific tool/model/feature here within the first 10-12 seconds of the script.**",
  "incentive_cta": "The Incentive CTA (25-30s): Choose EXACTLY ONE mode: 1) Digital Vault: 'I put the full comparison & diagram in our Telegram. Link in description.' 2) Comment Trigger: 'Comment \\'KEYWORD\\' below and I'll send you the template.' 3) Benchmark Challenge: 'I got X result on [device]. Comment your setup to beat it.' 4) Community Audit: 'Sub and comment your setup for our monthly $100 API credit giveaway.'",
  "retention_loop": "The Loop Bridge (30-35s): Connect back to the opening. 8-12 words. **MUST reference the MAIN tool/model/feature already explained. Do NOT introduce NEW concepts not covered in the script.**",
  "outro_cta": "CTA: Follow for more. Subscribe. 8-10 words.",
  "script": "The FULL voiceover script combining hook_script, problem_context, solution_tech, incentive_cta, retention_loop, and outro_cta. Target STRICT 55-75 words total. STRICT MAX 28 seconds. Loop-friendly ending. **NAME THE SPECIFIC TOOL/MODEL WITHIN FIRST 8-10 SECONDS. CURIOUS LOOP MUST REFERENCE MAIN TOPIC ONLY - NO NEW CONCEPTS.**",
  "hook_text": "The exact first 5-8 words of the script.",
  "relevant_links": ["https://example.com"],
  "phonetic_pronunciation_map": {{}},
  "hook": "Matches the first sentence of the script",
  "summary": "One line summary",
  "sub_category": "{category}",
  "breaking_news_level": 9,
  "retention_cues": [{{"timestamp": 2.0, "effect": "zoom_in", "reason": "hook_impact"}}],
  "subtitle_chunks": [{{
      "chunk_id": 1,
      "text": "Sentence 1",
      "start": 0.00,
      "end": 2.50,
      "scene_objective": "What technical concept must be understood here",
      "visual_type": "Video|AI Image|Whiteboard|Infographic|Diagram|Animated UI Mockup|Code Snippet|Screen Recording|Flowchart|Terminal Output|GitHub UI|Side-by-side Comparison|Architecture Diagram",
      "nano_visual_prompt": "A clean, specific visual for THIS sentence. Example: 'Split screen showing a free app vs expensive app side by side, clean modern UI, 9:16 vertical'. Photorealistic, 8K. NO text overlays.",
      "is_setting_chunk": false,
      "has_infographic": false,
      "infographic_type": null,
      "infographic_data": null,
      "on_screen_elements": ["labels/arrows/highlights/icons/charts/code"],
      "camera_motion": "Slow zoom|Dolly-in|Orbit|Pan|Tracking shot|None",
      "transition": "Match cut|Zoom transition|Morph|Swipe|Data stream transition|Neural network transition"
  }}],
  "original_news_headline": "Exact headline",
  "original_news_url": "Direct article URL",
  "keywords": ["Tech Tips", "Free Apps", "Hidden Features", "AI"],
  "hashtags": ["#TechTips", "#FreeApps", "#LifeHack", "#DidYouKnow", "#Tech"],
  "companies_mentioned": ["list of company names mentioned in the script"],
  "companies": [{{"name": "Company Name", "domain": "domain.com", "description": "2-4 word description of the company"}}],
  "people": [{{"name": "Person Name", "wikipedia_slug": "Wikipedia_Slug", "description": "2-4 word description of the person's role"}}],
  "key_entities": [{{"name": "Entity Name", "type": "COMPANY|PEOPLE|TOOL|OTHER", "description": "2-4 word description of the entity"}}],
  "comment_hook": "A provocative question: 'Which one are YOU using? Drop your answer below!'",
  "comment_trigger_keyword": "The exact keyword viewers must comment to trigger the asset delivery (e.g., 'CONFIG', 'OLLAMA', 'EVALS', 'PROMPT'). Uppercase, single word preferred.",
  "incentive_cta_type": "One of: 'digital_vault', 'comment_trigger', 'benchmark_challenge', 'community_audit'",
  "digital_asset_offer": "Description of the asset being offered (e.g., 'Python evaluation template', 'Architecture diagram & script', 'Benchmark comparison sheet', 'API credit giveaway entry')"
}}"""

    # Inject any extra instructions (e.g. screenshot avoidance, length adjustments) into context
    if extra_instruction:
        news_context += f"\n\nADDITIONAL INSTRUCTIONS:\n{extra_instruction}\n"

    # Universally inject visual retention instructions
    retention_instructions = (
        "\nTo improve viewer retention, we support interactive on-screen settings toggles and infographic cards:\n"
        "1. Setting Walkthroughs: If a chunk is actively demonstrating a step-by-step menu navigation, settings toggle change, or app option (e.g., turning off location/tracking permissions), set `\"is_setting_chunk\": true`. Otherwise, set it to `false`.\n"
        "2. Infographics: If a chunk presents a dictionary definition, statistic/metrics, comparison, step process, or flowchart diagram, set `\"has_infographic\": true` and specify:\n"
        "   - `\"infographic_type\"`: 'definition' | 'stat' | 'comparison' | 'process' | 'flowchart'\n"
        "   - `\"infographic_data\"`: matching structure:\n"
        "     - definition -> {\"term\": \"RAG\", \"definition\": \"Retrieval-Augmented Generation...\"}\n"
        "     - stat -> {\"value\": \"$4.6B\", \"label\": \"OpenAI 2025 Revenue\"}\n"
        "     - comparison -> {\"left_label\": \"GPT-4\", \"left_val\": \"128K ctx\", \"right_label\": \"GPT-5\", \"right_val\": \"1M ctx\"}\n"
        "     - process -> {\"steps\": [\"Fetch\", \"Embed\", \"Retrieve\", \"Generate\"]}\n"
        "     - flowchart -> {\"steps\": [\"Step A\", \"Step B\", \"Step C\"]}\n"
        "   If no infographic is needed, set `\"has_infographic\": false`, `\"infographic_type\": null`, and `\"infographic_data\": null`.\n"
        "3. ENDING ALIGNMENT: Finish cleanly with a tight loop-friendly closing sentence or a single short, natural CTA (never stack multiple CTAs or repeat the hook after the closing line). Avoid asking viewers to 'comment below' in the audio track unless it is a quiz."
    )
    selection_instruction += retention_instructions

    # ── YPP COMPLIANCE: Inject Editorial Perspective ──
    # Deterministically assign a unique editorial lens per story to demonstrate
    # authentic human editorial judgment and break "mass-produced" template patterns
    original_headline = ""
    if forced_article:
        original_headline = forced_article
    elif articles and len(articles) > 0:
        original_headline = articles[0].get("title", "")
    
    if original_headline:
        perspective = _get_editorial_perspective(original_headline)
        perspective_instruction = f"""
EDITORIAL PERSPECTIVE (MANDATORY - Apply this lens throughout):
Perspective: {perspective['name']}
Angle: {perspective['angle']}
Tone Markers to weave in naturally: {', '.join(perspective['tone_markers'])}
This perspective MUST shape your hook, analysis, and solution framing. Do NOT just summarize: analyze through THIS specific lens.
"""
        selection_instruction += perspective_instruction
        print(f"🎯 Editorial Perspective Applied: {perspective['name']}")

    if 'format_enhancement' in locals() and format_enhancement:
        selection_instruction += "\n" + format_enhancement

    if not is_longform:
        pillar = select_ai_shorts_pillar(run_index=run_index)
        topic_selector_text = _load_ai_topic_selector_skill()
        selection_instruction += (
            f"\n\n─── AI TOPIC SELECTOR PILLAR: {pillar['name'].upper()} ───\n"
            f"Prioritize a candidate story matching this pillar when available: {pillar['focus']}\n"
            "VIRAL SHORTS FILTER (MUST PASS 3/4): Immediate Utility, Status/Power Shift, Counter-Intuitive Hook, Visualizability. Reject dry press releases.\n"
        )
        if topic_selector_text:
            selection_instruction += f"\n{topic_selector_text}\n"

        flow = select_shorts_storytelling_flow(run_index=run_index)
        selection_instruction += (
            f"\n\n─── SHORTS STORYTELLING FLOW: {flow['name'].upper()} ───\n"
            f"Follow this narrative arc cleanly inside the 55-75 word spoken script: {flow['beats']}\n"
            "RETENTION LOCK (ONE PROMISE + MID-SCRIPT OPEN LOOP + SEAMLESS LOOP):\n"
            "- State ONE clear, concrete promise in the first 2 seconds (what the viewer will learn/gain by the end).\n"
            "- Plant one subtle curiosity open loop halfway through (e.g., 'and the twist at the end changes how you use it') and pay it off ONLY in the final sentence to maximize 100%+ watch-through.\n"
            "- SEAMLESS REPLAY LOOP: Never end with 'thanks for watching', 'see you next time', or a slow outro—craft the final clause so it bridges rhythmically straight back into the opening hook on auto-replay.\n"
            "- TITLE + THUMBNAIL ANTI-REPETITION (/yt-package): Also include a 'custom_hook' JSON field (2-4 punchy uppercase words for the thumbnail, e.g. '$0 VS $200' or 'IT WAS FAKE') that creates curiosity and NEVER repeats the exact words of 'title'.\n"
        )
        voice_profile = _load_channel_voice_profile()
        if voice_profile:
            selection_instruction += f"\n\n─── CHANNEL VOICE PROFILE (channel_voice.md) ───\n{voice_profile}\n"
        try:
            from config import SHORTS_LANGUAGE
        except Exception:
            SHORTS_LANGUAGE = "ta"
        is_tamil_short = str(SHORTS_LANGUAGE).lower().startswith("ta")
        if is_tamil_short:
            selection_instruction += (
                "\n\n─── TAMIL SHORTS NICHE & STYLE: 'HOW EVERYDAY TECH WORKS' (@PivotAndPinion STYLE) ───\n"
                "- TOPIC PRIORITY (HIGH-VIEWS MASS APPEAL): Strongly prefer stories about HOW EVERYDAY TECH & MACHINES WORK "
                "(ATMs, traffic cameras, phone sensors/gyroscopes/batteries/touchscreens, underwater internet cables, Wi-Fi/5G/GPS/Bluetooth, "
                "QR/UPI scanners, elevators, escalators, washing machines, EV motors, smartwatches, hidden phone privacy/security settings, "
                "or free everyday AI tools).\n"
                "- REJECT LOW-VIEW TOPICS: Skip dry B2B/enterprise press releases, Silicon Valley VC funding/acquisitions, US-only retail deals, "
                "or niche developer framework releases that everyday Tamil viewers won't relate to.\n"
                "- STORYTELLING ARC (Pivot & Pinion Style): (1) 0-3s everyday curiosity hook about an object everyone uses -> "
                "(2) Step-by-step 'inside the machine' mechanism breakdown using simple real-world Tamil analogies -> "
                "(3) Surprising hidden engineering twist + complete finished closing question.\n"
                "- Write 'title', 'hook_text', 'script', 'pinned_comment', and 'subtitle_chunks[].text' in NATURAL SPOKEN TAMIL (தமிழ் — conversational Chennai/Coimbatore tech-creator style).\n"
                "- NEVER write an English 'title' or English 'hook_text' on a Tamil Short (language mismatch kills Stayed-to-Watch %).\n"
                "- Target 50-72 Tamil words (~25-35 seconds spoken). Short punchy sentences (6-12 words per breath).\n"
                "- NEVER use robotic Tamil intros ('வணக்கம் நண்பர்களே', 'இந்த வீடியோல நாம பார்க்க போறது', 'ஒரு விஷயம் தெரியுமா'). Start immediately in mid-tension using direct address ('உங்க', 'நீங்க', 'நம்ம').\n"
                "- INDIA / RUPEES FRAMING: Convert any USD ($) prices into approximate Indian Rupees (₹, e.g. $20 -> ₹1,600) so Tamil viewers immediately relate.\n"
                "- PROPER FINISHED ENDING (CRITICAL): ALWAYS end the Tamil script with a COMPLETE, grammatically finished closing sentence and a crisp 1-line takeaway or question (e.g., 'இதை நீங்க ட்ரை பண்ணுவீங்களா? கமெண்ட்ல சொல்லுங்க!'). NEVER cut off mid-sentence or leave a hanging/abrupt clause.\n"
                "- Keep short tech brand names (Apple, Google, OpenAI, GitHub, AI, GPU, Android, iPhone) clear; keep 'nano_visual_prompt', 'keywords', 'companies_mentioned', and 'original_news_headline' in ENGLISH so 3D CAD cutaway image generation stays 100% accurate.\n"
                "- For 'nano_visual_prompt', describe the INSIDE MECHANISM / 3D CUTAWAY of the object (e.g. 'inside cutaway of ATM cash dispenser rollers and optical sensor', 'cross-section of underwater fiber optic cable').\n"
                "- Keep 'custom_hook' short & punchy (2-4 words) for the thumbnail.\n"
            )
        else:
            shorts_skill_text = _load_shorts_creator_skill()
            if shorts_skill_text:
                selection_instruction += (
                    "\n\n─── SHORTS CREATOR SKILL PLAYBOOK (VOICE, HOOKS & PACKAGING) ───\n"
                    "Apply the conversational English tone, 0-3s hook styles (Resource / Mistake / Story-Stakes), "
                    "scannable value delivery, and SEO metadata standards from the skill below.\n"
                    "CRITICAL JSON & TTS PRECEDENCE RULES:\n"
                    "- Return ONLY the exact JSON schema requested below (never Markdown sections).\n"
                    "- Keep the spoken 'script' field to 55-75 words (~22-32s) of pure speakable English prose.\n"
                    "- NEVER put bracketed cues ([B-ROLL], [ON-SCREEN TEXT], [CUT / ZOOM]) or timestamps (0:00-0:04) inside 'script' or 'subtitle_chunks[].text'; place visual cues in 'subtitle_chunks[].nano_visual_prompt' instead.\n\n"
                    f"{shorts_skill_text}\n"
                )

    engine = MultiAgentGenerationEngine(client, news_context, slot, category, strategy_enhancement, is_longform, raw_articles=articles, topic_type=topic_type, failed_topics=failed_topics, run_index=run_index)
    script_data = engine.execute(selection_instruction, prompt_requirements)
    
    if script_data:
        script_data["narrative_format"] = narrative_format if 'narrative_format' in locals() else "SOLO_EXPLAINER"
        script_data["series_name"] = series_name
        script_data["series_episode"] = series_episode
        # ── Post-generation sanitization & schema validation ──
        from audio_gen import sanitize_script_for_tts
        if not script_data.get("script"):
            # Recover spoken script if the model split it across section fields
            parts = [
                script_data.get("hook_script", ""),
                script_data.get("problem_context", ""),
                script_data.get("solution_tech", ""),
                script_data.get("retention_loop", ""),
                script_data.get("outro_cta", ""),
            ]
            recovered = " ".join(str(p).strip() for p in parts if str(p).strip()).strip()
            if recovered:
                script_data["script"] = recovered
                print(f"🔧 Recovered missing 'script' field from section parts ({len(recovered.split())} words).")

        if script_data.get("script"):
            original_script = script_data["script"]
            sanitized_script = sanitize_script_for_tts(original_script)
            if sanitized_script != original_script:
                print(f"🧹 Script sanitized: removed {len(original_script) - len(sanitized_script)} chars of LLM artifacts.")
                script_data["script"] = sanitized_script

        # Sanitize subtitle_chunks text and auto-build chunks if missing
        raw_sub_chunks = script_data.get("subtitle_chunks")
        if isinstance(raw_sub_chunks, list) and raw_sub_chunks:
            cleaned_chunks = []
            for idx_sc, sc in enumerate(raw_sub_chunks):
                if isinstance(sc, dict) and sc.get("text"):
                    sc_copy = dict(sc)
                    sc_copy["text"] = sanitize_script_for_tts(str(sc_copy["text"]))
                    if sc_copy["text"]:
                        sc_copy["chunk_id"] = idx_sc + 1
                        cleaned_chunks.append(sc_copy)
            script_data["subtitle_chunks"] = cleaned_chunks

        if (not script_data.get("subtitle_chunks")) and script_data.get("script"):
            import re as _re
            sentences = [s.strip() for s in _re.split(r'(?<=[.!?])\s+', script_data["script"]) if s.strip()]
            script_data["subtitle_chunks"] = [
                {
                    "chunk_id": idx_s + 1,
                    "text": sent,
                    "visual_type": "AI Image",
                    "nano_visual_prompt": f"Cinematic 9:16 vertical tech visual illustrating: {sent[:120]}, photorealistic, high contrast, no text overlays.",
                }
                for idx_s, sent in enumerate(sentences)
            ]
            print(f"🔧 Synthesized {len(script_data['subtitle_chunks'])} fallback subtitle_chunks from script.")

        if not script_data.get("hook_text") and script_data.get("script"):
            script_data["hook_text"] = " ".join(script_data["script"].split()[:8])
        
        # ── YPP COMPLIANCE: Store Editorial Perspective in script_data ──
        if original_headline:
            perspective = _get_editorial_perspective(original_headline)
            script_data["editorial_perspective"] = perspective["name"]
            script_data["editorial_angle"] = perspective["angle"]
        
        # ── YPP COMPLIANCE: Add Content Fingerprint ──
        # Unique hash combining headline + perspective + date to prove non-template content
        fingerprint_input = f"{original_headline}|{perspective['name'] if original_headline else 'default'}|{datetime.now().strftime('%Y-%m-%d')}"
        script_data["content_fingerprint"] = hashlib.md5(fingerprint_input.encode()).hexdigest()[:12]
        
        # Perform uniqueness check (Final safeguard)
        headline = script_data.get("original_news_headline", "")
        news_url = script_data.get("original_news_url", "")
        keywords = script_data.get("keywords", [])
        title = script_data.get("title", "")
        
        is_unique, msg = check_story_uniqueness(title, headline, keywords, news_url)
        if not is_unique:
            print(f"⚠️ [LOOP] Safeguard: Post-loop uniqueness check failed: {msg}")
            if headline and headline not in failed_topics:
                failed_topics.append(headline)
            if news_url and news_url not in failed_topics:
                failed_topics.append(news_url)
            return None
            
    return script_data

def pick_and_generate_script(articles=None, extra_instruction="", forced_article=None, topic_type="research", failed_topics=None, target_country="US", run_index=0, target_source=None):
    if failed_topics is None:
        failed_topics = []
        
    articles_base = list(articles) if articles is not None else None
    if articles_base:
        print(f"���� Boosting {len(articles_base)} articles with NewsAPI trending stories...")
        try:
            from fetch_research_papers import fetch_trending_from_newsapi
            trending_boost = fetch_trending_from_newsapi()
            articles_base += trending_boost
        except Exception as e:
            print(f"������ Failed to fetch trending from NewsAPI: {e}")
            
    tracker = load_tracker()
    recent_history = tracker.get("history", [])[-30:]
    recent_titles = tracker.get("used_titles", [])[-60:]
    
    max_gen_attempts = 2
    gen_attempts = 0
    
    while gen_attempts < max_gen_attempts:
        print(f"���� pick_and_generate_script: Selection and generation attempt {gen_attempts+1}/{max_gen_attempts}...")
        script_data = _pick_and_generate_script_attempt(
            articles=articles_base,
            extra_instruction=extra_instruction,
            forced_article=forced_article,
            topic_type=topic_type,
            failed_topics=failed_topics,
            target_country=target_country,
            recent_history=recent_history,
            recent_titles=recent_titles,
            run_index=run_index,
            target_source=target_source
        )
        if script_data:
            return script_data
            
        print(f"������ Attempt {gen_attempts+1} failed to produce a unique script.")
        gen_attempts += 1
        
    print(f"���� Failed to generate a unique script after {max_gen_attempts} attempts.")
    return None

import hashlib

CACHE_FILE = os.path.join("logs", "api_exhaustion_cache.json")

def _hash_key(key):
    if not key:
        return ""
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return {}
            if "<<<<<<<" in content or "=======" in content or ">>>>>>>" in content:
                print("⚠️ Warning: api_exhaustion_cache.json has conflict markers. Resetting cache.")
                return {}
            return json.loads(content)
    except Exception as e:
        print(f"⚠️ Warning: failed to load api_exhaustion_cache.json ({e}). Resetting cache.")
        return {}

def _update_cache_entry(category, key, expiry_time):
    try:
        os.makedirs("logs", exist_ok=True)
        data = _load_cache()
        if category not in data:
            data[category] = {}
        data[category][key] = expiry_time
        
        tmp_file = CACHE_FILE + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_file, CACHE_FILE)
    except Exception as e:
        print(f"⚠️ Warning: failed to save api_exhaustion_cache.json ({e})")
        if 'tmp_file' in locals() and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except:
                pass

def is_model_exhausted(category, key):
    cache = _load_cache()
    now = time.time()
    exhausted = cache.get(category, {})
    if key in exhausted:
        expiry = exhausted[key]
        if now < expiry:
            return True
    return False

def mark_model_exhausted(category, key, error_message):
    err_upper = str(error_message).upper()
    is_daily_limit = any(x in err_upper for x in ["RESOURCE_EXHAUSTED", "LIMIT", "QUOTA", "DAILY", "TPD"])
    
    if is_daily_limit:
        ttl = 12 * 3600  # 12 hours
        print(f"🚫 [CACHE] Caching {category} '{key}' for 12 hours (daily limit hit: {error_message})")
    else:
        ttl = 90  # 90 seconds (RPM rate limit)
        print(f"⚠️ [CACHE] Caching {category} '{key}' for 90 seconds (rate limit hit: {error_message})")
        
    _update_cache_entry(category, key, time.time() + ttl)

GROQ_TPD_LIMITS = {
    "llama-3.3-70b-versatile": 1_000_000,
    "qwen/qwen3-32b": 500_000,
    "openai/gpt-oss-20b": 500_000,
    "llama-3.1-8b-instant": 1_000_000,
    "openai/gpt-oss-120b": 500_000
}

def is_groq_model_near_limit(model_name):
    """Returns True if the Groq model has consumed 90%+ of its daily token limit."""
    try:
        from datetime import datetime
        cache = _load_cache()
        usage = cache.get("groq_token_usage", {}).get(model_name, {})
        limit = GROQ_TPD_LIMITS.get(model_name, 500_000)
        
        # Check if the cache date matches today's date
        today_str = datetime.now().strftime("%Y-%m-%d")
        if usage.get("date") == today_str:
            tokens_used = usage.get("tokens", 0)
            if tokens_used >= limit * 0.90:
                print(f"⚠️ [CACHE] {model_name} at {tokens_used}/{limit} TPD ({tokens_used/limit*100:.1f}%): pre-emptively skipping")
                return True
    except Exception as e:
        print(f"⚠️ Warning checking Groq token cache: {e}")
    return False

def _update_groq_token_usage(model_name, tokens_increment):
    """Adds the token count used by the Groq request to the local cache."""
    try:
        from datetime import datetime
        data = _load_cache()
        if "groq_token_usage" not in data:
            data["groq_token_usage"] = {}
            
        today_str = datetime.now().strftime("%Y-%m-%d")
        current = data["groq_token_usage"].get(model_name, {})
        if current.get("date") == today_str:
            new_tokens = current.get("tokens", 0) + tokens_increment
        else:
            new_tokens = tokens_increment
            
        data["groq_token_usage"][model_name] = {
            "tokens": new_tokens,
            "date": today_str
        }
        
        tmp_file = CACHE_FILE + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_file, CACHE_FILE)
        print(f"📈 [CACHE] Tracked Groq usage for {model_name}: {new_tokens} tokens used today.")
    except Exception as e:
        print(f"⚠️ Warning: failed to save Groq token usage to cache ({e})")


def score_hook_candidate(h: dict) -> float:
    """
    Algorithmic evaluation of hook candidates based on 2026 Shorts retention rules:
    - Optimal length: 4-8 words (spoken in <2s, before swipe). Heavy penalty if >8 words.
    - Zero filler phrases (e.g. 'In this video', 'Today we').
    - High-tension / curiosity power word bonuses.
    - Strong first word (verb, negative command, or high-focus pronoun).
    """
    text = (h.get("text") or "").strip()
    words = text.split()
    word_count = len(words)
    if word_count == 0:
        return -100.0

    score = 50.0

    # 1. Brevity penalty/reward: optimal is 4-8 words (<2s speech)
    if 4 <= word_count <= 7:
        score += 25.0
    elif word_count == 8:
        score += 15.0
    elif word_count < 4:
        score += 5.0
    else:  # > 8 words
        score -= (word_count - 8) * 8.0  # Heavy penalty for long hooks

    text_lower = text.lower()

    # 2. Filler words penalty
    filler_phrases = [
        "in this video", "today we", "let's talk about", "here is how", "check out",
        "did you know that", "i will show you", "watch this to", "have you ever heard"
    ]
    if any(fp in text_lower for fp in filler_phrases):
        score -= 40.0

    # 3. High-tension / curiosity power triggers (+8 pts each)
    power_triggers = [
        "stop", "never", "secret", "hidden", "illegal", "free", "warning",
        "delete", "exposed", "hack", "actually", "truth", "everyone", "nobody",
        "lie", "scam", "wrong", "mistake", "banned", "insane", "crazy", "shocking"
    ]
    for pt in power_triggers:
        if pt in text_lower:
            score += 8.0

    # 4. First word impact: verb, negative command, or high-focus pronoun
    first_word = words[0].lower().rstrip(".,!?")
    if first_word in ["stop", "never", "don't", "this", "your", "why", "how", "nobody", "everyone"]:
        score += 15.0

    # 5. Blend model self-assessed scores (if present)
    try:
        curiosity = float(h.get("curiosity_score") or 5)
        swipe_stop = float(h.get("swipe_stop_score") or 5)
        score += (curiosity + swipe_stop) * 1.5
    except (ValueError, TypeError):
        pass

    return score


class MultiAgentGenerationEngine:
    def __init__(self, client, context, slot, category, strategy_enhancement, is_longform, raw_articles=None, topic_type=None, failed_topics=None, run_index=0):
        self.client = client
        self.context = context
        self.slot = slot
        self.category = category
        self.strategy_enhancement = strategy_enhancement
        self.is_longform = is_longform
        self.raw_articles = raw_articles
        self.failed_topics = failed_topics if failed_topics is not None else []
        self.run_index = run_index
        if topic_type == "vaibhav":
            self.persona = VAIBHAV_SYSTEM_PERSONA
        elif topic_type == "student":
            self.persona = STUDENT_SYSTEM_PERSONA
        elif topic_type == "did_you_know":
            self.persona = DID_YOU_KNOW_SYSTEM_PERSONA
        else:
            self.persona = SYSTEM_PERSONA

    def _call_gemini(self, prompt, model=GEMINI_FLASH_MODEL):
        import os
        from google import genai

        # Priority 1-4: OpenRouter prioritized models
        try:
            from llm_fallback import call_openrouter
            openrouter_res = call_openrouter(
                prompt,
                topic_category=getattr(self, "category", None),
                context_text=str(getattr(self, "context", ""))[:1000]
            )
            if openrouter_res and isinstance(openrouter_res, dict):
                print("✅ Generation successful with OpenRouter priority model")
                return openrouter_res
        except Exception as e:
            print(f"⚠️ OpenRouter generation attempt exception: {e}")
        
        # Priority 5: Gemini rotation
        # Get list of API keys
        api_keys_env = os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", ""))
        api_keys = [k.strip() for k in api_keys_env.split(",") if k.strip()]
        if not api_keys:
            api_keys = [GEMINI_API_KEY]
            
        # Initialize models to try (Gemini 3 family with maintained legacy fallbacks)
        models_to_try = [model]
        if model == GEMINI_PRO_MODEL:
            models_to_try.extend([GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL, "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"])
        elif model == GEMINI_FLASH_MODEL:
            models_to_try.extend([GEMINI_FLASH_LITE_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite"])
        else:
            models_to_try.extend(["gemini-2.5-flash-lite"])
        models_to_try = list(dict.fromkeys(models_to_try))
            
        model_idx = 0
        key_idx = 0
        
        while models_to_try:
            current_model = models_to_try[model_idx % len(models_to_try)]
            current_key = api_keys[key_idx % len(api_keys)]
            
            try:
                # Initialize client with current key
                client = genai.Client(api_key=current_key)
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.8,
                        response_mime_type='application/json'
                    )
                )
                raw = response.text.strip()
                if "{" in raw and "}" in raw:
                    raw = raw[raw.find("{"):raw.rfind("}")+1]
                
                return json.loads(raw)
            except Exception as e:
                err_str = str(e).upper()
                # Handle Rate Limit (429), Overloaded (503), Depleted Quota (LIMIT: 0), or Not Found (404)
                if any(x in err_str for x in ["503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "429", "NOT_FOUND", "404", "LIMIT: 0", "QUOTA"]):
                    print(f"⚠️ [LOOP] Call failed ({current_model} with key {key_idx+1}/{len(api_keys)}): Rate Limit/Overload/Quota.")
                    key_idx += 1
                    
                    # If we have tried all keys for this model
                    if key_idx % len(api_keys) == 0:
                        print(f"⚠️ [LOOP] All keys exhausted for {current_model}. Removing from rotation.")
                        models_to_try.pop(model_idx % len(models_to_try))
                        # Do not increment model_idx since the list shrunk, so we automatically try the next model
                else:
                    print(f"⚠️ [LOOP] Call failed ({current_model}): {e}. Removing model from rotation.")
                    models_to_try.pop(model_idx % len(models_to_try))
                    key_idx = 0 # Reset key idx for the next model
                
        print("🚨 Gemini failed all attempts. Attempting fallback models...")
        from llm_fallback import call_fallback_chain
        fallback_res = call_fallback_chain(prompt, normalize=True)
        if fallback_res:
            return fallback_res

        print("🚨 All fallback models failed or not configured.")
        return None

    def execute(self, selection_instruction, prompt_requirements):
        # Use self.run_index for A/B testing format selection
        run_index = self.run_index
        max_selection_attempts = 3
        selection_attempts = 0
        local_failed_topics = []
        
        selected_headline = None
        selected_url = None
        
        while selection_attempts < max_selection_attempts:
            # We rebuild the avoid list dynamically if any selection was not unique
            current_context = self.context
            if local_failed_topics:
                avoid_block = "\n".join([f"- {t}" for t in local_failed_topics if t])
                # We prepend a critical instruction to the context
                current_context = (
                    f"CRITICAL: The following stories/topics were JUST rejected as duplicates. "
                    f"You MUST NOT select them under any circumstances. Select a DIFFERENT unique story:\n{avoid_block}\n\n"
                    + current_context
                )
            
            print(f"🎯 [AGENT 0] Selector Agent (Attempt {selection_attempts+1}/{max_selection_attempts}): Picking the single best story...")
            selector_prompt = SELECTOR_AGENT_TEMPLATE.format(
                persona=self.persona,
                selection_instruction=selection_instruction,
                news_context=current_context
            )
            selection = self._call_gemini(selector_prompt)
            if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
            
            if not selection or "selected_headline" not in selection:
                print("⚠️ Selector Agent failed. Using raw context fallback.")
                # If we have articles, pick the top one from raw_articles as fallback
                if self.raw_articles and len(self.raw_articles) > 0:
                    top = None
                    for art in self.raw_articles:
                        if isinstance(art, dict):
                            art_title = art.get("title", "")
                            art_url = art.get("url", "")
                        else:
                            art_title = str(art)
                            art_url = ""
                        if art_title in local_failed_topics or (art_url and art_url in local_failed_topics):
                            continue
                        # Also check uniqueness against tracker
                        is_uniq, _ = check_story_uniqueness(art_title, new_url=art_url)
                        if is_uniq:
                            top = art
                            break
                    if top:
                        if isinstance(top, dict):
                            selected_headline = top.get("title", "AI Tech Breakthrough")
                            selected_url = top.get("url", "")
                        else:
                            selected_headline = str(top)
                            selected_url = ""
                        print(f"🔄 Fallback to Top Unique Scored Article: {selected_headline}")
                        break
                
                selected_headline = "AI Tech Breakthrough"
                selected_url = ""
                break
            else:
                selected_headline = selection["selected_headline"]
                selected_url = selection.get("selected_url", "")
                selected_keywords = selection.get("keywords", [])
                
                # Check uniqueness against tracker
                is_unique, msg = check_story_uniqueness(selected_headline, new_keywords=selected_keywords, new_url=selected_url)
                if is_unique:
                    # Found a unique story!
                    break
                else:
                    print(f"⚠️ [SELECTOR] Selected story '{selected_headline}' is not unique: {msg}. Retrying...")
                    local_failed_topics.append(selected_headline)
                    if selected_headline not in self.failed_topics:
                        self.failed_topics.append(selected_headline)
                    if selected_url:
                        local_failed_topics.append(selected_url)
                        if selected_url not in self.failed_topics:
                            self.failed_topics.append(selected_url)
                    selection_attempts += 1
                    
        # Final safeguard uniqueness check
        final_keywords = selection.get("keywords", []) if (selection and isinstance(selection, dict)) else []
        is_unique, msg = check_story_uniqueness(selected_headline, new_keywords=final_keywords, new_url=selected_url)
        if not is_unique:
            print(f"🚨 [SELECTOR] Failed to select a unique story after {max_selection_attempts} attempts.")
            return None
            
        # ── CONTEXT ISOLATION (Fixes topic-screenshot mismatch) ───────────
        isolated_context = ""
        if self.raw_articles:
            # Find matching article in the original list to provide rich but isolated context
            for art in self.raw_articles:
                if art.get("url") == selected_url or art.get("title") == selected_headline:
                    isolated_context = (
                        f"Title: {art.get('title')}\n"
                        f"Description: {art.get('description')}\n"
                        f"Source: {art.get('source', {}).get('name')}\n"
                        f"URL: {art.get('url')}"
                    )
                    break
        
        if not isolated_context:
            # Fallback if no match found (e.g. search fallback)
            isolated_context = f"STORY: {selected_headline}\nSOURCE: {selected_url}"
            if "GEMINI SEARCH RESULTS" in self.context:
                # If in search mode, we must include the grounded text but we'll instruct the agent to focus.
                isolated_context += f"\n\nSEARCH CONTEXT:\n{self.context}"
        
        # ── CONTEXT SHARPENING (NEW) ──────────────────────────────────────
        # If we don't have rich RSS metadata, we MUST sharpen the search context
        # to prevent 'Hallucination Leakage' from other stories in the search result.
        print("🔬 [AGENT 0.5] Context Sharpener: Isolating target story facts...")
        sharpener_prompt = FACT_EXTRACTOR_TEMPLATE.format(
            persona=self.persona,
            target_headline=selected_headline,
            context=isolated_context # Pass the messy context to be sharpened
        )
        sharpened_data = self._call_gemini(sharpener_prompt)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        
        if sharpened_data and "core_narrative" in sharpened_data:
            isolated_context = (
                f"STORY: {selected_headline}\n"
                f"SOURCE: {selected_url}\n\n"
                f"ISOLATED FACTS:\n{json.dumps(sharpened_data, indent=2)}"
            )
            print(f"✨ Context sharpened successfully for: {selected_headline}")
        else:
            print("⚠️ Context Sharpener failed. Falling back to raw isolation.")

        additional_instr = ""
        if self.context and "ADDITIONAL INSTRUCTIONS:" in self.context:
            parts = self.context.split("ADDITIONAL INSTRUCTIONS:")
            if len(parts) > 1:
                additional_instr = f"\n\nADDITIONAL INSTRUCTIONS:\n{parts[1].strip()}"

        selected_context = (
            f"STRICT INSTRUCTION: You MUST ONLY research and write about the following story. "
            f"IGNORE all other news articles mentioned in any previous context.\n\n"
            f"TARGET STORY:\n{isolated_context}"
            f"{additional_instr}"
        )
        print(f"🔒 Isolated Context for downstream agents: {len(isolated_context)} chars")
        print(f"✅ Selected Story: {selected_headline}")

        print("🕵️ [AGENT 1] Research Agent: Extracting narrative elements...")
        research_prompt = RESEARCH_AGENT_TEMPLATE.format(
            persona=self.persona,
            news_context=selected_context
        )
        research = self._call_gemini(research_prompt)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not research: return None

        print("🪝 [AGENT 2] Hook Agent: Generating A/B test hook variants...")
        
        # Use analytics to select optimized patterns for this category
        from hook_analytics import select_hook_patterns_for_category, get_optimized_hook_prompt
        optimized_patterns = select_hook_patterns_for_category(self.category, num_patterns=3)
        
        # Generate analytics-optimized hook prompt
        hook_prompt = get_optimized_hook_prompt(self.category, research, persona=self.persona)
        
        hooks_data = self._call_gemini(hook_prompt)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not hooks_data: return None
        
        # Store selected patterns for tracking
        script_data_hook_patterns = optimized_patterns
        
        # Robust hook extraction across all potential LLM output structures
        all_hooks = []
        ab_variants_structured = []

        if isinstance(hooks_data, dict) and "ab_test_variants" in hooks_data:
            raw_variants = hooks_data["ab_test_variants"]
            if isinstance(raw_variants, list):
                for idx, v in enumerate(raw_variants):
                    if isinstance(v, dict):
                        var_id = v.get("variant_id", chr(65 + idx))
                        var_pat = v.get("pattern", "unknown")
                        v_hooks = v.get("hooks", [])
                        if isinstance(v_hooks, list):
                            for h in v_hooks:
                                if isinstance(h, dict):
                                    text = h.get("text") or h.get("hook") or ""
                                    if text:
                                        all_hooks.append({
                                            "text": str(text).strip(),
                                            "variant_id": var_id,
                                            "pattern": var_pat,
                                            "curiosity_score": h.get("curiosity_score", 5),
                                            "emotional_trigger_score": h.get("emotional_trigger_score", 5),
                                            "swipe_stop_score": h.get("swipe_stop_score", h.get("curiosity_score", 5))
                                        })
                                elif isinstance(h, str) and h.strip():
                                    all_hooks.append({
                                        "text": h.strip(),
                                        "variant_id": var_id,
                                        "pattern": var_pat,
                                        "curiosity_score": 5,
                                        "emotional_trigger_score": 5,
                                        "swipe_stop_score": 5
                                    })
                        elif isinstance(v.get("text") or v.get("hook"), str):
                            text = v.get("text") or v.get("hook")
                            all_hooks.append({
                                "text": str(text).strip(),
                                "variant_id": var_id,
                                "pattern": var_pat,
                                "curiosity_score": v.get("curiosity_score", 5),
                                "emotional_trigger_score": v.get("emotional_trigger_score", 5),
                                "swipe_stop_score": v.get("swipe_stop_score", 5)
                            })
                        ab_variants_structured.append(v)
                    elif isinstance(v, str) and v.strip():
                        var_id = chr(65 + idx)
                        all_hooks.append({
                            "text": v.strip(),
                            "variant_id": var_id,
                            "pattern": "general",
                            "curiosity_score": 5,
                            "emotional_trigger_score": 5,
                            "swipe_stop_score": 5
                        })
                        ab_variants_structured.append({
                            "variant_id": var_id,
                            "pattern": "general",
                            "hooks": [{"text": v.strip(), "curiosity_score": 5, "emotional_trigger_score": 5}]
                        })

        if not all_hooks and isinstance(hooks_data, dict):
            # Check for legacy "hooks" array or direct keys
            hooks_list = hooks_data.get("hooks", [])
            if isinstance(hooks_list, list):
                for h in hooks_list:
                    if isinstance(h, dict):
                        text = h.get("text") or h.get("hook") or ""
                        if text:
                            all_hooks.append({
                                "text": str(text).strip(),
                                "variant_id": "A",
                                "pattern": "general",
                                "curiosity_score": h.get("curiosity_score", 5),
                                "emotional_trigger_score": h.get("emotional_trigger_score", 5),
                                "swipe_stop_score": h.get("swipe_stop_score", 5)
                            })
                    elif isinstance(h, str) and h.strip():
                        all_hooks.append({
                            "text": h.strip(),
                            "variant_id": "A",
                            "pattern": "general",
                            "curiosity_score": 5,
                            "emotional_trigger_score": 5,
                            "swipe_stop_score": 5
                        })
            elif isinstance(hooks_data.get("hook") or hooks_data.get("text"), str):
                text = hooks_data.get("hook") or hooks_data.get("text")
                all_hooks.append({
                    "text": str(text).strip(),
                    "variant_id": "A",
                    "pattern": "general",
                    "curiosity_score": 5,
                    "emotional_trigger_score": 5,
                    "swipe_stop_score": 5
                })

        if not all_hooks and isinstance(hooks_data, list):
            for idx, item in enumerate(hooks_data):
                if isinstance(item, dict):
                    text = item.get("text") or item.get("hook") or ""
                    if text:
                        all_hooks.append({
                            "text": str(text).strip(),
                            "variant_id": item.get("variant_id", chr(65 + idx)),
                            "pattern": item.get("pattern", "general"),
                            "curiosity_score": item.get("curiosity_score", 5),
                            "emotional_trigger_score": item.get("emotional_trigger_score", 5),
                            "swipe_stop_score": item.get("swipe_stop_score", 5)
                        })
                elif isinstance(item, str) and item.strip():
                    all_hooks.append({
                        "text": item.strip(),
                        "variant_id": chr(65 + idx),
                        "pattern": "general",
                        "curiosity_score": 5,
                        "emotional_trigger_score": 5,
                        "swipe_stop_score": 5
                    })

        if not all_hooks:
            print("⚠️ Could not extract valid hooks from Hook Agent response.")
            return None

        script_data_ab_variants = ab_variants_structured if ab_variants_structured else None

        best_hook = max(all_hooks, key=score_hook_candidate)
        hook_text = best_hook.get('text', '')
        hook_variant = best_hook.get('variant_id', 'A')
        hook_pattern = best_hook.get('pattern', 'general')
        hook_words = len(hook_text.split())
        print(f"🎯 Selected Hook ({hook_words} words) [Variant {hook_variant} - {hook_pattern}]: {hook_text}")
        if script_data_ab_variants:
            for v in script_data_ab_variants:
                v_id = v.get('variant_id', '')
                v_pat = v.get('pattern', '')
                v_count = len(v.get('hooks', [])) if isinstance(v.get('hooks'), list) else 1
                print(f"   📊 Variant {v_id} ({v_pat}): {v_count} hooks")

        # Alternate between formats for A/B testing (even=Result-First, odd=Problem-First)
        script_format = "Result-First" if (run_index % 2 == 0) else "Problem-First"
        narrative_template = NARRATIVE_AGENT_TEMPLATE_RESULT_FIRST if (run_index % 2 == 0) else NARRATIVE_AGENT_TEMPLATE_PROBLEM_FIRST
        print(f"📝 [AGENT 3] Fact Script Generator: Writing {script_format} script (run_index={run_index})...")

        # Fetch top-performing hooks for few-shot examples (feedback loop closure)
        top_hooks_examples = ""
        try:
            top_hooks = get_top_hooks_for_category(self.category, top_n=3, min_views=50)
            if top_hooks:
                examples_list = []
                for i, hook in enumerate(top_hooks, 1):
                    examples_list.append(f"  Example {i} ({hook['pattern']}/{hook['variant']}, {hook['views']} views, {hook['retention']:.0%} ret): \"{hook['text']}\"")
                top_hooks_examples = "\n\nTOP-PERFORMING HOOKS FROM HISTORICAL DATA (use as few-shot inspiration for tone/structure):\n" + "\n".join(examples_list)
                print(f"🔁 Injected {len(top_hooks)} top-performing hooks as few-shot examples")
            else:
                print("🔁 No historical hook data yet (first runs)")
        except Exception as e:
            print(f"⚠️ Could not fetch top hooks: {e}")

        narrative_prompt = narrative_template.format(
            persona=self.persona,
            research_json=json.dumps(research),
            selected_hook=hook_text,
            selection_instruction=selection_instruction
        ) + top_hooks_examples
        narrative = self._call_gemini(narrative_prompt, model=GEMINI_PRO_MODEL)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not narrative: return None

        try:
            from config import SHORTS_LANGUAGE
        except Exception:
            SHORTS_LANGUAGE = "ta"
        is_tamil_short = (not self.is_longform) and str(SHORTS_LANGUAGE).lower().startswith("ta")
        tamil_agent_guard = (
            "\n\nCRITICAL LANGUAGE & ENDING LOCK: Keep the ENTIRE spoken script, hook_text, and subtitle_chunks[].text "
            "in NATURAL SPOKEN TAMIL (தமிழ் Unicode script — NEVER rewrite into English). "
            "ALWAYS end with a COMPLETE, grammatically finished Tamil closing sentence (e.g. a crisp payoff + short question like 'இதை நீங்க ட்ரை பண்ணுவீங்களா? கமெண்ட்ல சொல்லுங்க!') — NEVER end abruptly or mid-sentence. "
            "Keep only tech brand names (AI, Apple, Google, GitHub, GPU) and visual prompts/keywords in English."
        ) if is_tamil_short else ""

        print("⚡ [AGENT 4] Retention Optimizer: Maximizing pacing and curiosity density...")
        retention_prompt = RETENTION_OPTIMIZER_TEMPLATE.format(
            persona=self.persona + tamil_agent_guard,
            narrative_json=json.dumps(narrative)
        )
        optimized = self._call_gemini(retention_prompt, model=GEMINI_PRO_MODEL)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not optimized: return None

        # ── PHASE 2: RETENTION SCIENTIST (Agent 4.5) ──────────────────────────
        print("🧬 [AGENT 4.5] Retention Scientist: Injecting proven retention patterns...")
        retention_sci_prompt = RETENTION_SCIENTIST_TEMPLATE.format(
            persona=self.persona + tamil_agent_guard,
            optimized_script=optimized.get("optimized_script", "")
        )
        retention_result = self._call_gemini(retention_sci_prompt, model=GEMINI_PRO_MODEL)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        
        retention_map = {}
        if retention_result and "retention_enhanced_script" in retention_result:
            optimized["optimized_script"] = retention_result["retention_enhanced_script"]
            retention_map = retention_result.get("retention_map", {})
            cgr = retention_map.get("curiosity_gap_ratio", 0)
            loops = len(retention_map.get("open_loops", []))
            interrupts = len(retention_map.get("pattern_interrupts", []))
            print(f"   ✅ Retention: {loops} open loops, {interrupts} pattern interrupts, {cgr:.0%} curiosity gap ratio")
        else:
            print("   ⚠️ Retention Scientist failed (non-fatal). Using optimizer output directly.")

        print("🗣️ [AGENT 5] Humanizer Agent: Fixing AI cadence and returning final schema...")
        # Inject the selected headline and URL back into the requirements if they are missing
        refined_requirements = prompt_requirements
        if "original_news_headline" in refined_requirements:
            refined_requirements = refined_requirements.replace('"original_news_headline": "Exact headline"', f'"original_news_headline": "{selected_headline}"')
        if "original_news_url" in refined_requirements:
            refined_requirements = refined_requirements.replace('"original_news_url": "Direct article URL"', f'"original_news_url": "{selected_url}"')

        humanizer_prompt = HUMANIZER_AGENT_TEMPLATE.format(
            persona=self.persona + tamil_agent_guard,
            optimized_script=optimized.get("optimized_script", ""),
            news_context=selected_context,
            schema_requirements=refined_requirements + tamil_agent_guard
        )
        final_script = self._call_gemini(humanizer_prompt, model=GEMINI_PRO_MODEL)
        if not final_script and optimized and optimized.get("optimized_script"):
            print("⚠️ [AGENT 5] Humanizer JSON failed; recovering cleanly from Agent 4 optimized script.")
            opt_text = str(optimized.get("optimized_script", "")).strip()
            final_script = {
                "title": selected_headline[:60],
                "title_options": [selected_headline[:60]],
                "description": selected_headline,
                "script": opt_text,
                "hook_text": hook_text or " ".join(opt_text.split()[:8]),
                "original_news_headline": selected_headline,
                "original_news_url": selected_url,
                "sub_category": self.category,
                "keywords": [self.category, "Tech News"],
                "hashtags": ["#TechNews", "#Technology", "#Shorts"],
                "phonetic_pronunciation_map": {},
                "subtitle_chunks": [],
            }
        
        if final_script:
            # Hard Tamil Packaging Gate: ensure script, title, AND hook_text are all in Tamil
            if is_tamil_short:
                raw_sc = str(final_script.get("script") or "")
                raw_title = str(final_script.get("title") or "")
                raw_hook = str(final_script.get("hook_text") or "")

                def _ta_count(s: str) -> int:
                    return sum(1 for ch in s if "\u0b80" <= ch <= "\u0bff")

                sc_ta = _ta_count(raw_sc)
                sc_en = sum(1 for ch in raw_sc if "a" <= ch.lower() <= "z")
                need_sc = sc_ta < max(30, int(0.4 * (sc_ta + sc_en)))
                need_title = _ta_count(raw_title) < 4
                need_hook = _ta_count(raw_hook) < 4

                if need_sc or need_title or need_hook:
                    print(f"⚠️ [Tamil Gate] Fixing English leak (script={need_sc}, title={need_title}, hook={need_hook})...")
                    trans_prompt = (
                        "Adapt this YouTube Short into 100% natural, punchy SPOKEN TAMIL "
                        "(தமிழ் — conversational Chennai/Coimbatore tech-creator style, zero robotic intros like 'வணக்கம் நண்பர்களே').\n"
                        "- Convert any USD ($) amounts to approximate Indian Rupees (₹).\n"
                        "- End 'script' with a COMPLETE, grammatically finished Tamil closing sentence + short question.\n"
                        "- 'title' must be a scroll-stopping Tamil YouTube Short title (<= 55 chars, max 1 emoji, may keep short brand names like iPhone/AI/Samsung).\n"
                        "- 'hook_text' must be the punchy first 4-7 Tamil words of the script.\n"
                        "Return ONLY valid JSON with exact keys:\n"
                        '{"title": "<Tamil title>", "hook_text": "<4-7 Tamil words>", "script": "<50-72 word spoken Tamil script>"}\n\n'
                        f"Source title: {raw_title}\n"
                        f"Source hook: {raw_hook}\n"
                        f"Source script:\n{raw_sc}"
                    )
                    translated = self._call_gemini(trans_prompt, model=GEMINI_FLASH_MODEL or "gemini-2.5-flash")
                    if isinstance(translated, dict):
                        if need_sc and translated.get("script") and _ta_count(str(translated["script"])) >= 25:
                            final_script["script"] = str(translated["script"]).strip()
                        if need_title and translated.get("title") and _ta_count(str(translated["title"])) >= 4:
                            final_script["title"] = str(translated["title"]).strip()
                            final_script["title_options"] = [final_script["title"]]
                        if translated.get("hook_text") and _ta_count(str(translated["hook_text"])) >= 4:
                            final_script["hook_text"] = str(translated["hook_text"]).strip()
                        print("✅ [Tamil Gate] Aligned script, title, and hook_text to Tamil!")

                # Fallback: if hook_text is STILL English, derive it from the first 6 Tamil words of script
                if _ta_count(str(final_script.get("hook_text") or "")) < 4 and _ta_count(str(final_script.get("script") or "")) >= 15:
                    final_script["hook_text"] = " ".join(str(final_script["script"]).split()[:6])

            # Final safety check: ensure the headline/url are set correctly in the final object
            if not final_script.get("original_news_headline") or final_script.get("original_news_headline") == "Exact headline":
                final_script["original_news_headline"] = selected_headline
            if not final_script.get("original_news_url") or final_script.get("original_news_url") == "Direct article URL":
                final_script["original_news_url"] = selected_url
            
            # Attach A/B test hook variants for YouTube A/B testing
            if 'script_data_ab_variants' in locals() and script_data_ab_variants:
                final_script["ab_test_hook_variants"] = script_data_ab_variants
                print(f"📊 A/B Test Variants attached: {len(script_data_ab_variants)} variants")
            
            # Attach selected hook pattern info for analytics tracking
            if 'script_data_hook_patterns' in locals() and script_data_hook_patterns:
                final_script["hook_patterns_used"] = script_data_hook_patterns
            
            # Attach selected hook info (from best_hook selection — never overwrite a Tamil hook_text with English!)
            if 'hook_pattern' in locals() and 'hook_variant' in locals():
                final_script["hook_pattern"] = hook_pattern
                final_script["hook_variant"] = hook_variant
                if not is_tamil_short or sum(1 for ch in str(hook_text) if "\u0b80" <= ch <= "\u0bff") >= 4:
                    final_script["hook_text"] = hook_text
                print(f"📊 Hook tracking: pattern={hook_pattern}, variant={hook_variant}")
            
            # ── PHASE 2: Attach retention_map to the final script for downstream use ──
            if retention_map:
                final_script["retention_map"] = retention_map
            
            # Track which script format was used for A/B testing analytics
            script_format = "Result-First" if (run_index % 2 == 0) else "Problem-First"
            final_script["script_format"] = script_format
            print(f"📊 Script format: {script_format} (run_index={run_index})")
            
            print("⭐ [PIPELINE] Multi-Agent script generation completed successfully.")
        return final_script
