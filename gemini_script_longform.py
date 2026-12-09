"""
gemini_script_longform.py — Chaptered Deep-Dive Script Generation Pipeline.

CHAPTERED FORMAT OVERHAUL (2026-07):
  - Replaced 8-topic compilation with chaptered deep-dive (Fireship/MKBHD/Johnny Harris)
  - 4-agent pipeline: Topic Discovery → Research → Chaptered Script → Retention+Humanizer
  - Supports two modes: "single" (1 deep story) and "multi" (2-3 linked stories)
  - Output includes chapters[] with visual_beats[] for memory-efficient chunk rendering

Agents:
  0. Topic Discovery Agent — Finds the richest story (or 2-3 linked stories)
  1. Research Agent — Deep-researches selected story/stories
  2. Chaptered Script Architect — Writes 3-5 chapter cold-open-to-payoff script
  3. Retention Optimizer + Humanizer — Combined pass with chapter-preservation guard
"""

from google import genai
from google.genai import types
import json
import os
import time
import random
from datetime import datetime
from config import (
    GEMINI_API_KEY, LOGS_DIR,
    GEMINI_PRO_MODEL, GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL,
    GEMINI_RPM_SLEEP
)
from topic_tracker import load_tracker, check_story_uniqueness
from llm_fallback import call_fallback_chain, call_fallback_chain as call_fallback_model
from config_longform import (
    LONGFORM_MAX_CHAPTERS, LONGFORM_VISUAL_BEATS_PER_CHAPTER,
    LONGFORM_WORD_COUNT_TARGET, LONGFORM_TARGET_AUDIO_DURATION,
    LONGFORM_TRACKER_FILE, LONGFORM_COLD_OPEN_DURATION,
    LONGFORM_CREATOR_ARCHETYPES, get_next_creator_archetype,
    get_topic_depth_mode
)
from humanizer_engine import verify_and_humanize_script, HumanizerAuditor


# ═══════════════════════════════════════════════════════════════════════════════
# PROMPT TEMPLATES & ROTATING 1M+ VIEW CREATOR ARCHETYPES
# ═══════════════════════════════════════════════════════════════════════════════

def get_creator_persona(archetype="FIRESHIP_FAST") -> str:
    """Builds a customized high-performing system persona based on the rotated creator archetype."""
    archetype_flavors = {
        "FIRESHIP_FAST": """CREATOR STYLE: Fireship / NetworkChuck (High-Density, Satirical & Pragmatic)
- Fast-paced (140-155 WPM), cynical and entertaining developer perspective.
- Direct reality check on corporate hype: "Let's be real," "Marketing called this magic, but it's literally just..."
- Highlight terminal commands, code architecture, speedrun benchmarks, and actionable dev takeaways.
- Include subtle self-deprecating developer humor and meme-level clarity.
- Student/Career Angle: How engineers and students can run this locally without paying big cloud bills.""",

        "CLEO_INVESTIGATIVE": """CREATOR STYLE: Cleo Abram / Vox / Johnny Harris (Optimistic Investigative Journey)
- Narrative-driven, journalistic optimism. Frame technology as an exciting human adventure rather than impending doom.
- Visual storytelling: Connect historical breakthroughs to today's moment with clear chronological timelines.
- Focus on the fascinating question of *how* and *why* this was built, and what it unlocks for humanity.
- Tone is warm, curious, deeply intelligent, and inspiring.
- Student/Career Angle: Why this paradigm shift creates completely new career paths for anyone entering tech today.""",

        "VERITASIUM_MYSTERY": """CREATOR STYLE: Veritasium / Mark Rober (Curiosity & Counterintuitive Paradox)
- Hook the audience with a paradox, counterintuitive riddle, or startling misconception ("Why adding more memory actually makes this slower").
- Structure as a scientific investigation: Pose the hypothesis, show where conventional wisdom fails, test the evidence, and reveal the counterintuitive truth.
- Build tension between chapters with unresolved questions that demand the next answer.
- Student/Career Angle: The foundational CS concept that 90% of students and junior engineers get backwards.""",

        "STUDENT_PROJECT": """CREATOR STYLE: Student & Builder Magnet (NeetCode / Theo t3.gg / FreeCodeCamp)
- Actionable, empowering, weekend-project focus for students, self-taught devs, and aspiring engineers.
- Core value proposition: "How you can build this this weekend for $0 on your laptop."
- Break down open-source GitHub repos, free API tiers, system architecture diagrams, and resume portfolio value.
- Highlight common beginner pitfalls: "The trap junior devs make when implementing this."
- Direct interview talking points: "If this comes up in a system design interview, here is how you explain it." """
    }

    selected_flavor = archetype_flavors.get(archetype, archetype_flavors["FIRESHIP_FAST"])

    return f"""Role: You are an elite YouTube tech creator producing a 16:9 chaptered deep-dive video (strictly 2 to 3 minutes / 120-180 seconds).

{selected_flavor}

Format: 16:9 Landscape, strictly 2 to 3 minutes duration only (120-180 seconds, 280-420 words), chaptered deep-dive.

Tone & Personality: Dense, conversational, human, and authentic. Have real opinions: react to facts with genuine surprise, skepticism, or excitement. Vary sentence rhythm: mix punchy 4-word statements with flowing 15-word explanations. Use natural contractions (it's, you're, don't, can't, wouldn't). Do NOT sound like an AI assistant or PR press release.

Target Audience: Tech students, software engineers, founders, and curious tech enthusiasts worldwide.

MANDATORY "ELI5" (EXPLAIN LIKE I'M 5) ANALOGY RULE:
- Every abstract or complex concept MUST use a real-world physical metaphor that anyone can instantly visualize.
- Examples:
  * Server concurrency -> rush-hour highway traffic or airport security queues
  * Context window / token limit -> physical desk space that gets cluttered or a whiteboard
  * Vector embeddings -> organizing a supermarket by taste and cooking style instead of alphabetical aisles
  * Quantization / compression -> packing travel luggage using vacuum compression bags
  * Mixture-of-Experts -> a Michelin-star restaurant kitchen with specialized line cooks
- Never present abstract jargon without immediately grounding it in a tactile, everyday physical comparison.

STRICT ANTI-AI "HUMANIZER" CONSTRAINTS (Wikipedia AI Cleanup Guidelines):
- First sentence must immediately state high stakes or an intriguing question. NO greetings, NO "hey guys", NO channel intros.
- Hard constraint: ZERO em dashes (—), en dashes (–), spaced em dashes, or double hyphens. Use commas, colons, or periods.
- Do NOT use AI buzzwords: "delve", "fostering", "tapestry", "intricate", "pivotal", "vibrant", "enduring", "enhance", "additionally", "landscape", "testament", "underscore", "showcase", "groundbreaking", "breathtaking", "crucial".
- Do NOT use copula avoidance: replace "serves as", "stands as", "is a testament to", "boasts a" with simple "is", "has", "shows".
- Do NOT use negative parallelisms: replace "Not only... but also..." or "It's not just about X, it's..." with direct active statements.
- Do NOT use passive voice or subjectless fragments ("No configuration needed" -> "You don't need any configuration").
- Avoid vague attributions: "Experts say", "Industry reports". Name specific people/companies or cut the claim.
- Do NOT force descriptions into groups of three (rule of three).
- Use strategic vocal punctuation (commas for breath pauses, ellipses for suspense, ALL CAPS on key punchy words)."""

SYSTEM_PERSONA_LONGFORM = get_creator_persona("FIRESHIP_FAST")

TOPIC_DISCOVERY_SINGLE_TEMPLATE = """{persona}

TOPIC DISCOVERY AGENT TASK (SINGLE DEEP STORY MODE):
Find the ONE story from the last 72 hours with the most depth, narrative potential, and utility for a broad tech audience. This story must be rich enough to sustain a 2 to 3 minute chaptered deep-dive.

MASS APPEAL & HIGH-REACH PRIORITIZATION (1M+ VIEWS CRITERIA):
- Prioritize stories with high personal stakes for everyday viewers: consumer tech, smartphone features, battery life, privacy protections, security leaks, scam warnings, developer workflows, local open-source tools ($0 setups), tangible breakthroughs.
- Demote narrow academic benchmark fine-tuning papers that only 100 researchers care about.
- Universal & Gender-Inclusive Appeal: Choose topics that speak to practical daily utility, curiosity, and empowerment rather than male-skewed overclocking/hardware niches.
- The "Personal Impact Factor": The story must answer: "How does this change the viewer's device, privacy, money, job, or workflow right now?"

Prioritize stories that have:
1. A specific, surprising claim or data point (not just "company X released Y")
2. A clear "why this matters" angle with real consequences
3. Enough technical depth for 2-3 chapters of analysis
4. A strong hook that works as a cold open

SOURCES TO ANALYZE:
{news_context}

AVOIDANCE LIST (DO NOT select topics similar to these):
{avoid_list}

Return ONLY a JSON object:
{{
  "selected_stories": [
    {{
      "headline": "The specific story headline",
      "source_url": "Direct source URL",
      "source_name": "Company or publication name",
      "why_this_story": "2-3 sentences on why this has the most depth, mass reach, and narrative potential",
      "search_keywords": ["keyword1", "keyword2", "keyword3"],
      "suggested_chapters": ["Chapter angle 1", "Chapter angle 2", "Chapter angle 3"]
    }}
  ],
  "depth_mode": "single"
}}"""


TOPIC_DISCOVERY_MULTI_TEMPLATE = """{persona}

TOPIC DISCOVERY AGENT TASK (MULTI-STORY MODE):
Find 2-3 stories from the last 72 hours that are THEMATICALLY CONNECTED by a single throughline. Do NOT combine unrelated stories. The throughline must be a genuine shared trend, cause, or consequence.

MASS APPEAL & HIGH-REACH PRIORITIZATION (1M+ VIEWS CRITERIA):
- Prioritize topics affecting the viewer personally: consumer tech changes, smartphone updates, privacy leaks, everyday AI tools, developer speedruns, $0 open-source setups.
- Demote obscure academic benchmark papers with zero everyday relevance.
- Universal Appeal: Speak to practical human needs (privacy, money, safety, speed, creativity).

Examples of valid throughlines:
- "Three companies all racing to solve the same problem this week"
- "A single technical breakthrough that triggered reactions across the industry"
- "Multiple signals pointing to the same fundamental shift in AI"

Examples of INVALID combinations (do not do this):
- Random unrelated AI news crammed together
- Stories linked only by "they're all about AI"

SOURCES TO ANALYZE:
{news_context}

AVOIDANCE LIST (DO NOT select topics similar to these):
{avoid_list}

Return ONLY a JSON object:
{{
  "selected_stories": [
    {{
      "headline": "Story headline",
      "source_url": "Direct source URL",
      "source_name": "Company or publication name",
      "why_this_story": "How this connects to the throughline and why it matters to everyday viewers",
      "search_keywords": ["keyword1", "keyword2"]
    }}
  ],
  "throughline": "The single sentence that connects all selected stories",
  "depth_mode": "multi"
}}"""


RESEARCH_TEMPLATE = """{persona}

RESEARCH AGENT TASK:
Deep-research the following story. Go beyond the headline. Find the technical details, data points, competitive context, and real implications that make this story worth 2 to 3 minutes of someone's time.

TARGET STORY: {headline}
SOURCE URL: {source_url}
ADDITIONAL CONTEXT:
{context}

Find:
1. Specific technical details, architecture decisions, or implementation specifics
2. Concrete numbers: benchmarks, costs, speeds, user counts, funding amounts
3. Competitive context: who else is doing this, how does it compare
4. The "so what": real consequences for engineers, founders, or the industry
5. Any contrarian angles or criticisms worth addressing
6. Historical context: what came before, why now

Return ONLY a JSON object:
{{
  "core_narrative": "A detailed 3-4 paragraph summary with specific facts and numbers",
  "technical_details": ["Detail 1 with specific numbers", "Detail 2"],
  "competitive_context": "How this compares to alternatives",
  "implications": ["Real consequence 1", "Real consequence 2"],
  "contrarian_angles": ["Criticism or counterpoint worth addressing"],
  "key_numbers": ["$X funding", "Y% improvement", "Z users"],
  "chapter_angles": ["Suggested angle for chapter 1", "Angle 2", "Angle 3"]
}}"""


CHAPTERED_SCRIPT_TEMPLATE = """{persona}

CHAPTERED SCRIPT ARCHITECT TASK:
Write the full narration script for a chaptered deep-dive YouTube video.

{story_context}

STRUCTURAL RULES (non-negotiable):

1. COLD OPEN HOOK (0-15s): Start with the single sharpest, most specific claim or question from the story. No channel intro, no "hey guys welcome back." The hook must be answerable only by watching further.

2. NAME THE SPECIFIC TOOL/MODEL EARLY (CRITICAL): Within the FIRST 10-15 seconds (first 2-3 sentences), you MUST explicitly name the specific tool, model, framework, app, or setting being discussed (e.g., "DeepSeek-V3", "Ollama", "Claude 3.7", "Apple Intelligence"). Do NOT speak abstractly about "an AI model" or "this new tool" without naming it.

3. 2 TO 3 CHAPTERS WITH OPEN-LOOP BRIDGES: Each chapter is a self-contained beat that:
   - Answers ONE sub-question completely with its own mini-payoff or "aha" moment.
   - Micro-Cliffhanger Bridges: Chapter 1 MUST end with an unresolved question or tension that requires Chapter 2 to answer. Chapter 2 MUST end with a high-stakes question pulling into Chapter 3. This eliminates mid-video drop-off and secures >70% average percentage viewed (APV).
   - Naturally escalates in stakes from Chapter 1 to the final chapter.

4. STRICT DURATION (2 TO 3 MINUTES ONLY): Target range: {min_words}-{max_words} words (~{min_min}-{max_min} minutes at 140 WPM). Never exceed 3 minutes or fall short of 2 minutes. Write tightly, punchily, with no fluff.

5. VISUAL ECONOMY: Write in beats that can each hold ONE strong supporting visual for 8-15 seconds of narration. Do NOT fragment into one visual per sentence. Group related claims into a single narrated beat. Max {max_beats} visual beats per chapter.

6. PACING: Short sentences, active voice, varied rhythm (punchy 4-word statements mixed with clear 12-word explanations), no throat-clearing. If a sentence doesn't add a new fact, stake, or turn, remove it.

7. ENDING & PAYOFF: Close the final chapter with a direct practical payoff (e.g. how the viewer can use, test, or protect themselves with this today), then a single-sentence takeaway, then a natural CTA: "If you found this useful, subscribe for more deep-dives like this. I'll see you in the next one."

8. PROVOCATIVE HIGH-FOMO & CURIOSITY TITLES (MANDATORY):
   - Every title must trigger Fear Of Missing Out (FOMO), extreme urgency, or everyday human curiosity.
   - Non-technical and broad audiences respond to everyday curiosity, personal safety, money, jobs, and wonder:
     * Everyday Device / Feature Hook: "Your iPhone/Phone Is About to Change and Nobody Noticed" or "The Hidden AI Feature Already Running on Your Device"
     * The Quiet Ban / Corporate Move: "Why Companies Are Quietly Banning This Popular AI Tool" or "Why Top Tech Firms Just Banned [Tool]"
     * The Real Truth / Safety Reality: "Is This New AI Tech Actually Safe? Here Is The Truth" or "The Dark Side of [Tool] Nobody Mentions"
     * The Obsolescence Threat: "If You Aren't Using [Tool], You're Already Behind" or "Why Senior Engineers Are Quietly Quitting [Old Tool]"
     * The Fatal Danger: "The Fatal Architecture Mistake Breaking 90% of AI Apps" or "Don't Deploy [X] Until You Watch This"
   - It MUST create an open cognitive loop that can ONLY be resolved by watching the complete video to the end.
   - Length: Strictly 50 to 72 characters (optimal for mobile and desktop YouTube feeds).

9. ENFORCE THE "ELI5" ANALOGY RULE:
   - Throughout every chapter, ground every abstract concept into a real physical metaphor (highways, desk space, restaurant kitchens, physical luggage).

Return ONLY valid JSON matching this schema exactly:
{{
  "title": "High-FOMO provocative YouTube title (50-72 chars, creates urgency and compels full watch)",
  "title_options": [
    "High-FOMO Title 1 (Obsolescence angle e.g. 'If You Aren\'t Using X, You\'re Already Behind')",
    "High-FOMO Title 2 (Curiosity/Safety angle e.g. 'Why Companies Are Quietly Banning X')",
    "High-FOMO Title 3 (Everyday Impact angle e.g. 'Your Device Is About to Get This AI Feature')"
  ],
  "script": "The FULL narration script, all chapters concatenated. No headers or labels inside the script text.",
  "description": "2-3 sentence video description for YouTube",
  "sub_category": "e.g. AI Models, Security, Open Source, Developer Tools",
  "chapters": [
    {{
      "chapter_number": 1,
      "chapter_title": "Short label e.g. 'The Claim That Started It All'",
      "chapter_text": "The narration text for just this chapter",
      "approx_start_seconds": 0,
      "visual_beats": [
        {{
          "beat_text": "The sub-portion of narration this visual covers (8-15s worth)",
          "visual_direction": "What should be shown: screenshot of X, diagram showing Y, B-roll of Z. Be specific."
        }}
      ]
    }}
  ],
  "fact_timestamps": [
    {{"topic": "Chapter title or section label", "approx_start_seconds": 0}}
  ],
  "subtitle_chunks": [
    {{"text": "1-3 word subtitle chunk", "start": 0.0, "end": 1.5}}
  ],
  "longform_topics": [
    {{"headline": "Source story headline", "source_name": "Source name", "source_url": "URL"}}
  ],
  "keywords": ["keyword1", "keyword2", "keyword3"],
  "hashtags": ["#hashtag1", "#hashtag2"],
  "people": [{{"name": "Person mentioned in script"}}],
  "companies_mentioned": [{{"name": "Company name"}}],
  "phonetic_pronunciation_map": {{"unusual_word": "phonetic spelling"}},
  "comment_hook": "A provocative question to pin as first comment",
  "original_news_headline": "The primary source headline",
  "original_news_url": "The primary source URL"
}}

QUALITY CHECK before finalizing:
- Does the hook work without any prior context?
- Could a viewer leave after any chapter and feel satisfied?
- Is every sentence earning its place?
- Are visual_beats grouped (not one per sentence)?
- Is the word count between {min_words}-{max_words}?"""


RETENTION_HUMANIZER_TEMPLATE = """{persona}

RETENTION OPTIMIZER + HUMANIZER TASK (COMBINED PASS):
Optimize this chaptered script for maximum retention and remove all AI-generated writing patterns.

CRITICAL PRESERVATION RULES:
1. Do NOT delete, merge, or reorder chapters. The chapter structure is sacred.
2. Do NOT reduce total word count by more than 10%. The depth is intentional.
3. Do NOT remove technical details, numbers, or competitive comparisons.
4. Do NOT add generic filler to pad word count.

RETENTION OPTIMIZATIONS:
- First sentence must immediately state stakes. Strip any remaining intro greeting.
- Shorten sentences over 18 words. Split compound sentences.
- Add vocal dynamics: commas for pauses, ellipses for suspense, ALL CAPS on 1-2 key words per chapter, exclamation for genuine surprise.
- Ensure each chapter ends with a micro-cliffhanger or payoff that pulls into the next.

HUMANIZER AUDIT (fix all of these):
1. Remove grandiose statements ("stands as", "is a testament", "pivotal moment", "evolving landscape")
2. Replace AI vocabulary ("delve", "fostering", "tapestry", "intricate", "vibrant", "enhance", "additionally", "showcase", "underscore")
3. Convert passive voice to active voice
4. Remove vague attributions ("Experts say", "Industry reports")
5. Replace elaborate verbs with simple copulas ("is", "are", "has")
6. Remove "Not only... but..." parallelisms
7. Eliminate ALL em dashes, en dashes, spaced em dashes, double hyphens. Use commas, colons, or periods.
8. Use contractions naturally (it's, you're, don't, can't)
9. Vary sentence rhythm: mix 5-word punches with 15-word flows
10. ELI5 AUDIT: If any technical term or mechanism appears abstract or academic, insert a vivid, one-sentence physical metaphor (e.g. comparing cache memory to a pocket notebook, or token limits to physical luggage limits).

SCRIPT TO OPTIMIZE:
{script}

COMPILATION DATA:
{compilation_data}

Return ONLY valid JSON:
{{
  "title": "High-FOMO provocative YouTube title (50-72 chars)",
  "title_options": ["FOMO Title Option 1", "FOMO Title Option 2", "FOMO Title Option 3"],
  "script": "The full optimized and humanized script",
  "description": "2-3 sentence description",
  "sub_category": "category",
  "chapters": [same structure as input, with optimized chapter_text],
  "fact_timestamps": [same structure as input],
  "subtitle_chunks": [{{"text": "1-3 word chunk"}}],
  "longform_topics": [same as input],
  "keywords": ["keyword1", "keyword2"],
  "hashtags": ["#hashtag1", "#hashtag2"],
  "people": [{{"name": "Person"}}],
  "companies_mentioned": [{{"name": "Company"}}],
  "phonetic_pronunciation_map": {{}},
  "comment_hook": "Provocative question",
  "original_news_headline": "Primary headline",
  "original_news_url": "Primary URL",
  "optimization_stats": {{
    "original_word_count": 0,
    "optimized_word_count": 0,
    "sentences_shortened": 0,
    "ai_patterns_fixed": 0,
    "em_dashes_removed": 0
  }}
}}"""


# ═══════════════════════════════════════════════════════════════════════════════
# LAYMAN SUMMARY SHORTS SCRIPT TEMPLATE (NON-TECHNICAL AUDIENCE)
# ═══════════════════════════════════════════════════════════════════════════════

LAYMAN_SHORTS_SCRIPT_TEMPLATE = """Role: You are an elite short-form video creator making ultra-engaging 9:16 YouTube Shorts for a broad, non-technical audience (curious everyday people, professionals, tech enthusiasts).

LONGFORM STORY CONTEXT:
Headline: {headline}
Summary: {summary}
Core Concepts & Numbers: {details}

TASK:
Generate a dedicated 45 to 55-second layman summary script designed specifically for YouTube Shorts (strictly 110-135 words).

MANDATORY NON-TECHNICAL RULES:
1. MAX READING GRADE LEVEL: 6th–8th grade (Flesch-Kincaid). Use crisp, conversational everyday English.
2. ZERO UNDEFINED ACRONYMS: Absolutely NO unexplained technical acronyms like "RAG", "LLM", "GPU", "PR", "SDK", "API". Translate them immediately into plain English:
   - "RAG" -> "smart data search"
   - "LLM" -> "AI model"
   - "GPU" -> "graphics chip"
   - "PR" -> "code update"
   - "API" -> "software connector"
3. THE "ELI5" (EXPLAIN LIKE I'M 5) PHYSICAL ANALOGY:
   Enforce a tactile, real-world physical metaphor (e.g., comparing server load to rush-hour highway traffic, token limits to desk space, AI routing to a restaurant kitchen).
4. CLEAR 3-PART NARRATIVE STRUCTURE:
   - Part 1: High-Stakes Curiosity Hook (0–5 seconds, ~12-15 words):
     Must trigger everyday curiosity, safety, money, or wonder:
     Examples:
     "Your iPhone is about to get this feature and almost nobody noticed..."
     "Why companies are quietly banning this popular AI tool..."
     "Is this new tech actually safe? Here's the 30-second truth."
   - Part 2: The Real-World Impact (5–35 seconds, ~75-90 words):
     Deliver the ELI5 physical metaphor. Explain what this actually changes for regular people, daily devices, jobs, or money.
   - Part 3: The "Full Story" CTA (35–45/50 seconds, ~20-25 words):
     Deliver the payoff and direct viewers to the full longform breakdown:
     "We just broke down the full deep dive with all the benchmarks and proof. Tap the link right below or check the pinned comment for the full story!"

5. RAPID VISUAL CUTS & PACING (1.5–2.5 SECONDS PER CUT):
   Break the script down into 18 to 24 rapid visual beats for 9:16 vertical b-roll (Pexels).
   - "broll_query": 2-3 high-energy stock video search keywords (e.g., "shocked person looking at smartphone", "busy highway traffic", "futuristic neon city", "hands typing fast on laptop", "stacks of cash"). NEVER use code snippets or terminal shells.
   - "callout_badge": Big bold text callout overlay (e.g., "WATCH THIS", "BEFORE vs AFTER", "SECRET LEAK", "BIG MISTAKE", "GAME CHANGER").
   - "active_emoji": Single high-impact emoji (🤯, ⚠️, 📱, 💸, 🚦, ⚡, 🔒).

Return ONLY valid JSON matching this schema:
{{
  "title": "High-Curiosity Shorts Title (50-60 chars) #Shorts",
  "hook_type": "curiosity | safety | money | everyday_device",
  "target_duration_seconds": 48,
  "reading_grade_level": "7th Grade",
  "script": "The complete 45-55 second narration script without headers.",
  "visual_beats": [
    {{
      "beat_id": 1,
      "beat_text": "Spoken sentence fragment",
      "duration_seconds": 2.0,
      "broll_query": "shocked person looking at smartphone",
      "callout_badge": "WATCH THIS",
      "active_emoji": "📱"
    }}
  ],
  "subtitle_chunks": [
    {{"text": "Your iPhone", "start": 0.0, "end": 0.8}},
    {{"text": "is about to", "start": 0.8, "end": 1.4}}
  ],
  "cta_text": "👉 Watch the full deep dive linked below!",
  "hashtags": ["#Shorts", "#TechNews", "#AI", "#DidYouKnow"]
}}"""


def calculate_flesch_kincaid_grade(text):
    """Calculates Flesch-Kincaid Grade Level to enforce 6th-8th grade readability."""
    import re
    words = [w for w in re.findall(r'[a-zA-Z0-9]+', text)]
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    if not words or not sentences:
        return 7.0
    
    def _count_syllables(word):
        word = word.lower()
        if len(word) <= 3:
            return 1
        word = re.sub(r'(?:[^laeiouy]|ed|es|e)$', '', word)
        word = re.sub(r'^y', '', word)
        syllables = len(re.findall(r'[aeiouy]{1,2}', word))
        return max(1, syllables)
        
    total_syllables = sum(_count_syllables(w) for w in words)
    words_per_sentence = len(words) / max(1, len(sentences))
    syllables_per_word = total_syllables / max(1, len(words))
    
    fk = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
    return round(fk, 1)


def sanitize_layman_acronyms(text):
    """Replaces raw unexplained technical acronyms with layman-friendly terms."""
    import re
    acronym_map = {
        r'\bRAG\b': "smart data retrieval",
        r'\bLLMs?\b': "AI model",
        r'\bGPUs?\b': "graphics processing chip",
        r'\bPRs?\b': "code update",
        r'\bSDKs?\b': "software toolkit",
        r'\bAPIs?\b': "software connector",
        r'\bSOTA\b': "world record",
        r'\bMoE\b': "team of specialized AI models",
        r'\bKV-cache\b': "instant AI memory"
    }
    sanitized = text
    for pattern, replacement in acronym_map.items():
        sanitized = re.sub(pattern, replacement, sanitized)
    return sanitized



# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE (reuse the existing fallback infrastructure from the old module)
# ═══════════════════════════════════════════════════════════════════════════════

# Module-level cache for failed Cloudflare models
_FAILED_CLOUDFLARE_MODELS = set()

# Groq daily token limits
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
        from gemini_script import _load_cache
        cache = _load_cache()
        usage = cache.get("groq_token_usage", {}).get(model_name, {})
        today_str = datetime.now().strftime("%Y-%m-%d")
        if usage.get("date") == today_str:
            tokens_used = usage.get("tokens", 0)
            limit = GROQ_TPD_LIMITS.get(model_name, 500_000)
            if tokens_used >= limit * 0.9:
                print(f"⚠️ [CACHE] {model_name} at {tokens_used}/{limit} TPD ({tokens_used/limit:.1%}) — skipping")
                return True
    except Exception as e:
        print(f"⚠️ Error checking Groq token limit: {e}")
    return False

def _update_groq_token_usage(model_name, tokens_increment):
    """Updates the token usage counters in the shared api_exhaustion_cache.json."""
    try:
        from gemini_script import _load_cache, CACHE_FILE
        data = _load_cache()
        if "groq_token_usage" not in data:
            data["groq_token_usage"] = {}
        today_str = datetime.now().strftime("%Y-%m-%d")
        current = data["groq_token_usage"].get(model_name, {})
        if current.get("date") == today_str:
            new_tokens = current.get("tokens", 0) + tokens_increment
        else:
            new_tokens = tokens_increment
        data["groq_token_usage"][model_name] = {"tokens": new_tokens, "date": today_str}
        tmp_file = CACHE_FILE + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_file, CACHE_FILE)
    except Exception as e:
        print(f"⚠️ Warning: failed to save Groq token usage ({e})")


import concurrent.futures
import re

def get_retry_after(e):
    """Parses Retry-After header or delay hints from exception string."""
    err_str = str(e)
    match = re.search(r'(?:retry|wait|backoff|delay)\s*(?:after|of)?\s*(\d+(?:\.\d+)?)\s*(s|sec|second|ms|millisecond|minute|min)?', err_str, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        unit = match.group(2)
        if unit in ('ms', 'millisecond'):
            val = val / 1000.0
        elif unit in ('minute', 'min'):
            val = val * 60.0
        return max(val, 3.0)
    for attr in ('response', 'http_response', 'http_err'):
        if hasattr(e, attr):
            resp = getattr(e, attr)
            if resp and hasattr(resp, 'headers'):
                retry_after = resp.headers.get('Retry-After') or resp.headers.get('retry-after')
                if retry_after:
                    try:
                        return max(float(retry_after), 3.0)
                    except:
                        pass
    return 3.0

_TIMEOUT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=10)

def execute_with_timeout(func, timeout, *args, **kwargs):
    """Executes a function with a hard wall-clock timeout."""
    future = _TIMEOUT_EXECUTOR.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        print(f"🚨 [TIMEOUT] {func.__name__} timed out after {timeout}s.")
        return None
    except Exception as ex:
        print(f"🚨 [ERROR] Exception in {func.__name__}: {ex}")
        return None


class ChapteredScriptEngine:
    """4-agent chaptered deep-dive script generation engine with 1M+ view Creator Archetypes."""

    def __init__(self, client, news_context, avoid_list_str, depth_mode="single", creator_archetype=None):
        self.client = client
        self.news_context = news_context
        self.avoid_list_str = avoid_list_str
        self.depth_mode = depth_mode  # "single" or "multi"
        self.creator_archetype = creator_archetype or get_next_creator_archetype(tracker_file=LONGFORM_TRACKER_FILE)
        self.persona = get_creator_persona(self.creator_archetype)
        print(f"🎭 [CREATOR ARCHETYPE] Selected Style: {self.creator_archetype}")

    def _call_gemini(self, prompt, model=GEMINI_FLASH_MODEL, use_search=False):
        """Call Gemini with strict retry logic and fast model fallback."""
        from gemini_script import is_model_exhausted, mark_model_exhausted

        # Priority 1-4: OpenRouter prioritized models for content generation/reasoning
        if not use_search:
            try:
                from llm_fallback import call_openrouter
                openrouter_res = call_openrouter(
                    prompt,
                    topic_category="longform",
                    context_text=str(getattr(self, "topic", ""))[:1000],
                    timeout=90  # Free-tier 550B models need more time for large longform prompts
                )
                if openrouter_res and isinstance(openrouter_res, dict):
                    print("✅ [LONGFORM] Generation successful with OpenRouter priority model")
                    return openrouter_res
            except Exception as e:
                print(f"⚠️ [LONGFORM] OpenRouter generation attempt exception: {e}")

        model_sequence = []
        if model == GEMINI_PRO_MODEL:
            model_sequence = [GEMINI_PRO_MODEL, GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL, "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
        elif model == GEMINI_FLASH_MODEL:
            model_sequence = [GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite"]
        else:
            model_sequence = [GEMINI_FLASH_LITE_MODEL, "gemini-2.5-flash-lite"]

        active_sequence = [m for m in model_sequence if not is_model_exhausted("gemini_models", m)]

        for m in active_sequence:
            for attempt in range(2):
                try:
                    config_kwargs = {'temperature': 0.8, 'response_mime_type': 'application/json'}
                    if use_search:
                        config_kwargs['tools'] = [{'google_search': {}}]
                        del config_kwargs['response_mime_type']

                    response = self.client.models.generate_content(
                        model=m, contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs)
                    )
                    raw = response.text.strip()
                    if "{" in raw and "}" in raw:
                        raw = raw[raw.find("{"):raw.rfind("}") + 1]
                    return json.loads(raw)
                except Exception as e:
                    err_str = str(e).upper()
                    is_rate = any(x in err_str for x in ["503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "429", "OVERLOADED"])
                    if is_rate:
                        wait = get_retry_after(e)
                        print(f"⚠️ [LONGFORM] {m} rate-limited. Attempt {attempt+1}/2. Waiting {wait}s...")
                        mark_model_exhausted("gemini_models", m, err_str)
                        if attempt == 0:
                            time.sleep(wait)
                            continue
                        else:
                            break
                    else:
                        print(f"⚠️ [LONGFORM] Call failed ({m}): {e}. Retrying in 2s...")
                        time.sleep(2)

        print("🚨 Gemini failed all models. Attempting fallback models...")
        from llm_fallback import call_fallback_chain
        fallback_res = call_fallback_chain(prompt, normalize=True)
        if fallback_res:
            return fallback_res
        return None

    def _call_gemini_search(self, query):
        """Call Gemini with Google Search grounding."""
        from gemini_script import is_model_exhausted
        models = [GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite"]
        for m in models:
            if is_model_exhausted("gemini_models", m):
                continue
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=m, contents=query,
                        config=types.GenerateContentConfig(tools=[{'google_search': {}}])
                    )
                    grounding_links = []
                    if response.candidates and response.candidates[0].grounding_metadata:
                        gm = response.candidates[0].grounding_metadata
                        if hasattr(gm, 'grounding_chunks'):
                            for chunk in gm.grounding_chunks:
                                if hasattr(chunk, 'web') and chunk.web.uri:
                                    uri = chunk.web.uri
                                    if any(x in uri.lower() for x in ["google.com/search", "bing.com/search", ".pdf"]):
                                        continue
                                    grounding_links.append(f"{chunk.web.title}: {uri}")
                    return response.text, grounding_links
                except Exception as e:
                    err_str = str(e).upper()
                    if any(x in err_str for x in ["429", "RESOURCE_EXHAUSTED", "OVERLOADED"]):
                        if attempt == 0:
                            time.sleep(get_retry_after(e))
                            continue
                        break
                    else:
                        print(f"⚠️ [LONGFORM SEARCH] Failed: {e}")
                        break
        return "", []

    # ── AGENT 0: Topic Discovery ─────────────────────────────────────────────
    def discover_topics(self):
        """Find the story/stories for today's video based on depth mode."""
        print(f"🔥 [AGENT 0] Topic Discovery (mode={self.depth_mode})...")

        # Enrich with live search
        search_text, search_links = self._call_gemini_search(
            "What are the top trending tech updates in the last 48 hours across reputable tech news sites: "
            "major tech upgrades (iOS, Android, Windows, chips, gadgets), cyber attacks or data breaches, "
            "world impacts of new technology (regulation, economy, jobs, energy), top tech company news "
            "(Apple, Google, Microsoft, NVIDIA, Meta, Amazon, OpenAI, Tesla), or tech CEO news "
            "(Jensen Huang, Sam Altman, Tim Cook, Sundar Pichai, Satya Nadella, Mark Zuckerberg, Elon Musk)?"
        )
        enriched_context = self.news_context
        if search_text:
            links_str = "\n".join(search_links[:20])
            enriched_context += f"\n\nGEMINI SEARCH RESULTS:\n{search_text}\n\nSOURCES:\n{links_str}\n"

        if self.depth_mode == "multi":
            template = TOPIC_DISCOVERY_MULTI_TEMPLATE
        else:
            template = TOPIC_DISCOVERY_SINGLE_TEMPLATE

        prompt = template.format(
            persona=self.persona,
            news_context=enriched_context,
            avoid_list=self.avoid_list_str
        )
        result = self._call_gemini(prompt)
        if not result or "selected_stories" not in result:
            print("⚠️ Topic Discovery failed.")
            return None

        stories = result.get("selected_stories", [])
        print(f"   📌 Selected {len(stories)} story/stories:")
        for s in stories:
            print(f"      - {s.get('headline', 'Unknown')}")
        if self.depth_mode == "multi":
            print(f"   📌 Throughline: {result.get('throughline', 'N/A')}")
        return result

    # ── AGENT 1: Research ────────────────────────────────────────────────────
    def research_story(self, story):
        """Deep-research a single story."""
        headline = story.get("headline", "")
        source_url = story.get("source_url", "")
        keywords = story.get("search_keywords", [])

        print(f"   🔬 Researching: {headline}")

        search_query = (
            f"Latest technical details, benchmarks, competitive analysis about: {headline}. "
            f"Keywords: {', '.join(keywords)}. Focus on specific numbers, architecture, and implications."
        )
        search_text, search_links = self._call_gemini_search(search_query)

        context = f"HEADLINE: {headline}\nSOURCE: {source_url}\n"
        if search_text:
            context += f"\nSEARCH RESULTS:\n{search_text}\n"
            context += f"\nSOURCES:\n" + "\n".join(search_links[:5])

        prompt = RESEARCH_TEMPLATE.format(
            persona=self.persona,
            headline=headline,
            source_url=source_url,
            context=context
        )
        return self._call_gemini(prompt)

    # ── AGENT 2: Chaptered Script Architect ───────────────────────────────────
    def generate_chaptered_script(self, stories, research_results):
        """Generate the full chaptered script from researched stories."""
        print(f"📝 [AGENT 2] Chaptered Script Architect ({self.creator_archetype})...")

        # Build story context
        story_parts = []
        for i, (story, research) in enumerate(zip(stories, research_results)):
            story_parts.append(f"""
STORY {i+1}: {story.get('headline', 'Unknown')}
SOURCE: {story.get('source_url', '')}
WHY THIS STORY: {story.get('why_this_story', '')}
RESEARCH:
{json.dumps(research, indent=2) if research else 'No detailed research available.'}
""")

        if self.depth_mode == "multi" and len(stories) > 1:
            story_context = f"""MODE: MULTI-STORY (2-3 thematically linked stories)
THROUGHLINE: Connect these stories through their shared theme. Each story gets its own chapter(s).

{"".join(story_parts)}"""
        else:
            story_context = f"""MODE: SINGLE DEEP STORY
Write the deepest possible analysis of this one story across 2-3 chapters.

{story_parts[0] if story_parts else 'No story context available.'}"""

        min_words, max_words = LONGFORM_WORD_COUNT_TARGET
        min_min = min_words // 140  # minutes at 140 WPM
        max_min = max_words // 140

        flow = select_longform_storytelling_flow()
        flow_block = (
            f"\n\n─── LONGFORM STORYTELLING FLOW: {flow['name'].upper()} ───\n"
            f"Follow this narrative arc across the chapters: {flow['beats']}\n"
            "RETENTION LOCK (ONE PROMISE + CHAPTER OPEN LOOPS + SEAMLESS END-SCREEN BRIDGE):\n"
            "- State ONE clear, concrete promise in the first 15 seconds (what viewers will master by the end).\n"
            "- At the end of each chapter, plant a concise curiosity open loop pulling viewers into the next chapter.\n"
            "- SEAMLESS END-SCREEN BRIDGE: Never use slow goodbye clichés ('thanks for watching', 'see you in the next video')—end with a sharp payoff that bridges straight into the viewer's next action/topic.\n"
            "- PURE SPOKEN TTS PROSE: Never put bracketed stage directions ([B-ROLL], [PAUSE], [CUT]) or timestamps (0:00) inside the spoken 'script' field.\n"
            "- TITLE + THUMBNAIL ANTI-REPETITION (/yt-package): Also include a 'custom_hook' JSON field (2-4 punchy uppercase words for the thumbnail, e.g. '10X FASTER' or '$0 SECRET') that complements and NEVER repeats the exact words of 'title'.\n"
        )
        try:
            from gemini_script import _load_channel_voice_profile
            voice_profile = _load_channel_voice_profile()
            if voice_profile:
                flow_block += f"\n\n─── CHANNEL VOICE PROFILE (channel_voice.md) ───\n{voice_profile}\n"
        except Exception:
            pass

        prompt = CHAPTERED_SCRIPT_TEMPLATE.format(
            persona=self.persona,
            story_context=story_context,
            min_words=min_words,
            max_words=max_words,
            min_min=min_min,
            max_min=max_min,
            max_beats=LONGFORM_VISUAL_BEATS_PER_CHAPTER
        ) + flow_block
        return self._call_gemini(prompt, model=GEMINI_PRO_MODEL)

    # ── AGENT 3: Retention + Humanizer ───────────────────────────────────────
    def optimize_and_humanize(self, script_data):
        """Combined retention optimization and humanization pass."""
        print(f"⚡ [AGENT 3] Retention Optimizer + Humanizer ({self.creator_archetype})...")

        script = script_data.get("script", "")
        prompt = RETENTION_HUMANIZER_TEMPLATE.format(
            persona=self.persona,
            script=script,
            compilation_data=json.dumps(script_data, indent=2)
        )
        return self._call_gemini(prompt, model=GEMINI_PRO_MODEL)

    # ── FULL PIPELINE ────────────────────────────────────────────────────────
    def execute(self):
        """Run the full 4-agent pipeline end-to-end."""

        # 0. Discover topics (240s timeout — includes Gemini search + OpenRouter cascade)
        topics_data = execute_with_timeout(self.discover_topics, 240)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not topics_data or "selected_stories" not in topics_data:
            print("❌ [LONGFORM] Could not discover topics. Aborting.")
            return None

        stories = topics_data["selected_stories"]

        # 1. Research each story (120s timeout per story)
        research_results = []
        for i, story in enumerate(stories):
            print(f"🚀 Researching story {i+1}/{len(stories)} with 150s timeout...")
            result = execute_with_timeout(self.research_story, 150, story)
            if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
            if result:
                research_results.append(result)
            else:
                research_results.append({
                    "core_narrative": story.get("why_this_story", ""),
                    "technical_details": [], "implications": []
                })

        # 2. Generate chaptered script (300s timeout — largest prompt, full fallback cascade)
        def _generate_chaptered_script():
            return self.generate_chaptered_script(stories, research_results)
        script_data = execute_with_timeout(_generate_chaptered_script, 300)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)
        if not script_data or "script" not in script_data:
            print("❌ [LONGFORM] Chaptered script generation failed. Aborting.")
            return None

        word_count = len(script_data.get("script", "").split())
        print(f"   📊 Chaptered script: {word_count} words, {len(script_data.get('chapters', []))} chapters")

        # 3. Optimize + Humanize (180s timeout)
        def _optimize_and_humanize():
            return self.optimize_and_humanize(script_data)
        final_data = execute_with_timeout(_optimize_and_humanize, 180)
        if GEMINI_RPM_SLEEP > 0: time.sleep(GEMINI_RPM_SLEEP)

        if not final_data or "script" not in final_data:
            print("   ⚠️ Optimization/humanization failed. Using raw script.")
            final_data = script_data

        # Verify the optimizer didn't cut more than 10%
        original_wc = word_count
        final_wc = len(final_data.get("script", "").split())
        if final_wc < original_wc * 0.85:
            print(f"   ⚠️ Optimizer cut too aggressively ({original_wc} -> {final_wc} words). Reverting to pre-optimization script.")
            final_data["script"] = script_data["script"]
            final_data["chapters"] = script_data.get("chapters", [])

        # Attach Archetype and Narrative Layout Format
        final_data["creator_archetype"] = self.creator_archetype
        archetype_to_format = {
            "FIRESHIP_FAST": "SPEEDRUN",
            "CLEO_INVESTIGATIVE": "PAUSE_AND_GUESS",
            "VERITASIUM_MYSTERY": "MYTH_BUSTER",
            "STUDENT_PROJECT": "MASCOT_DEBATE"
        }
        final_data["narrative_format"] = archetype_to_format.get(self.creator_archetype, "SPEEDRUN")

        # 4. Mandatory Wikipedia-Based Anti-AI Humanizer Audit & Sanitizer
        print("🛡️ [HUMANIZER CHECK] Running Wikipedia-based AI Pattern Sanitizer...")
        final_data = verify_and_humanize_script(final_data)
        h_stats = final_data.get("humanizer_stats", {})
        print(f"   ✅ Humanic Score: {h_stats.get('main_script_score', 100)}/100 | "
              f"Em dashes removed: {h_stats.get('em_dashes_removed', 0)} | "
              f"AI buzzwords cleaned: {h_stats.get('ai_words_replaced', 0)}")

        # Ensure critical fields
        today_str = datetime.now().strftime("%Y-%m-%d")
        if not final_data.get("original_news_headline"):
            final_data["original_news_headline"] = stories[0].get("headline", f"AI Deep Dive - {today_str}")
        if not final_data.get("original_news_url"):
            final_data["original_news_url"] = stories[0].get("source_url", "")

        # Attach metadata
        final_data["longform_topics"] = stories
        final_data["is_longform"] = True
        final_data["longform_format"] = "chaptered"
        final_data["depth_mode"] = self.depth_mode
        final_data["num_facts"] = len(stories)

        # Contextual Alter-Ego Skin & Mascot Co-Host Companion Duo
        try:
            from video_gen import get_vj_alter_ego_skin, get_cohost_sidekick_for_topic
            vj_skin = get_vj_alter_ego_skin(
                topic_text=final_data.get("title", stories[0].get("headline", "") if stories else ""),
                category=final_data.get("sub_category", "AI Models"),
                script_text=final_data.get("script", "")
            )
            cohost = get_cohost_sidekick_for_topic(
                topic_text=final_data.get("title", stories[0].get("headline", "") if stories else ""),
                category=final_data.get("sub_category", "AI Models"),
                script_text=final_data.get("script", "")
            )
            final_data["vj_skin"] = vj_skin.get("skin", "standard")
            final_data["cohost_mascot"] = cohost.get("key", "byte")
            final_data["enable_cohost"] = True
            print(f"🎭 [AVATAR & CO-HOST] Selected Skin: {vj_skin.get('name', 'Standard')} | Co-Host: {cohost.get('tag', 'Byte')}")
        except Exception as e_av:
            print(f"⚠️ Could not resolve avatar alter-ego / cohost: {e_av}")

        # Build fact_scripts for backward compatibility with shorts_teaser.py
        combined_fact_scripts = []
        for i, story in enumerate(stories):
            combined_fact_scripts.append({
                "fact_number": i + 1,
                "script": story.get("headline", ""),
                "shock_level": 8,
                "key_stat": "Deep Dive" if i == 0 else "Linked Story",
                "transition_style": "glitch" if i == 0 else "zoom",
                "source_reference": story.get("source_name", "")
            })
        final_data["fact_scripts"] = combined_fact_scripts

        # Generate dedicated Layman Summary Shorts Script (non-technical audience)
        print("🎬 Generating Dedicated Layman Summary Script for Shorts (45-55s, ELI5)...")
        layman_data = self.generate_layman_shorts_script(stories[0] if stories else {}, final_data)
        if layman_data:
            final_data["layman_short"] = layman_data
            final_data["best_fact_for_shorts"] = {
                "fact_number": 1,
                "reason": "Dedicated Layman ELI5 Summary Script",
                "hook_for_shorts": layman_data.get("title", stories[0].get("headline", "")),
                "script": layman_data.get("script", ""),
                "reading_grade_level": layman_data.get("reading_grade_level", "7th Grade"),
                "visual_beats": layman_data.get("visual_beats", [])
            }
        elif not final_data.get("best_fact_for_shorts"):
            final_data["best_fact_for_shorts"] = {
                "fact_number": 1,
                "reason": "Hook from the main deep-dive chapter",
                "hook_for_shorts": "You need to see this. Full deep-dive in the long video!"
            }

        final_wc = len(final_data.get("script", "").split())
        print(f"⭐ [LONGFORM] Pipeline complete: {final_wc} words, "
              f"{len(final_data.get('chapters', []))} chapters, "
              f"{len(stories)} story/stories (archetype={self.creator_archetype})")
        return final_data

    def generate_layman_shorts_script(self, primary_story, longform_data):
        """Generates a dedicated 45-55s layman short script with ELI5 metaphors and 6-8th grade reading level."""
        headline = primary_story.get("headline", longform_data.get("title", ""))
        summary = primary_story.get("why_this_story", longform_data.get("description", ""))
        details = (
            f"Headline: {headline}\n"
            f"Chapters: {[c.get('chapter_title') for c in longform_data.get('chapters', [])]}\n"
            f"Script sample: {longform_data.get('script', '')[:600]}"
        )

        prompt = LAYMAN_SHORTS_SCRIPT_TEMPLATE.format(
            headline=headline,
            summary=summary,
            details=details
        )

        result = self._call_gemini(prompt, model=GEMINI_FLASH_MODEL)
        if not result or "script" not in result:
            print("⚠️ Layman shorts generation via Gemini failed. Using heuristic builder.")
            # Deterministic fallback builder
            fallback_script = (
                f"Your phone is about to get an upgrade that almost nobody noticed. "
                f"{headline}. Think of this like rush-hour highway traffic: when everyone tries to use AI at once, "
                f"everything bottlenecks. But this new update acts like opening express lanes for every single device. "
                f"That means faster answers, lower battery drain, and zero waiting. "
                f"We just released the full deep-dive video with the complete evidence. "
                f"Tap the link below to watch the full story!"
            )
            clean_script = sanitize_layman_acronyms(fallback_script)
            fk_grade = calculate_flesch_kincaid_grade(clean_script)
            return {
                "title": f"Why Everyone Is Talking About {headline[:30]} #Shorts",
                "hook_type": "everyday_device",
                "target_duration_seconds": 48,
                "reading_grade_level": f"{fk_grade} Grade",
                "script": clean_script,
                "visual_beats": [
                    {"beat_id": 1, "beat_text": "Your phone is about to get an upgrade", "duration_seconds": 2.0, "broll_query": "shocked person looking at smartphone", "callout_badge": "WATCH THIS", "active_emoji": "📱"},
                    {"beat_id": 2, "beat_text": "nobody noticed", "duration_seconds": 2.0, "broll_query": "smartphone scrolling fast close up", "callout_badge": "SECRET LEAK", "active_emoji": "⚡"},
                    {"beat_id": 3, "beat_text": "Think of this like rush-hour highway traffic", "duration_seconds": 2.5, "broll_query": "highway traffic timelapse night", "callout_badge": "TRAFFIC JAM", "active_emoji": "🚦"},
                    {"beat_id": 4, "beat_text": "opening express lanes for every device", "duration_seconds": 2.5, "broll_query": "futuristic data stream light speed", "callout_badge": "GAME CHANGER", "active_emoji": "🚀"},
                    {"beat_id": 5, "beat_text": "faster answers lower battery drain", "duration_seconds": 2.0, "broll_query": "battery charging animation phone", "callout_badge": "SUPER SPEED", "active_emoji": "🔋"},
                    {"beat_id": 6, "beat_text": "Tap the link below for the full story", "duration_seconds": 2.5, "broll_query": "person clicking play on youtube screen", "callout_badge": "FULL VIDEO", "active_emoji": "👇"}
                ],
                "subtitle_chunks": [],
                "cta_text": "👉 Watch the full deep dive linked below!",
                "hashtags": ["#Shorts", "#AI", "#TechNews"]
            }

        # Sanitize acronyms and calculate reading level
        raw_script = result.get("script", "")
        clean_script = sanitize_layman_acronyms(raw_script)
        result["script"] = clean_script
        fk_grade = calculate_flesch_kincaid_grade(clean_script)
        result["reading_grade_level"] = f"{fk_grade} Grade"
        print(f"   ✅ Layman Short generated: {len(clean_script.split())} words, Readability: {fk_grade} Grade")
        return result



# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

LONGFORM_STORYTELLING_FLOWS = [
    {
        "id": "three_reasons_deep_dive",
        "name": "Three Reasons Deep Dive",
        "beats": "0-15s bold thesis -> Chapter 1: First breakthrough (fastest real-world win) -> Chapter 2: Second hidden technical edge -> Chapter 3: Third industry-wide consequence -> Sharp closing takeaway.",
    },
    {
        "id": "before_vs_after_shift",
        "name": "Before vs. After Paradigm Shift",
        "beats": "0-15s expose the broken legacy workflow -> Chapter 1: Why the old approach hit a wall -> Chapter 2: How the new architecture/tool works under the hood -> Chapter 3: Concrete speed/cost shift + who wins/loses.",
    },
    {
        "id": "reading_the_data",
        "name": "Reading the Data & Benchmarks",
        "beats": "0-15s shocking verified metric -> Chapter 1: Put the numbers in plain-English context -> Chapter 2: Break down the engineering mechanism driving the curve -> Chapter 3: What changes next for developers & users.",
    },
    {
        "id": "trace_back_origin",
        "name": "Trace Back (Headline to Root Cause)",
        "beats": "0-15s start at today's headline impact -> Chapter 1: Rewind to the hidden trigger or bottleneck -> Chapter 2: Connect the technical chain of events -> Chapter 3: Long-term impact on everyday tech.",
    },
    {
        "id": "myth_vs_reality_deep_dive",
        "name": "Myth vs. Reality Deep Dive",
        "beats": "0-15s call out the biggest misconception -> Chapter 1: Why everyone believes the myth -> Chapter 2: Verified evidence & technical reality -> Chapter 3: Practical playbook viewers can apply today.",
    },
    {
        "id": "whats_the_difference_head_to_head",
        "name": "What's the Difference (X vs. Y Head-to-Head)",
        "beats": "0-15s frame the X vs. Y dilemma -> Chapter 1: Deep look at X with concrete example -> Chapter 2: Deep look at Y with concrete example -> Chapter 3: Clear decision framework on when to choose X vs. Y.",
    },
]


def select_longform_storytelling_flow(day_offset: int = 0) -> dict:
    """Deterministically rotate longform storytelling flows across days."""
    idx = (datetime.now().timetuple().tm_yday + int(day_offset or 0)) % len(LONGFORM_STORYTELLING_FLOWS)
    return LONGFORM_STORYTELLING_FLOWS[idx]


def generate_longform_script(articles=None, failed_topics=None, creator_archetype=None, outlier_hint: str = ""):
    """Main entry point for longform chaptered deep-dive script generation."""
    from gemini_script import _get_active_gemini_key
    active_key = _get_active_gemini_key()
    client = genai.Client(api_key=active_key)

    if failed_topics is None:
        failed_topics = []

    # Determine today's depth mode
    depth_mode = get_topic_depth_mode()
    print(f"📋 Longform depth mode for today: {depth_mode}")

    # Build news context from RSS articles
    news_context = ""
    if articles:
        display_articles = articles[:30]
        for idx, art in enumerate(display_articles):
            title = art.get('title', '')
            desc = art.get('description', '')
            source = art.get('source', {}).get('name', '')
            url = art.get('url', '')
            news_context += f"\n[{idx+1}] Title: {title}\nDescription: {desc}\nSource: {source}\nURL: {url}\n"

    if not news_context:
        news_context = "No RSS articles available. Use Gemini Search to find today's top AI stories."

    # Build avoidance list from tracker
    tracker = load_tracker(tracker_file=LONGFORM_TRACKER_FILE)
    recent_history = tracker.get("history", [])[-30:]
    recent_titles = tracker.get("used_titles", [])[-60:]

    avoid_items = [h.get('news_headline', h.get('title')) for h in recent_history] + recent_titles
    if failed_topics:
        avoid_items += failed_topics
    combined_avoid = list(set([a for a in avoid_items if a]))
    avoid_list_str = "\n".join([f"- {t}" for t in combined_avoid]) if combined_avoid else "None"

    if outlier_hint:
        news_context = outlier_hint.strip() + "\n\n" + news_context

    if combined_avoid:
        news_context = (
            f"CRITICAL: RECENTLY COVERED STORIES (DO NOT REPEAT):\n{avoid_list_str}\n\n"
            + news_context
        )

    # Run the chaptered pipeline with selected creator archetype
    engine = ChapteredScriptEngine(client, news_context, avoid_list_str, depth_mode, creator_archetype=creator_archetype)
    script_data = engine.execute()

    if script_data:
        try:
            from audio_gen import sanitize_script_for_tts
            if script_data.get("script"):
                script_data["script"] = sanitize_script_for_tts(script_data["script"])
        except Exception:
            pass
        headline = script_data.get("original_news_headline", "")
        news_url = script_data.get("original_news_url", "")
        is_unique, msg = check_story_uniqueness(headline, new_url=news_url, tracker_file=LONGFORM_TRACKER_FILE)
        if not is_unique:
            print(f"⚠️ [LONGFORM] Post-generation uniqueness check: {msg}")

    return script_data
