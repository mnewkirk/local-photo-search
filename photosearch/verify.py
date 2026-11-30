"""Hallucination detection and verification for photo descriptions and tags.

Two-pass approach:
  Pass 1 (CLIP): Fast check — extract key nouns from the description, embed
    each as text via CLIP, and compare against the photo's CLIP embedding.
    Nouns with very low similarity are flagged as potential hallucinations.

  Pass 2 (LLM): Slower, more accurate — send the photo back to the vision
    model with a verification prompt asking it to confirm or deny specific
    claims from the description. Only runs on photos flagged by Pass 1.

When hallucinations are confirmed, the description and/or tags are
automatically regenerated.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("photosearch.verify")

# ---------------------------------------------------------------------------
# Pass 1: CLIP-based fast check
# ---------------------------------------------------------------------------

# Common words that shouldn't be checked as visual nouns
_STOP_WORDS = {
    # Determiners, conjunctions, prepositions, pronouns
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall", "can", "need",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "not", "no", "nor", "as", "if", "then", "than", "too", "very",
    "just", "about", "above", "below", "between", "into", "through",
    "during", "before", "after", "while", "also", "each", "every",
    "both", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "so", "up", "out", "off", "over", "under", "again",
    "further", "once", "all", "any", "many", "much", "one", "two",
    "three", "four", "five", "several", "around", "near", "next",
    "their", "they", "them", "he", "she", "him", "her", "his",
    # Spatial/compositional terms
    "background", "foreground", "left", "right", "center", "side",
    "top", "bottom", "front", "back", "scene", "image", "photo",
    "picture", "view", "area", "part", "way", "time", "day",
    # Verbs / participles (not visual objects)
    "appears", "seems", "look", "looks", "looking", "seen", "visible",
    "showing", "shown", "depicted", "display", "displays",
    "wearing", "dressed", "holding", "standing", "sitting", "facing",
    "playing", "running", "walking", "moving", "engaged", "positioned",
    "placed", "located", "surrounded", "captured", "taken", "set",
    "features", "featuring", "including", "includes", "suggests",
    # Adjectives (not objects you can point to)
    "possibly", "likely", "perhaps", "approximately", "slightly",
    "multiple", "various", "different", "large", "small", "young",
    "old", "new", "open", "dark", "light", "bright", "white", "black",
    "red", "blue", "green", "yellow", "pink", "orange", "brown", "gray",
    "grey", "tall", "short", "long", "wide", "number", "another",
    "clear", "warm", "cool", "soft", "hard", "dry", "wet",
    "casual", "formal", "traditional", "modern", "natural", "typical",
    "general", "overall", "main", "primary", "entire", "whole",
    # Abstract / non-visual nouns
    "activity", "activities", "action", "actions", "event", "events",
    "moment", "occasion", "setting", "environment", "surroundings",
    "attire", "clothing", "outfit", "apparel", "garment", "garments",
    "individual", "individuals", "figure", "figures", "subject", "subjects",
    "manner", "fashion", "appearance", "expression", "pose",
}

# Phrases that describe style/composition, not objects — skip these
_ABSTRACT_PHRASES = {
    "composition", "lighting", "exposure", "focus", "blur", "depth",
    "atmosphere", "mood", "tone", "contrast", "shadow", "shadows",
    "highlights", "angle", "perspective", "style",
}


def _extract_nouns(text: str) -> list[str]:
    """Extract candidate visual nouns from a description.

    Simple heuristic: split on non-alpha, keep words > 2 chars that aren't
    in the stop list. Groups multi-word phrases where possible.
    """
    # Lowercase and split into words
    words = re.findall(r"[a-z]+(?:[-][a-z]+)*", text.lower())
    nouns = []
    seen = set()
    for w in words:
        if w in _STOP_WORDS or w in _ABSTRACT_PHRASES:
            continue
        if len(w) <= 2:
            continue
        if w in seen:
            continue
        seen.add(w)
        nouns.append(w)
    return nouns


def clip_score_description(
    photo_embedding: list[float],
    description: str,
) -> list[dict]:
    """Score description nouns against photo CLIP embedding.

    Args:
        photo_embedding: Pre-computed CLIP embedding for the photo (512-dim).
        description: The text description to score.

    Returns:
        List of scored nouns: [{"noun": str, "similarity": float}, ...]
        Sorted by similarity ascending (most suspicious first).
    """
    from .clip_embed import embed_text
    import numpy as np

    nouns = _extract_nouns(description)
    if not nouns:
        logger.info("  No visual nouns extracted from description")
        return []

    logger.info("  Extracted nouns: %s", ", ".join(nouns))
    photo_vec = np.array(photo_embedding, dtype=np.float32)
    scored = []

    for noun in nouns:
        # Embed the noun as "a photo of {noun}" for better CLIP alignment
        text_emb = embed_text(f"a photo of {noun}")
        if text_emb is None:
            continue
        text_vec = np.array(text_emb, dtype=np.float32)
        # Cosine similarity (both are already unit-normalized)
        sim = float(np.dot(photo_vec, text_vec))
        scored.append({"noun": noun, "similarity": round(sim, 4)})

    scored.sort(key=lambda x: x["similarity"])
    return scored


def clip_score_tags(
    photo_embedding: list[float],
    tags: list[str],
) -> list[dict]:
    """Score tags against photo CLIP embedding.

    Args:
        photo_embedding: Pre-computed CLIP embedding for the photo.
        tags: List of tag strings to score.

    Returns:
        List of scored tags: [{"tag": str, "similarity": float}, ...]
        Sorted by similarity ascending (most suspicious first).
    """
    from .clip_embed import embed_text
    import numpy as np

    if not tags:
        return []

    photo_vec = np.array(photo_embedding, dtype=np.float32)
    scored = []

    for tag in tags:
        text_emb = embed_text(f"a photo of {tag}")
        if text_emb is None:
            continue
        text_vec = np.array(text_emb, dtype=np.float32)
        sim = float(np.dot(photo_vec, text_vec))
        scored.append({"tag": tag, "similarity": round(sim, 4)})

    scored.sort(key=lambda x: x["similarity"])
    return scored


# ---------------------------------------------------------------------------
# Pass 2: LLM verification
# ---------------------------------------------------------------------------

VERIFY_PROMPT = """\
Look at this photo carefully. A previous AI generated this description:

"{description}"

Check whether the description accurately matches the photo. Only flag \
something as WRONG if you are confident it is NOT in the photo. \
Minor wording differences or subjective interpretations are fine — only \
flag concrete objects or subjects that are clearly absent or clearly \
misidentified.

Use this exact format for each error, one per line:

WRONG: <the specific object or subject that is not in the photo>

If the description is accurate, respond with exactly:
ALL CORRECT

Do not explain. Do not add anything else.\
"""


# Phrases that signal the verifier editorialized (meta-commentary about the
# photo/description) instead of naming a concrete absent object. These produce
# false fails and pollute the regen "do NOT mention" list, so they're dropped.
_META_WRONG_PATTERNS = (
    "composite", "two images", "cannot identify", "can't identify", "unable to",
    "appears to be", "seems to be", "this part of the image", "no objects",
    "the description", "the image is", "the photo is",
)

# Tokens that begin a verb/preposition/relative clause — i.e. where a noun
# phrase ends. Used to clip a sentence-shaped WRONG line down to its head noun.
# Only finite verb forms (runs/flies/holds), NOT -ing gerunds — those are often
# adjectives ("flying saucer", "running shoes", "human being"); cutting on them
# would mangle legitimate noun phrases.
_WRONG_CLAUSE_BOUNDARY = re.compile(
    r"\b(?:that|which|who|whom|with|runs|ran|flies|flew|walks|stands|sits|"
    r"holds|rests|lies|hangs|is|are|was|were|in|on|at|near|above|below|over|under|"
    r"beside|behind|next\s+to)\b",
    re.IGNORECASE,
)

# Inverted sentences put the place first and the object after the verb:
# "Off to one side sits a horse", "Behind the fence stands a tall oak tree",
# "In the background is a red barn". Clipping at the first boundary kept the
# place ("Off to one side") or nothing at all, so a correct catch shipped
# without its noun. When a line opens with a locative and has one of these
# verbs, the object is what follows the verb.
_LOCATIVE_START = re.compile(
    r"^(?:off|behind|beside|next\s+to|in|on|at|near|nearby|above|below|over|"
    r"under|across|along|beyond|inside|outside|among|between|around|there|here|"
    r"to\s+the\s+(?:left|right))\b",
    re.IGNORECASE,
)
_INVERSION_VERB = re.compile(
    r"\b(?:sits|sit|stands|stand|is|are|was|were|lies|lie|hangs|hang|flies|fly|"
    r"runs|walks|rests|grows|appears|perches|looms|rises|waits|lays|lay)\s+",
    re.IGNORECASE,
)

# Single words too generic to be a useful CLIP query / regen exclusion.
_GENERIC_DROP = {
    "photo", "image", "picture", "scene", "object", "objects", "thing",
    "things", "activity", "area", "part", "background", "foreground",
}


def _clean_wrong_item(raw: str) -> Optional[str]:
    """Normalize a raw LLM 'WRONG:' line into a short, CLIP-checkable noun phrase,
    or None if it's meta-commentary rather than a named absent object.

    Verifiers frequently violate the 'WRONG: <object>' format and emit whole
    sentences ("A golden retriever dog runs ahead of them", "There are no other
    people visible in the image"). Taken verbatim those (a) read as garbage FAIL
    reasons, (b) defeat the Pass-3 CLIP cross-check — a long phrase embedded as
    "a photo of <sentence>" always scores below median, so it's never overridden
    and gets falsely confirmed — and (c) pollute the regeneration's "do NOT
    mention" list. This reduces them to the head noun.
    """
    if not raw:
        return None
    s = raw.strip().strip('"').strip().rstrip(".").strip()
    if not s:
        return None
    low = s.lower()
    if any(p in low for p in _META_WRONG_PATTERNS):
        return None
    # Negation sentence: "(there is/are) no [other] X [visible/present/in...]" -> X
    neg = re.search(
        r"\bno\s+(?:other\s+|visible\s+|any\s+|more\s+)*"
        r"([a-z][a-z\- ]*?)"
        r"(?:\s+(?:visible|present|seen|that|which|is|are|in|on|near)\b|$)",
        low,
    )
    if neg:
        s = neg.group(1).strip()
    elif _LOCATIVE_START.match(s):
        lead = re.match(r"^[^,]{1,40},\s*(?=\S)", s)
        inv = _INVERSION_VERB.search(s)
        if lead:
            # "Nearby, a kite rests on the ground": the place is set off by a
            # comma and the sentence after it is in normal order.
            s = s[lead.end():]
        elif inv and s[inv.end():].strip() and not _WRONG_CLAUSE_BOUNDARY.match(
                s[inv.end():]):
            # Inverted: the object follows the verb (not a preposition).
            s = s[inv.end():].strip()
    # Clip at the first clause/verb/preposition boundary -> keep the head noun.
    # Leading articles are intentionally KEPT ("a flying saucer" stays as-is).
    s = _WRONG_CLAUSE_BOUNDARY.split(s, maxsplit=1)[0].strip().rstrip(",;:").strip()
    words = s.split()
    if not words:
        return None
    if len(words) > 6:
        words = words[:6]
        s = " ".join(words)
    if len(words) == 1 and words[0].lower() in _GENERIC_DROP:
        return None
    return s


def llm_verify_description(
    image_path: str,
    description: str,
    tags: list[str],
    model: str = "llava",
) -> list[dict]:
    """Use LLM to find hallucinations in a photo description.

    Instead of asking the LLM to verify a checklist of nouns (which requires
    good noun extraction), this gives the LLM the full description and asks
    it to identify errors. This produces much better results because:
      - The LLM sees the full context, not isolated words
      - No noun extraction needed — the LLM identifies the claims itself
      - The skeptical framing ("find ERRORS") counters confirmation bias

    Args:
        image_path: Path to the image.
        description: The original description to verify.
        tags: The original tags to verify.
        model: Ollama model name.

    Returns:
        List of confirmed hallucinations:
          [{"noun": str, "llm_says": "NO"}, ...]
        An empty list means the model answered ALL CORRECT.

    Raises:
        UnusableAnswer: the model gave no usable verdict (empty, cut off).
        Any error from the chat call (connection refused, timeout, ...).
        Never returns [] for a failure: that would stamp the photo verified.
    """
    from .describe import UnusableAnswer, _ollama_chat_with_retry

    if not description and not tags:
        return []

    # Build the text to verify — combine description and tags
    verify_text = description or ""
    if tags:
        verify_text += f"\n\nTags: {', '.join(tags)}"

    prompt = VERIFY_PROMPT.format(description=verify_text)

    logger.info("  LLM verify prompt:\n%s", prompt)

    # No answer is never a verdict. [] means "ALL CORRECT" and stamps the
    # photo verified, so every failure propagates: a cut-off answer
    # (UnusableAnswer) and anything else the call raises. The worker defers
    # transport errors (worker._TRANSIENT) and reports the rest as a failure
    # row; verify_photos logs and skips. Returning [] here once let a dead
    # backend mark every photo it touched as verified.
    response = _ollama_chat_with_retry(
        model=model,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [str(image_path)],
        }],
        role="verify",
    )

    if not response or not response.strip():
        raise UnusableAnswer("verify: the model returned no answer")

    logger.info("  LLM raw response:\n%s", response.strip())

    # Parse response: look for "WRONG:" lines
    confirmed = []
    if "ALL CORRECT" in response.upper():
        logger.info("  LLM says: ALL CORRECT")
        return []

    for line in response.strip().split("\n"):
        match = re.match(r"^\s*WRONG:\s*(.+)", line, re.IGNORECASE)
        if match:
            raw_item = match.group(1).strip().rstrip(".")
            noun = _clean_wrong_item(raw_item)
            if not noun:
                logger.info("    WRONG (dropped as meta/empty): %s", raw_item)
                continue
            confirmed.append({"noun": noun, "llm_says": "NO"})
            logger.info("    WRONG: %s (raw: %s)", noun, raw_item)

    return confirmed


def check_description(
    image_path: str,
    description: str,
    tags: list[str],
    clip_embedding: Optional[list[float]],
    verify_model: str = "llava",
    *,
    llm_all: bool = False,
    clip_threshold: float = 0.18,
) -> dict:
    """The worker's three-stage check, with no DB write and no regeneration:

      1. CLIP gate — nouns/tags the photo's embedding does not support. If
         none are flagged the description passes without asking the LLM.
      2. LLM — the verify model lists WRONG: claims (`llm_verify_description`).
      3. CLIP override — an LLM finding CLIP scores at or above the median
         similarity is dropped.

    Returns {"stage": "clip_clean" | "llm_cleared" | "clip_override" |
    "confirmed", "clip_flags": [...], "llm_items": [...], "confirmed": [...]}.

    `llm_all=True` skips stages 1 and 3: the verify model's own answer, which
    is what a model comparison needs (the eval harness, evals/verify_eval.py).
    The default is exactly what `worker._process_verify` ships.
    """
    clip_flags: list = []
    desc_scores: list = []
    tag_scores: list = []
    if clip_embedding and not llm_all:
        desc_scores = clip_score_description(clip_embedding, description) if description else []
        tag_scores = clip_score_tags(clip_embedding, tags) if tags else []
        desc_flagged, tag_flagged, all_clip_items = _flag_by_clip(
            desc_scores, tag_scores, clip_threshold=clip_threshold)
        clip_flags = [item for item in all_clip_items
                      if any(f.get("noun") == item.get("noun") for f in desc_flagged)
                      or any(f.get("tag") == item.get("tag") for f in tag_flagged)]
        if not desc_flagged and not tag_flagged:
            return {"stage": "clip_clean", "clip_flags": clip_flags,
                    "llm_items": [], "confirmed": []}

    confirmed = llm_verify_description(image_path, description, tags, model=verify_model)
    if not confirmed:
        return {"stage": "llm_cleared", "clip_flags": clip_flags,
                "llm_items": [], "confirmed": []}

    verified = confirmed
    if clip_embedding and not llm_all:
        import numpy as np
        from .clip_embed import embed_text
        photo_vec = np.array(clip_embedding, dtype=np.float32)
        sims = [x["similarity"] for x in desc_scores] + [x["similarity"] for x in tag_scores]
        median_sim = float(np.median(sims)) if sims else 0.0
        verified = []
        for item in confirmed:
            text_emb = embed_text(f"a photo of {item['noun']}")
            if text_emb is not None:
                text_vec = np.array(text_emb, dtype=np.float32)
                if float(np.dot(photo_vec, text_vec)) >= median_sim:
                    continue  # CLIP overrides LLM
            verified.append(item)
    if not verified:
        return {"stage": "clip_override", "clip_flags": clip_flags,
                "llm_items": confirmed, "confirmed": []}
    return {"stage": "confirmed", "clip_flags": clip_flags,
            "llm_items": confirmed, "confirmed": verified}


# ---------------------------------------------------------------------------
# Full verification pipeline
# ---------------------------------------------------------------------------

def _flag_by_clip(desc_scores, tag_scores, clip_threshold):
    """Flag nouns/tags using both absolute threshold and relative scoring.

    Uses two strategies:
      1. Absolute: anything below clip_threshold is flagged.
      2. Relative: anything more than 1.5 std deviations below the median is
         flagged, even if above the absolute threshold.

    Returns (desc_flagged, tag_flagged, all_clip_items) where the first two
    are lists of flagged items and all_clip_items is the full scored list
    for logging purposes.
    """
    import numpy as np

    # Collect all similarity scores for computing median/std
    all_sims = [s["similarity"] for s in desc_scores] + [s["similarity"] for s in tag_scores]
    median_sim = float(np.median(all_sims)) if all_sims else 0.0
    std_sim = float(np.std(all_sims)) if len(all_sims) > 1 else 0.0
    relative_threshold = median_sim - 1.5 * std_sim if std_sim > 0 else 0.0

    effective_threshold = max(clip_threshold, relative_threshold)
    logger.info("  CLIP thresholds: absolute=%.4f, relative=%.4f (median=%.4f, std=%.4f) → effective=%.4f",
                clip_threshold, relative_threshold, median_sim, std_sim, effective_threshold)

    desc_flagged = []
    tag_flagged = []
    all_clip_items = []

    for s in desc_scores:
        flagged = s["similarity"] < effective_threshold
        status = "FLAGGED" if flagged else "ok"
        logger.info("    %-20s  sim=%.4f  %s", s["noun"], s["similarity"], status)
        item = {"type": "description", **s}
        all_clip_items.append(item)
        if flagged:
            desc_flagged.append(s)

    for s in tag_scores:
        flagged = s["similarity"] < effective_threshold
        status = "FLAGGED" if flagged else "ok"
        logger.info("    tag %-16s  sim=%.4f  %s", s["tag"], s["similarity"], status)
        item = {"type": "tag", **s}
        all_clip_items.append(item)
        if flagged:
            tag_flagged.append(s)

    return desc_flagged, tag_flagged, all_clip_items


def verify_photo(
    db,
    photo: dict,
    photo_embedding: list[float] | None = None,
    clip_threshold: float = 0.18,
    verify_model: str = "llava",
    regen_model: str = "llama3.2-vision",
    auto_regenerate: bool = True,
    llm_all: bool = False,
) -> dict:
    """Run full two-pass verification on a single photo.

    Args:
        db: PhotoDB instance.
        photo: Photo dict from database (must have id, filepath, description, tags).
        photo_embedding: Pre-computed CLIP embedding. If None, will be loaded from DB.
        clip_threshold: CLIP similarity threshold for flagging.
        verify_model: Ollama vision model for verification (should differ from regen_model).
        regen_model: Ollama model for regenerating descriptions/tags on failure.
        auto_regenerate: If True, regenerate description/tags when hallucinations found.
        llm_all: If True, skip CLIP gate and always run LLM verification.

    Returns:
        dict with keys:
          status: 'pass' | 'fail' | 'regenerated'
          clip_flags: list of CLIP-flagged items
          llm_confirmed: list of LLM-confirmed hallucinations
          regenerated: bool
    """
    description = photo.get("description") or ""
    tags_raw = photo.get("tags")
    tags = json.loads(tags_raw) if tags_raw and isinstance(tags_raw, str) else (tags_raw or [])
    filepath = db.resolve_filepath(photo.get("filepath", ""))
    photo_id = photo["id"]

    result = {
        "status": "pass",
        "clip_flags": [],
        "llm_confirmed": [],
        "regenerated": False,
    }

    if not description and not tags:
        # Nothing to verify
        _save_verification(db, photo_id, "pass", [])
        return result

    # Get photo CLIP embedding
    if photo_embedding is None:
        from .db import _serialize_float_list, _deserialize_float_list, CLIP_DIMENSIONS
        row = db.conn.execute(
            "SELECT embedding FROM clip_embeddings WHERE photo_id = ?", (photo_id,)
        ).fetchone()
        if row:
            photo_embedding = _deserialize_float_list(row["embedding"], CLIP_DIMENSIONS)

    if photo_embedding is None:
        # Can't do CLIP check without embedding — skip to LLM only
        logger.debug("No CLIP embedding for photo %d, skipping CLIP check", photo_id)
        _save_verification(db, photo_id, "pass", [])
        return result

    # --- Pass 1: CLIP scoring (informational for batch filtering) ---
    desc_scores = clip_score_description(photo_embedding, description) if description else []
    tag_scores = clip_score_tags(photo_embedding, tags) if tags else []

    desc_flagged, tag_flagged, all_clip_items = _flag_by_clip(desc_scores, tag_scores, clip_threshold)
    result["clip_flags"] = [item for item in all_clip_items
                            if any(f.get("noun") == item.get("noun") and f.get("similarity") == item.get("similarity")
                                   for f in desc_flagged)
                            or any(f.get("tag") == item.get("tag") and f.get("similarity") == item.get("similarity")
                                   for f in tag_flagged)]

    # Decide whether to run LLM verification
    needs_llm = llm_all or desc_flagged or tag_flagged
    if not needs_llm:
        logger.info("  CLIP pass: no nouns below effective threshold")
        _save_verification(db, photo_id, "pass", [])
        return result

    # --- Pass 2: LLM verification ---
    # Instead of checking individual nouns, give the LLM the full description
    # and ask it to identify errors. This avoids the noun extraction problem.
    if filepath and Path(filepath).exists():
        confirmed = llm_verify_description(filepath, description, tags, model=verify_model)
        logger.info("  LLM found %d error(s): %s",
                     len(confirmed),
                     ", ".join(c["noun"] for c in confirmed) if confirmed else "(none)")
    else:
        # CLIP flagged something and the LLM cannot look: no verdict. Saving
        # 'pass' here would mark an unchecked photo verified.
        raise FileNotFoundError(f"photo file not found for LLM verify: {filepath}")

    if not confirmed:
        # LLM says description is correct — pass
        _save_verification(db, photo_id, "pass", result["clip_flags"])
        return result

    # --- Pass 3: CLIP cross-check on LLM findings ---
    # The LLM may over-flag. Check each flagged item against CLIP: if CLIP
    # gives it a reasonable similarity score, the object is probably there
    # and the LLM is wrong. Both must agree to confirm a hallucination.
    from .clip_embed import embed_text
    import numpy as np

    photo_vec = np.array(photo_embedding, dtype=np.float32)
    all_sims = [s["similarity"] for s in desc_scores] + [s["similarity"] for s in tag_scores]
    median_sim = float(np.median(all_sims)) if all_sims else 0.0

    verified_confirmed = []
    for item in confirmed:
        noun = item["noun"]
        # Extract key words from the LLM's finding for CLIP check
        # e.g. "adult crouching holding a frisbee" → check "frisbee"
        # Use the whole phrase as CLIP handles it well
        text_emb = embed_text(f"a photo of {noun}")
        if text_emb is not None:
            text_vec = np.array(text_emb, dtype=np.float32)
            sim = float(np.dot(photo_vec, text_vec))
            # If CLIP gives it above-median similarity, override the LLM
            if sim >= median_sim:
                logger.info("    CLIP override: '%s' sim=%.4f >= median=%.4f — keeping (LLM was wrong)",
                            noun, sim, median_sim)
                continue
            else:
                logger.info("    CLIP confirms: '%s' sim=%.4f < median=%.4f — hallucination",
                            noun, sim, median_sim)
        verified_confirmed.append(item)

    result["llm_confirmed"] = verified_confirmed

    if not verified_confirmed:
        logger.info("  All LLM findings overridden by CLIP — pass")
        _save_verification(db, photo_id, "pass", result["clip_flags"])
        return result

    logger.info("  Confirmed %d hallucination(s) after CLIP cross-check: %s",
                len(verified_confirmed),
                ", ".join(c["noun"] for c in verified_confirmed))

    # --- Hallucinations confirmed by both LLM and CLIP ---
    result["status"] = "fail"
    confirmed_nouns = {c["noun"] for c in verified_confirmed}

    if auto_regenerate and filepath and Path(filepath).exists():
        regenerated = _regenerate(db, photo_id, filepath, confirmed_nouns, tags, regen_model)
        if regenerated:
            result["status"] = "regenerated"
            result["regenerated"] = True

    _save_verification(db, photo_id, result["status"], result["clip_flags"])
    return result


def _regenerate(
    db,
    photo_id: int,
    filepath: str,
    confirmed_nouns: set,
    old_tags: list[str],
    model: str,
) -> bool:
    """Regenerate description and/or tags for a photo with confirmed hallucinations."""
    from .describe import describe_photo, DESCRIBE_PROMPT

    regenerated = False

    # Regenerate description with a stricter prompt
    strict_prompt = DESCRIBE_PROMPT + (
        "\n\nIMPORTANT: A previous description of this photo was found to contain "
        "hallucinated objects that are NOT in the image. Be extra careful to ONLY "
        "describe what you can clearly see. Do NOT mention: "
        + ", ".join(sorted(confirmed_nouns)) + "."
    )

    new_desc = describe_photo(filepath, model=model, prompt=strict_prompt)
    if new_desc:
        db.conn.execute(
            "UPDATE photos SET description = ? WHERE id = ?",
            (new_desc, photo_id),
        )
        regenerated = True
        logger.info("  Regenerated description for photo %d", photo_id)

    # The text-derived passes were extracted from the hallucinated text, so
    # re-queue them. (This used to re-tag into the legacy `tags` column, NULL
    # since the v23 split and read by nothing current.)
    if regenerated:
        db.invalidate_description_dependents(photo_id, include_verify=False)
        db.conn.commit()

    return regenerated


def _save_verification(db, photo_id: int, status: str, flags: list):
    """Write verification results to the database."""
    # UTC with an explicit Z, like the worker (worker._utc_stamp).
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    flags_json = json.dumps(flags) if flags else None
    db.conn.execute(
        """UPDATE photos
           SET verified_at = ?, verification_status = ?, hallucination_flags = ?
           WHERE id = ?""",
        (now, status, flags_json, photo_id),
    )
    db.conn.commit()


# ---------------------------------------------------------------------------
# Batch verification
# ---------------------------------------------------------------------------

def verify_photos(
    db,
    photos: list[dict] | None = None,
    clip_threshold: float = 0.18,
    verify_model: str = "llava",
    regen_model: str = "llama3.2-vision",
    auto_regenerate: bool = True,
    force: bool = False,
    llm_all: bool = False,
) -> dict:
    """Verify descriptions and tags for multiple photos.

    Args:
        db: PhotoDB instance.
        photos: List of photo dicts. If None, queries all photos with descriptions.
        clip_threshold: CLIP similarity threshold for flagging.
        verify_model: Ollama vision model for the verification pass.
        regen_model: Ollama model for regenerating descriptions on failure.
        auto_regenerate: Auto-regenerate on confirmed hallucinations.
        force: Re-verify even previously verified photos.

    Returns:
        Summary dict: {total, checked, passed, failed, regenerated}
    """
    from .db import _deserialize_float_list, CLIP_DIMENSIONS

    if photos is None:
        if force:
            rows = db.conn.execute(
                "SELECT * FROM photos WHERE (description IS NOT NULL OR tags IS NOT NULL) "
                "AND media_type IS NULL"   # verify is still-only (video-support D18)
            ).fetchall()
        else:
            rows = db.conn.execute(
                """SELECT * FROM photos
                   WHERE (description IS NOT NULL OR tags IS NOT NULL)
                   AND verified_at IS NULL AND media_type IS NULL"""
            ).fetchall()
        photos = [dict(r) for r in rows]

    total = len(photos)
    if total == 0:
        print("  No photos to verify.")
        return {"total": 0, "checked": 0, "passed": 0, "failed": 0, "regenerated": 0}

    # Bulk-load CLIP embeddings for efficiency
    photo_ids = [p["id"] for p in photos]
    embeddings = {}
    batch_size = 500
    for i in range(0, len(photo_ids), batch_size):
        batch = photo_ids[i : i + batch_size]
        placeholders = ",".join("?" * len(batch))
        rows = db.conn.execute(
            f"SELECT photo_id, embedding FROM clip_embeddings WHERE photo_id IN ({placeholders})",
            batch,
        ).fetchall()
        for r in rows:
            embeddings[r["photo_id"]] = _deserialize_float_list(r["embedding"], CLIP_DIMENSIONS)

    stats = {"total": total, "checked": 0, "passed": 0, "failed": 0, "regenerated": 0}

    for i, photo in enumerate(photos):
        pid = photo["id"]
        fname = photo.get("filename", f"id={pid}")
        print(f"  [{i+1}/{total}] {fname} ... ", end="", flush=True)

        emb = embeddings.get(pid)
        try:
            result = verify_photo(
                db, photo,
                photo_embedding=emb,
                clip_threshold=clip_threshold,
                verify_model=verify_model,
                regen_model=regen_model,
                auto_regenerate=auto_regenerate,
                llm_all=llm_all,
            )
        except Exception as e:
            # No verdict (cut off, empty, or the backend failed). Leave the
            # photo unverified so a later run picks it up; never record a pass.
            msg = str(e) or type(e).__name__
            print(f"skipped — {msg}")
            db.log_error("verify", photo.get("filepath") or str(pid), msg)
            continue

        stats["checked"] += 1
        if result["status"] == "pass":
            stats["passed"] += 1
            if result["clip_flags"]:
                flagged_items = ", ".join(
                    f"{f.get('noun', f.get('tag'))}={f['similarity']:.4f}"
                    for f in result["clip_flags"]
                )
                print(f"pass (CLIP flagged [{flagged_items}], LLM cleared)")
            else:
                print("pass")
        elif result["status"] == "regenerated":
            stats["regenerated"] += 1
            confirmed = [c["noun"] for c in result["llm_confirmed"]]
            print(f"REGENERATED — hallucinations: {', '.join(confirmed)}")
        else:
            stats["failed"] += 1
            confirmed = [c["noun"] for c in result["llm_confirmed"]]
            print(f"FAIL — hallucinations: {', '.join(confirmed)}")

    return stats
