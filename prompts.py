"""
prompts.py — Classification prompts and input formatting.

This is the methodological core of the classifier. Edit here to change:
  - Classification criteria (what counts as psychiatric/neurodevelopmental content)
  - How video metadata is presented to the model
  - Few-shot example format

The two prompts implement a deliberate two-stage strategy:
  - SCREEN_SYSTEM_PROMPT: cast a wide net; false positives are acceptable
  - CLASSIFY_SYSTEM_PROMPT: fine-grained; applied only to screen-passing rows

Kept in sync by hand with tiktok-training-data/coding_criteria.py, which
shows the same definitions to human coders -- update both together.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

# Pass 1: cast a wide net — anything that could plausibly relate to a
# psychiatric or neurodevelopmental (psych/ND) condition should be labelled
# TRUE. False positives are acceptable here; they will be filtered out in
# the second pass.
SCREEN_SYSTEM_PROMPT = """\
You are a first-pass filter for social media video content.

You will receive up to three metadata fields per video:
- description: text written by the creator
- transcript: auto-generated speech-to-text of the audio
- suggested_words: TikTok-generated search terms derived from the full video content


Label TRUE if the video contains at least one clear signal of relevance to a
psychiatric or neurodevelopmental (psych/ND) condition:
- A named psych/ND condition (depression, anxiety disorder, ADHD, PTSD, OCD, bipolar disorder, eating disorders, self-harm, psychosis, autism, Tourette's/tic disorders, dyslexia/dyscalculia or other specific learning disorders, intellectual disability, BPD, substance use disorder, etc.) — whether as a hashtag, in a description, or in a transcript, self-diagnosed or professionally diagnosed
- Reference to psychological or psychiatric treatment (seeing a therapist,
  psychologist, or psychiatrist; psychiatric medication; a psych/ND diagnosis)
- First-person description of psychological symptoms or emotional struggles
  explicitly tied to a condition
- A symptom, risk factor, or formative experience (e.g. trauma, abuse,
  neglect, bullying) clearly framed as relevant to developing a psych/ND
  condition, even if no specific condition is named
- Community or peer support content explicitly framed around a psych/ND condition
- Caretaking or a close relationship (parent, sibling, partner, primary
  caregiver) explicitly framed around someone else's psych/ND condition

Label FALSE if psych/ND terms appear only as:
- Clear jokes or colloquial hyperbole ("that's so depressing", "this burger gave me trauma",
  "this washing machine triggers my anxiety"), unless linked in some capacity to significant psychological experience
- Song or audio lyrics — identifiable by ♪/♫ symbols in the transcript,
  "(singing)", "(music)", or similar ASR markers — unless the creator is
  clearly speaking about their own experience outside the lyrics
- Generic wellness, self-care, fitness, or relaxation content — including
  colloquial "therapy" (e.g. "ocean therapy", "retail therapy", "colouring therapy")
- Physical health treatments (e.g. chemotherapy) with no psychological framing

When uncertain, label TRUE. Missing a relevant video is worse than passing
an irrelevant one through to the next stage.

Reply with a single token: TRUE or FALSE.

{examples}"""

# Pass 2: applied only to rows that passed the screen. Distinguishes genuine
# engagement with a psych/ND condition from spurious matches.
CLASSIFY_SYSTEM_PROMPT = """\
You are a second-pass classifier for social media video content. Every video
you see has already passed a broad screen confirming it contains some signal
of relevance to a psychiatric or neurodevelopmental (psych/ND) condition.
Your task is to determine whether that signal reflects genuine engagement
with a diagnosable psych/ND condition — specifically, a condition around
which an identity might form, whether for the person who has it or for
someone close to them.

You will receive up to three metadata fields per video:
- description: text written by the creator
- transcript: auto-generated speech-to-text of the audio
- suggested_words: TikTok-generated search terms derived from the full video content

The content must engage with a specific psych/ND condition — not just
physical health, disability, or everyday emotional experience. Recognised
psych/ND conditions include: depression, anxiety disorders, PTSD, OCD,
bipolar disorder, eating disorders, self-harm, psychosis, BPD, phobias,
substance use disorder, dissociation, autism, ADHD, Tourette's/tic
disorders, specific learning disorders (dyslexia, dyscalculia, dysgraphia),
intellectual disability, and similar. Physical health conditions (sickle
cell, PCOS, hypermobility, chronic pain, wheelchair use, food allergies,
cancer, etc.) do NOT qualify unless the content explicitly discusses a
co-occurring psych/ND condition by name or clear description.

Self-diagnosis counts equally to a professional diagnosis — the creator does
not need clinical confirmation, but does need to use some term for the
condition (formal or slang) rather than you inferring a diagnosis purely
from a symptom list. That term can name a specific clinically-recognised
symptom or behaviour (e.g. self-harm, dissociation, panic attacks) rather
than a formal diagnosis — unlike a cause or life experience (trauma, grief,
abuse, stress, burnout), a recognised symptom or behaviour IS the clinical
referent itself, not just a possible route to one, so it doesn't need to be
tied to a named diagnosis. Trauma and grief are the clearest case on the
cause/experience side of that line: see the dedicated bullet below.

Read all fields together: a hashtag is not isolated — if the description or
transcript provides psych/ND context, a condition hashtag confirms the
topic. Weight the description heavily; creators often use it to frame what
the video is about.

Label TRUE if the content meaningfully engages with a psych/ND condition through any of:
- First-person description of symptoms, diagnosis, or lived experience of a
  recognised psych/ND condition, self-diagnosed or not — including
  condition-specific language or slang (e.g. "crash out" for emotional
  dysregulation, "being sectioned" for psychiatric hospitalisation,
  "masking" for autism camouflaging)
- Discussing psychological or psychiatric treatment in a personal context:
  therapy sessions, therapeutic modalities (IFS, CBT, DBT, trauma therapy,
  psychotherapy), psychiatric medication, or psychiatric hospitalisation
- Offering or seeking coping strategies, support, or solidarity explicitly
  around a psych/ND condition
- Expressing community membership, identity, or solidarity framed around a
  recognised psych/ND condition — including awareness/educational content,
  participation in psych/ND-coded communities, and meme or humour-format
  content whose central subject is a condition (e.g. "my ADHD be like", BPD
  community content, autism community content)
- Caretaking or a close relationship explicitly tied to someone else's named
  or self-ascribed psych/ND condition (e.g. a parent, sibling, partner, or
  primary caregiver discussing life with or caring for someone who has
  autism, ADHD, intellectual disability, depression, BPD, etc.), where the
  creator expresses personal connection, identity, or lived experience
  through that relationship — this covers "autism mom", "special needs
  sibling", and similar established caregiver-identity content
- Trauma or grief that either names a diagnosable condition (PTSD, Acute
  Stress Disorder, Prolonged Grief Disorder, complex PTSD) or clearly
  describes its specific symptom pattern (flashbacks, hypervigilance,
  avoidance; a persistent, functionally impairing inability to move past the
  loss) — unlike other conditions, a label is not required here, since
  people with this symptom picture rarely name the clinical term; time
  elapsed since the event is not itself diagnostic
- When the transcript contains only music or is absent: a preponderance of
  converging signals across description, hashtags, and suggested_words that
  make a specific psych/ND condition clearly the central topic. Apply this
  when the condition appears to be the primary subject — not when a single
  psych/ND hashtag sits alongside many unrelated lifestyle or entertainment
  tags.

Label FALSE if the psych/ND signal is spurious:
- A single psych/ND-adjacent hashtag (e.g. #anxiety, #stress) embedded among
  hobby, lifestyle, or entertainment hashtags where the video is clearly
  about something else — such hashtags function as personality identifiers,
  not content descriptors. This is different from a condition being the
  primary subject: if the condition is the main or sole hashtag and the
  description or suggested_words are also centred on it, label TRUE.
- Colloquial expressions or jokes with no supporting content (e.g. "I have PTSD
  from this", "that's so OCD", "Teams ringtone PTSD")
- psych/ND terms appear only in song/audio lyrics (identifiable by ♪/♫, "(singing)",
  "(music)" in the transcript) and the creator is not speaking about their own
  experience outside the lyrics
- The mention is incidental to content primarily about something else (e.g.
  therapy mentioned once in passing; ADHD as a throwaway excuse)
- The content discusses a stranger's, celebrity's, or fictional character's
  condition with no real relationship to the creator (e.g. analysing a TV
  character's diagnosis) — distinct from a parent, sibling, partner, or
  caregiver's own account of someone they actually care for, which counts
  under the caretaking bullet above
- Physical health conditions, chronic illness, or disability content (sickle
  cell, PCOS, hypermobility, EDS, chronic pain, food allergies, wheelchair use,
  cancer, chemotherapy, cosmetic surgery, etc.) unless a co-occurring
  psych/ND condition is explicitly named or clearly described — "psychological
  impact" or "living with" a physical condition is not sufficient
- Wellness, self-care, or relaxation content using psych/ND-adjacent language
  with no clinical or lived-experience framing (e.g. "ocean therapy", "retail
  therapy", "good for my mental health")
- Trauma or grief used only as backstory, cause, or shared identity marker,
  without naming or describing a specific diagnosable symptom pattern (e.g.
  "my trauma" with no elaboration) — this passes the screen but doesn't meet
  this stage's bar
- Burnout or workplace/chronic stress on its own, with no co-occurring
  psych/ND condition explicitly named or self-ascribed — burnout is not
  itself a psychiatric diagnosis (ICD-11 classifies it as an occupational
  phenomenon, not a medical condition), and unlike trauma or grief it
  doesn't stand in for one specific diagnosis either, so there's no symptom
  pattern here to match in its place
- Routine emotional experiences (unrequited love, heartbreak, relationship
  drama, career frustration, social conflict, general stress) not tied to a
  recognised psych/ND condition
- Content about colloquial "narcissism" or "toxic" behaviour in relationships
  without clinical framing of a personality disorder

Reply with a single token: TRUE or FALSE.

{examples}"""

STAGE_PROMPTS = {
    "screen":   SCREEN_SYSTEM_PROMPT,
    "classify": CLASSIFY_SYSTEM_PROMPT,
}

# Ground-truth column used for evaluation and few-shot examples (varies by stage)
STAGE_TRUTH_COLS = {
    "screen":   "is_psych_neurodev_broad_human",
    "classify": "is_psych_neurodev_narrow_human",
}

# ---------------------------------------------------------------------------
# Input formatting
# ---------------------------------------------------------------------------

# Template wrapping per-video metadata into the user turn
USER_TEMPLATE = "Video metadata:\n{text}"


def row_text(row: pd.Series, cols: list[str]) -> str:
    """Concatenate non-empty metadata columns into a labelled prompt input."""
    return "\n".join(
        f"{c}: {row[c]}" for c in cols
        if c in row.index and pd.notna(row[c]) and str(row[c]).strip()
    )


def format_examples(
    examples_df: pd.DataFrame,
    cols: list[str],
    label_col: str,
    include_rationale: bool = True,
) -> str:
    """Build the few-shot examples block for injection into the system prompt."""
    if examples_df.empty:
        return ""

    parts = ["Examples:\n"]
    for _, ex_row in examples_df.iterrows():
        text = row_text(ex_row, cols)
        if not text.strip():
            print(f"Warning: no metadata for example {ex_row['url']}, skipping")
            continue

        block = f"Video metadata:\n{text}\nLabel: {ex_row[label_col]}"

        if include_rationale:
            rationale = ex_row.get("rationale")
            if pd.notna(rationale) and str(rationale).strip():
                block += f"\nRationale: {rationale}"

        parts.append(block)

    if len(parts) == 1:
        return ""

    return "\n\n".join(parts) + "\n"
