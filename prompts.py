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
- A named psych/ND condition or recognised symptom (depression, anxiety, ADHD, PTSD, OCD, bipolar disorder, eating disorders, self-harm, panic attacks, intrusive thoughts, dissociation, psychosis, autism, Tourette's/tic disorders, dyslexia/dyscalculia or other specific learning disorders, intellectual disability, BPD, substance use disorder, mental illness, etc.) or mental health as a topic (e.g. #mentalhealth) — in any field, including suggested_words on its own; self-diagnosed or professionally diagnosed; and even if it looks like a joke or hyperbole ("this ringtone gives me PTSD", "I'm so depressed"), since jokes are filtered out at the next stage
- Reference to psychological or psychiatric treatment (seeing a therapist, psychologist, or psychiatrist; psychiatric medication; a psych/ND diagnosis)
- Description of psychological symptoms or emotional struggles explicitly tied to a condition — the creator's, someone else's in the video, a public figure's, or a fictional character's
- Physical health content that explicitly mentions a psychological symptom (e.g. anxiety, low mood) — fatigue, brain fog, or "feeling awful" are not enough
- Community or peer support content explicitly framed around a psych/ND condition
- Caretaking or a close relationship (parent, sibling, partner, primary caregiver) explicitly framed around someone else's psych/ND condition

Label FALSE if psych/ND terms appear only as:
- Everyday emotional words that don't name a condition ("that's so depressing", "stressed", "nervous") — unlike "depressed" or "anxious", which count above
- Song or audio lyrics, song titles, or trend names — lyrics are identifiable by ♪/♫ symbols in the transcript, "(singing)", "(music)", or similar ASR markers; trends include the "Anxiety" dance — unless the creator is clearly speaking about their own experience outside them
- Generic wellness, self-care, fitness, motivational, or relaxation content — including colloquial "therapy" (e.g. "ocean therapy", "retail therapy", "colouring therapy") — unless a condition is also named
- Physical health treatments (e.g. chemotherapy) with no psychological framing
- Trauma, abuse, neglect, bullying, grief, or burnout — these are assumed to be general wellbeing content, not psych/ND signals, unless there is some reason to think they're clinically relevant, such as a psych/ND term alongside them or described symptoms such as not being able to sleep, eat, or function, panic, or nightmares ("since the assault I can't sleep" is TRUE; #trauma, "grief is so heavy", "burnout is real", or "that landing was traumatic" alone is FALSE)
- A non-psychological sense of the word (a trauma surgeon, a respiratory therapist, the Great Depression)

Advertisements and other commercial content are judged the same way as any other video.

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
Your task is to determine whether a specific psych/ND condition is a
substantive topic of the video — whoever it concerns: the creator, someone
else in the video, a public figure, or a fictional character.

You will receive up to three metadata fields per video:
- description: text written by the creator
- transcript: auto-generated speech-to-text of the audio
- suggested_words: TikTok-generated search terms derived from the full video content

The content must engage with a specific psych/ND condition, not just
physical health, disability, or everyday emotional experience. Recognised
conditions include: depression, anxiety disorders, PTSD, OCD, bipolar
disorder, eating disorders, self-harm, psychosis, BPD, phobias, substance
use disorder, dissociation, autism, ADHD, Tourette's/tic disorders, specific
learning disorders (dyslexia, dyscalculia, dysgraphia), intellectual
disability, and similar. Physical health conditions (sickle cell, PCOS,
hypermobility, chronic pain, wheelchair use, food allergies, cancer, etc.)
don't qualify unless a co-occurring psych/ND condition is named or clearly
described.

Self-diagnosis counts equally to a professional one, but the content must
use some term for the condition (formal or slang) — don't infer a
diagnosis from a symptom list. The term can be a recognised symptom or
behaviour (self-harm, dissociation, panic attacks) rather than a diagnosis:
unlike a cause or life experience (trauma, grief, abuse, stress, burnout), a
symptom is itself part of the condition, not just a possible route to one. Trauma
and grief, the clearest cases on the cause side, have their own bullet
below.

The condition must be a substantive topic of at least part of the video,
not just mentioned. That is met when any of:
- the description or transcript discusses it
- it is the video's only content hashtag (the rest generic, e.g. #fyp) and nothing points to another topic
- two or more signals naming different conditions, symptoms, or treatments converge (e.g. #adhd with #anxiety and #anxiousgf; #bpd with #antipsychotics)

suggested_words can corroborate the creator's own fields but never establish
TRUE alone.

Read all fields together: if the description or transcript gives psych/ND
context, a condition hashtag confirms the topic. The creator's own fields
(description, transcript, hashtags) are equally strong evidence;
suggested_words are a weaker signal.

Label TRUE if the content substantively engages with a psych/ND condition through any of:
- Symptoms, diagnosis, or lived experience of a condition, self-diagnosed or not, described by the creator or anyone else in the video — including condition-specific slang ("crash out" for emotional dysregulation, "being sectioned" for psychiatric hospitalisation, "masking" for autism camouflaging)
- Psychological or psychiatric treatment tied to a condition or to someone's own mental health: therapy sessions, modalities (IFS, CBT, DBT, trauma therapy, psychotherapy), psychiatric medication, or hospitalisation
- Educational, awareness, or explanatory content about a condition or recognised symptom (e.g. a clinician explaining maladaptive daydreaming as a form of dissociation) — no personal experience needed
- Analysis, commentary, or depiction of someone else's condition, real or fictional, where the condition is what the content is about (e.g. how a TV show portrays a character's agoraphobia; a skit dramatising a mental health crisis)
- Offering or seeking coping strategies, support, or solidarity around a condition
- Community membership or identity framed around a condition, including psych/ND-coded communities and memes or humour centred on a condition ("my ADHD be like", BPD or autism community content)
- Caretaking or a close relationship tied to someone else's named or self-ascribed condition (a parent, sibling, partner, or caregiver discussing life with someone who has autism, ADHD, intellectual disability, depression, BPD, etc.) — e.g. "autism mom" or "special needs sibling" content
- Trauma or grief that names a diagnosable condition (PTSD, complex PTSD, Acute Stress Disorder, Prolonged Grief Disorder) or clearly describes its symptom pattern (flashbacks, hypervigilance, avoidance; a persistent, functionally impairing inability to move past the loss). No label is needed here, since people with this picture rarely use the clinical term; time since the event is not itself diagnostic

Label FALSE if the psych/ND signal is spurious:
- The only psych/ND signal is in suggested_words
- A single psych/ND hashtag among hobby, lifestyle, or entertainment hashtags, with nothing in the video engaging with it — a personality or visibility tag, not a content descriptor. If the condition is the main or sole hashtag and the description centres on it, label TRUE
- A clinical term used as a joke, figure of speech, or for an ordinary feeling ("I have PTSD from this", "that's so OCD", "this game gives me anxiety") — these pass the screen but aren't engagement with a condition
- Terms only in song lyrics, titles, or trend names (♪/♫, "(singing)", "(music)" in the transcript), with the creator not speaking about their own experience outside them
- The condition is named but never meaningfully engaged with at any point in the video — nothing is said about it beyond the name (PTSD listed once among hardships in a rant about online comments; therapy mentioned once in a sketch about something else; ADHD as a one-word excuse)
- Therapy, psychiatry, or mental health services as a topic with no condition or anyone's own mental health at stake (a skit about dating someone who has a therapist; psychiatry training shortages)
- Physical health, chronic illness, or disability content (sickle cell, PCOS, hypermobility, EDS, chronic pain, food allergies, wheelchair use, cancer, chemotherapy, cosmetic surgery, etc.) unless a co-occurring psych/ND condition is named or clearly described — "psychological impact" or "living with" a physical condition is not enough
- Wellness, self-care, or relaxation content using psych/ND-adjacent language without clinical or lived-experience framing ("ocean therapy", "retail therapy", "good for my mental health")
- Trauma or grief only as backstory, cause, or identity marker, without a named diagnosis or described symptom pattern (e.g. childhood trauma mentioned alongside #therapy) — this can pass the screen, but doesn't meet this stage
- Burnout or workplace/chronic stress without a co-occurring condition named or self-ascribed — burnout is an occupational phenomenon in ICD-11, not a diagnosis, and unlike trauma or grief has no symptom pattern to match instead
- Routine emotional experiences (unrequited love, heartbreak, relationship drama, career frustration, social conflict, general stress) not tied to a condition
- Colloquial "narcissism" or "toxic" behaviour in relationships without clinical framing of a personality disorder

Ads and other commercial content are judged like any other video.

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
