"""Second typographic mask pass: quote conventions that train never breaks, audited on train.csv at run time.

The published pass (spaced em dash, curly quotes, em dash) stays as it is in the last cell. Prompt-grouped
audit of the 2,699 train passages, 20 x 5 folds, mining zero cells on four fifths of the prompts and counting
violations on the held-out fifth: the cells below are never violated out of fold.

    marker                 train texts   banned models (train count)
    straight ' or "            867       gpt-5.6-sol 0/150
    straight "                 109       gpt-5.6-luna 0, gpt-5.6-terra 0, gpt-6-astra 0   (OpenAI family 2/750)
    curly “ ”                   93       gemini-3.1-pro 0, gemini-3.6-flash 0, gemini-3.7-flash 0   (3.8-flash 3/150)

gpt-5.6-luna is left out of the apostrophe cell on purpose (1 ASCII apostrophe in 150): in a replay of this cell
on train with stand-in readers it moved 53 answers for 1 fix and 5 losses. It has no ASCII double quote at all, so it
stays in the double-quote cell; without it there, passages called astra slid to luna instead of gpt-5.5.

The GPT-5.6 line typesets its own quotes (’ “ ”) and almost never emits ASCII quotes; Gemini 3.1-3.7 quote with
ASCII " when they quote at all. A fix masks these and the published classes together, so it never moves a
passage into a published violation, and the pass is dropped if it would move more than 2 % of the answers.
"""
import numpy as np

SPACED_ALLOWED = ('claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash')
CURLY = ('’', '‘', '“', '”')

MARKERS = {
    'straight_quote': lambda t: ("'" in t) or ('"' in t),
    'straight_dq': lambda t: '"' in t,
    'curly_dq': lambda t: ('“' in t) or ('”' in t),
}
NEW_MASKS = (
    ('straight_quote', ('gpt-5.6-sol',)),
    ('straight_dq', ('gpt-5.6-luna', 'gpt-5.6-terra', 'gpt-6-astra')),
    ('curly_dq', ('gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash')),
)


def published_ban(text, labels):
    """The three published masks, exactly as the last cell applies them."""
    labels = list(labels)
    ban = np.zeros(len(labels), dtype=bool)
    if ' — ' in text:
        ban |= np.array([l not in SPACED_ALLOWED for l in labels])
    if any(c in text for c in CURLY):
        ban |= np.array([l.startswith('claude-') or l.startswith('glm-') for l in labels])
    if '—' in text:
        ban |= np.array([l.startswith('gemini-') for l in labels])
    return ban


def audit(train_texts, train_y, labels, min_hits=50, log=print):
    """Re-check every new mask on train; a mask is switched off if any banned model shows the marker even once,
    or if the marker is too rare for a zero to mean anything."""
    labels = list(labels)
    train_texts = ['' if not isinstance(t, str) else t for t in train_texts]
    train_y = np.asarray(train_y).astype(str)
    active = []
    for marker, banned in NEW_MASKS:
        hit = np.fromiter((MARKERS[marker](t) for t in train_texts), dtype=bool, count=len(train_texts))
        per = {b: int((hit & (train_y == b)).sum()) for b in banned}
        ok = all(b in labels for b in banned) and int(hit.sum()) >= min_hits and not any(per.values())
        log(f'quote mask {marker:15s} train texts {int(hit.sum()):4d} banned-model hits {per} -> {"ON" if ok else "OFF"}')
        if ok:
            active.append((marker, np.isin(np.asarray(labels), banned)))
    return active


def apply(texts, preds, probs, labels, active, cap_frac=0.02, log=print):
    """Move each answer whose model a new mask bans to the best allowed model under `probs`."""
    labels = list(labels)
    preds = np.asarray(preds, dtype=object).copy()
    probs = np.asarray(probs, dtype=np.float64).copy()
    assert probs.shape == (len(texts), len(labels)) and len(preds) == len(texts)
    moves = {}
    for i, t in enumerate(texts):
        t = t if isinstance(t, str) else ''
        ban_new = np.zeros(len(labels), dtype=bool)
        for marker, banned in active:
            if MARKERS[marker](t):
                ban_new |= banned
        if not ban_new[labels.index(preds[i])]:
            continue
        m = probs[i].copy()
        m[ban_new | published_ban(t, labels)] = 0.0
        if not np.isfinite(m).all() or m.sum() <= 0:
            continue
        probs[i] = m / m.sum()
        key = f'{preds[i]} -> {labels[int(probs[i].argmax())]}'
        preds[i] = labels[int(probs[i].argmax())]
        moves[key] = moves.get(key, 0) + 1
    moved = sum(moves.values())
    if moved > max(20, int(cap_frac * len(texts))):
        # The train audit predicts a handful of moves; this many means a broken input. The caller keeps its answers.
        log(f'quote masks would move {moved} answers (> {cap_frac:.0%}): left out')
        return None, None, 0, moves
    log(f'quote masks moved {moved} answers', dict(sorted(moves.items(), key=lambda kv: -kv[1])))
    return preds, probs, moved, moves
