"""Word vocabulary for captioning: maps cleaned caption words to integer ids and back.

Captions arrive already cleaned by caption_cleaning (lowercase words separated by single spaces),
so tokenizing is a plain split on whitespace.
"""
from collections import Counter
import json
from pathlib import Path

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = (PAD, SOS, EOS, UNK)  # PAD first so its id is 0 and padded batches are zero-filled

# On the train split, min_freq=5 keeps 1,120 of 3,672 words yet covers 99.5% of train tokens;
# only 0.57% of validation tokens become <unk>.
DEFAULT_MIN_FREQ = 5


class Vocabulary:
    def __init__(self, words):
        """`words` are the regular (non-special) words, in id order."""
        self.itos = list(SPECIALS) + [w for w in words if w not in SPECIALS]
        self.stoi = {word: index for index, word in enumerate(self.itos)}

    @classmethod
    def build(cls, captions, min_freq=DEFAULT_MIN_FREQ):
        """Build from an iterable of caption strings; build it from the train split only."""
        counts = Counter(word for caption in captions for word in caption.split())
        kept = [w for w, n in counts.items() if n >= min_freq]
        kept.sort(key=lambda w: (-counts[w], w))  # most frequent first, ties alphabetical: deterministic
        return cls(kept)

    def __len__(self):
        return len(self.itos)

    @property
    def vocab_size(self):
        """Number of ids, specials included: the size of the decoder's embedding and output layers."""
        return len(self.itos)

    @property
    def pad_id(self):
        return self.stoi[PAD]

    @property
    def sos_id(self):
        return self.stoi[SOS]

    @property
    def eos_id(self):
        return self.stoi[EOS]

    @property
    def unk_id(self):
        return self.stoi[UNK]

    def encode(self, caption, max_words=None):
        """Caption string -> [<sos>, word ids..., <eos>]; unknown words become <unk>.

        With max_words, only the first max_words words are kept; <eos> is still appended.
        """
        words = caption.split()[:max_words]  # [:None] keeps everything
        ids = [self.stoi.get(word, self.unk_id) for word in words]
        return [self.sos_id] + ids + [self.eos_id]

    def decode(self, ids):
        """Ids -> caption string. Stops at the first <eos>; skips <pad> and <sos>."""
        words = []
        for index in ids:
            index = int(index)  # accepts tensors and numpy ints
            if index == self.eos_id:
                break
            if index in (self.pad_id, self.sos_id):
                continue
            words.append(self.itos[index])
        return " ".join(words)

    def save(self, path):
        Path(path).write_text(json.dumps({"itos": self.itos}, indent=1))

    @classmethod
    def load(cls, path):
        itos = json.loads(Path(path).read_text())["itos"]
        if tuple(itos[:len(SPECIALS)]) != SPECIALS:
            raise ValueError(f"{path} does not start with the special tokens {SPECIALS}")
        return cls(itos[len(SPECIALS):])
