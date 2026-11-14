"""MMS zero-shot style decoding (Zhao et al., 2024, Sec. 2.2) applied to TEXT:
lexicon of <native word, uroman> pairs + n-gram LM + flashlight lexicon beam search.
The uroman text is turned into 'pseudo-emissions' (one frame per character, blank frames in between),
so the authors' CTC lexicon decoder can be run without any audio."""
import math, collections
import numpy as np
from flashlight.lib.text.decoder import (CriterionType, LexiconDecoder, LexiconDecoderOptions, SmearingMode,
                                         Trie, LM, LMState, ZeroLM)
from flashlight.lib.text.dictionary import Dictionary, create_word_dict

BLANK, SIL = "<b>", "\u2581"          # word boundary: a symbol that never occurs in uroman text

class NgramLM(LM):
    """Interpolated Kneser-Ney word n-gram LM (order 1 or 3) as a flashlight LM; scores are natural-log probs."""
    def __init__(self, sentences, word_dict, order=3, d=0.75):
        LM.__init__(self)
        self.order, self.d, self.wd = order, d, word_dict
        self.uni = collections.Counter(); self.big = collections.Counter(); self.tri = collections.Counter()
        cont = collections.Counter(); ctx2 = collections.Counter(); ctx1 = collections.Counter()
        fol2 = collections.defaultdict(set); fol1 = collections.defaultdict(set); prec = collections.defaultdict(set)
        for s in sentences:
            w = ["<s>", "<s>"] + s + ["</s>"]
            for i in range(2, len(w)):
                self.uni[w[i]] += 1
                self.big[(w[i-1], w[i])] += 1; ctx1[w[i-1]] += 1; fol1[w[i-1]].add(w[i]); prec[w[i]].add(w[i-1])
                self.tri[(w[i-2], w[i-1], w[i])] += 1; ctx2[(w[i-2], w[i-1])] += 1; fol2[(w[i-2], w[i-1])].add(w[i])
        self.N = sum(self.uni.values()); self.V = len(self.uni) + 1
        self.cont = {w: len(p) for w, p in prec.items()}; self.ncont = sum(self.cont.values())
        self.ctx1, self.ctx2 = ctx1, ctx2
        self.nf1 = {k: len(v) for k, v in fol1.items()}; self.nf2 = {k: len(v) for k, v in fol2.items()}
        self.idx2word = {}
        self.cache = {}
        self.hist = {}
    def p_uni(self, w):
        if self.order == 1:
            return (self.uni.get(w, 0) + 0.1) / (self.N + 0.1 * self.V)          # unigram, add-0.1
        return (self.cont.get(w, 0) + 0.1) / (self.ncont + 0.1 * self.V)        # KN continuation probability
    def p_bi(self, h1, w):
        c = self.ctx1.get(h1, 0)
        if not c: return self.p_uni(w)
        return max(self.big.get((h1, w), 0) - self.d, 0) / c + self.d * self.nf1[h1] / c * self.p_uni(w)
    def p_tri(self, h2, h1, w):
        c = self.ctx2.get((h2, h1), 0)
        if not c: return self.p_bi(h1, w)
        return max(self.tri.get((h2, h1, w), 0) - self.d, 0) / c + self.d * self.nf2[(h2, h1)] / c * self.p_bi(h1, w)
    def logp(self, hist, w):
        key = (hist, w)
        if key not in self.cache:
            p = self.p_uni(w) if self.order == 1 else self.p_tri(hist[0], hist[1], w)
            self.cache[key] = math.log(p)
        return self.cache[key]
    # --- flashlight LM interface ---
    def start(self, start_with_nothing):
        # called once per decoded sentence: forget the previous sentence's states (otherwise memory keeps growing)
        st = LMState(); self.hist = {st: ("<s>", "<s>")}
        if len(self.cache) > 2_000_000: self.cache.clear()
        return st
    def score(self, state, token_index):
        out = state.child(token_index)
        h = self.hist[state]; w = self.idx2word[token_index]
        if out not in self.hist: self.hist[out] = (h[1], w)
        return out, self.logp(h, w) - 1e-9 * token_index      # tiny fixed tie-breaker: reproducible results
    def finish(self, state):
        out = state.child(-1)
        if out not in self.hist: self.hist[out] = self.hist[state]
        return out, self.logp(self.hist[state], "</s>")

class TieBreakLM(LM):
    """'lexicon only' decoding (no LM, as the paper's unweighted lexicon); a negligible fixed score per word index
    only makes the choice between words with identical uroman spellings reproducible"""
    def start(self, start_with_nothing): return LMState()
    def score(self, state, token_index): return state.child(token_index), -1e-6 * token_index
    def finish(self, state): return state.child(-1), 0.0

class Converter:
    def __init__(self, lexicon, sentences, lm_order=3, beam=500, lm_weight=1.0, word_score=0.0, eps=0.05, gap=2):
        """lexicon: dict native_word -> set of uroman spellings; sentences: native-script training sentences (lists of words)"""
        chars = sorted({ch for sp in lexicon.values() for u in sp for ch in u} - {BLANK, SIL})
        self.tokens = [BLANK, SIL] + chars
        self.tok = Dictionary(self.tokens)
        self.tid = {t: i for i, t in enumerate(self.tokens)}
        self.words = sorted(lexicon)
        self.wd = create_word_dict({**{w: [] for w in self.words}, "<unk>": []})
        self.lm = TieBreakLM() if lm_order == 0 else NgramLM(sentences, self.wd, order=lm_order)
        if lm_order: self.lm.idx2word = {self.wd.get_index(w): w for w in self.words}
        self.trie = Trie(len(self.tokens), self.tid[SIL])
        st = self.lm.start(False)
        # flashlight stores at most 6 words per spelling (trie node): keep the 6 most frequent words of each spelling
        freq = collections.Counter(w for snt in sentences for w in snt)
        used = collections.Counter()
        for w in sorted(self.words, key=lambda x: (-freq[x], x)):
            wi = self.wd.get_index(w)
            _, s = self.lm.score(st, wi)
            for u in sorted(lexicon[w]):
                if used[u] >= 6: continue
                used[u] += 1
                self.trie.insert([self.tid[c] for c in u] + [self.tid[SIL]], wi, s)
        self.dropped = sum(1 for w in self.words for u in lexicon[w]) - sum(used.values())
        self.trie.smear(SmearingMode.MAX)
        self.opts = LexiconDecoderOptions(beam_size=beam, beam_size_token=len(self.tokens), beam_threshold=25.0,
                                          lm_weight=lm_weight, word_score=word_score, unk_score=float("-inf"),
                                          sil_score=0.0, log_add=False, criterion_type=CriterionType.CTC)
        self.eps, self.gap, self.unk = eps, gap, self.wd.get_index("<unk>")
    def emissions(self, text):
        """one frame per uroman character (incl. word boundaries), `gap` blank frames around each, so that the decoder
        can also insert characters (at cost eps) where the input spelling misses some"""
        N = len(self.tokens); lo = math.log(self.eps / (N - 1)); hi = math.log(1 - self.eps)
        seq = []
        for w in text.lower().split():
            for ch in w:
                if ch in self.tid: seq.append(self.tid[ch])
            seq.append(self.tid[SIL])
        frames = [];
        for t in seq: frames += [self.tid[BLANK]] * self.gap + [t]
        frames += [self.tid[BLANK]] * self.gap
        em = np.full((len(frames), N), lo, dtype=np.float32)
        for i, t in enumerate(frames): em[i, t] = hi
        return em
    def sentence(self, text):
        if not text.strip(): return ""
        em = self.emissions(text)
        dec = LexiconDecoder(self.opts, self.trie, self.lm, self.tid[SIL], self.tid[BLANK], self.unk, [], False)
        res = dec.decode(em.ctypes.data, em.shape[0], em.shape[1])
        if not res: return ""
        return " ".join(self.wd.get_entry(i) for i in res[0].words if i >= 0)
