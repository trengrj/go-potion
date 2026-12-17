package potion

import "unicode/utf8"

// addedToken is one entry of tokenizer.json's added_tokens section: a token
// that is cut out of the raw text as a whole, before the normalizer and
// pre-tokenizer see it. blink-multilingual-64M uses these for 30k Chinese
// and Japanese words that BertNormalizer would otherwise split into single
// characters; the other models only list their special tokens here.
type addedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
}

// addedVocab finds added tokens in raw text. HuggingFace matches them with a
// leftmost-longest Aho-Corasick automaton; scanning left to right and taking
// the longest token at the first position where any starts is equivalent.
type addedVocab struct {
	// short indexes the tokens of up to pieceKeyBytes bytes (all but a
	// handful), long the rest.
	short pieceTable
	long  map[string]int
	// start flags the bytes some token begins with, so positions where
	// none can start cost one table load.
	start  [256]bool
	maxLen int // longest token, in bytes
}

// newAddedVocab indexes the added tokens that are matched verbatim against
// the raw text, returning nil when there are none. Tokens that set
// normalized, single_word, lstrip or rstrip follow different matching rules
// and are left out — among the supported models only the [PAD] token of the
// potion-code models does — so they tokenize like ordinary text.
func newAddedVocab(tokens []addedToken) *addedVocab {
	a := &addedVocab{long: make(map[string]int)}
	short := make(map[string]int)
	for _, tok := range tokens {
		if tok.Content == "" || tok.Normalized || tok.SingleWord || tok.LStrip || tok.RStrip {
			continue
		}
		table := short
		if len(tok.Content) > pieceKeyBytes {
			table = a.long
		}
		if _, dup := table[tok.Content]; dup {
			continue
		}
		table[tok.Content] = tok.ID
		a.start[tok.Content[0]] = true
		a.maxLen = max(a.maxLen, len(tok.Content))
	}
	if a.maxLen == 0 {
		return nil
	}
	a.short = newPieceTable(short)
	return a
}

// match returns the ID and byte length of the longest added token starting
// at s[i], or n = 0 if there is none.
func (a *addedVocab) match(s string, i int) (id, n int) {
	lo, hi := loadKey(s, i), loadKey(s, i+8)
	for n = min(len(s)-i, a.maxLen); n > 0; n-- {
		// Tokens are valid UTF-8, so they can only end on a rune boundary
		if i+n < len(s) && !utf8.RuneStart(s[i+n]) {
			continue
		}
		if n <= pieceKeyBytes {
			l, h := pieceKey(lo, hi, n)
			if id = a.short.lookup(l, h, n); id >= 0 {
				return id, n
			}
		} else if id, ok := a.long[s[i:i+n]]; ok {
			return id, n
		}
	}
	return -1, 0
}
