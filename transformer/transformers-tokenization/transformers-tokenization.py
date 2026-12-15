class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.id_pad_token = 0
        self.id_unk_token = 1
        self.id_bos_token = 2
        self.id_eos_token = 3

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        self.word_to_id[self.pad_token] = 0
        self.word_to_id[self.unk_token] = 1
        self.word_to_id[self.bos_token] = 2
        self.word_to_id[self.eos_token] = 3
        
        unique_texts = sorted({word for text in texts for word in text.strip().split()})
        print(f"Unique texts: {unique_texts}")  # Debugging line to check the unique texts
        for i, text in enumerate(unique_texts):
            self.word_to_id[text] = i + 4
        
        self.word_to_id = dict(sorted(self.word_to_id.items(), key=lambda item: item[1]))
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}
        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        return [self.word_to_id.get(word.lower(), self.word_to_id[self.unk_token]) for word in text.split()]

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        decoded_words = [self.id_to_word.get(id, self.id_to_word[self.id_unk_token]) for id in ids]
        print(f"Decoded words: {decoded_words}")  # Debugging line to check the decoded words
        return " ".join(decoded_words)
