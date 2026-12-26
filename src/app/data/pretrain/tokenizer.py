"""
    Tokenizer
"""

from tokenizers import Tokenizer
from tokenizers import pre_tokenizers as pre_tok
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from tqdm import tqdm
from datasets import load_dataset


ds = load_dataset(
    "epfml/FineWeb2-HQ", "rus_Cyrl",
    split="train", streaming=True, columns=["text"]
)

def batch_iterator():
    pass

tokenizer = Tokenizer(BPE())

trainer = BpeTrainer(
    vocab_size=12,
    special_tokens=["<unk>", "<pad>", "<eos>"],
    min_frequency=2,
    initial_alphabet=pre_tok.ByteLevel.alphabet()
)

tokenizer.pre_tokenizer = pre_tok.ByteLevel()
tokenizer.decode = ByteLevel()

tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

tokenizer.save()
