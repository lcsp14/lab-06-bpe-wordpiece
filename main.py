import re
from collections import defaultdict
from transformers import AutoTokenizer


def get_stats(vocab):
    """
    Calcula a frequência de todos os pares adjacentes de símbolos
    presentes no vocabulário ponderando pela frequência de cada palavra.
    """
    pairs = defaultdict(int)

    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq

    return dict(pairs)


def merge_vocab(pair, v_in):
    """
    Une todas as ocorrências do par mais frequente no vocabulário.
    Exemplo: ('e', 's') -> 'es'
    """
    v_out = {}
    bigram = re.escape(" ".join(pair))
    pattern = re.compile(r"(?<!\S)" + bigram + r"(?!\S)")
    replacement = "".join(pair)

    for word, freq in v_in.items():
        new_word = pattern.sub(replacement, word)
        v_out[new_word] = freq

    return v_out


def print_vocab(vocab):
    for word, freq in vocab.items():
        print(f"  {word}: {freq}")


def run_bpe_training():
    print("=" * 70)
    print("TAREFA 1 E 2 - MOTOR BPE")
    print("=" * 70)

    vocab = {
        "l o w </w>": 5,
        "l o w e r </w>": 2,
        "n e w e s t </w>": 6,
        "w i d e s t </w>": 3
    }

    print("\nVocabulário inicial:")
    print_vocab(vocab)

    stats = get_stats(vocab)

    print("\nFrequências dos pares adjacentes:")
    for pair, freq in sorted(stats.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {pair}: {freq}")

    max_pair = max(stats, key=stats.get)
    print(f"\nValidação da Tarefa 1:")
    print(f"Par mais frequente: {max_pair} -> {stats[max_pair]}")

    print("\n" + "=" * 70)
    print("LOOP DE TREINAMENTO BPE (K=5)")
    print("=" * 70)

    num_merges = 5

    for i in range(1, num_merges + 1):
        stats = get_stats(vocab)

        if not stats:
            print("\nNão há mais pares para fundir.")
            break

        best_pair = max(stats, key=stats.get)
        vocab = merge_vocab(best_pair, vocab)

        print(f"\nIteração {i}")
        print(f"Par mais frequente fundido: {best_pair} -> {''.join(best_pair)}")
        print("Estado do vocab após a fusão:")
        print_vocab(vocab)

    print("\nTreinamento BPE finalizado.")
    return vocab


def run_wordpiece_demo():
    print("\n" + "=" * 70)
    print("TAREFA 3 - WORDPIECE COM HUGGING FACE")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

    sentence = "Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."
    tokens = tokenizer.tokenize(sentence)

    print(f"\nFrase de teste:\n{sentence}")
    print("\nTokens gerados pelo WordPiece:")
    print(tokens)


def main():
    run_bpe_training()
    run_wordpiece_demo()


if __name__ == "__main__":
    main()