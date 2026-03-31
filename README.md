# Laboratório 6 - P2: Construindo um Tokenizador BPE e Explorando o WordPiece

Este repositório apresenta a implementação do Laboratório 6 - P2, com foco em duas abordagens de tokenização por sub-palavras amplamente utilizadas em Processamento de Linguagem Natural: Byte Pair Encoding (BPE) e WordPiece.

Na primeira parte, foi desenvolvido o motor básico do algoritmo BPE, incluindo a contagem de pares adjacentes, a fusão do par mais frequente e a execução iterativa do treinamento por 5 rodadas. Na segunda parte, foi utilizada a biblioteca Transformers da Hugging Face para explorar o comportamento do tokenizador WordPiece do modelo bert-base-multilingual-cased.

---

## Objetivos

- Implementar a função get_stats(vocab) para contabilizar a frequência dos pares adjacentes
- Implementar a função merge_vocab(pair, v_in) para fundir o par mais frequente
- Executar o loop principal do BPE por 5 iterações
- Exibir no terminal o par fundido e o estado do vocab a cada iteração
- Utilizar o tokenizador WordPiece para segmentar uma frase
- Explicar o significado dos tokens com prefixo ##

---

## Estrutura do Projeto

lab-06-bpe-wordpiece/
├── main.py
├── requirements.txt
└── README.md

---

## Requisitos

Python 3.x

Instalação das dependências:

pip install -r requirements.txt

---

## Execução

Para executar o projeto:

python main.py

O script realiza:

1. Contagem das frequências dos pares adjacentes
2. Treinamento do BPE com 5 iterações
3. Tokenização da frase com WordPiece

---

## Vocabulário Inicial

O vocabulário utilizado foi:

vocab = {
    "l o w </w>": 5,
    "l o w e r </w>": 2,
    "n e w e s t </w>": 6,
    "w i d e s t </w>": 3
}

---

## Validação

O par ('e', 's') deve possuir frequência 9, pois aparece 6 vezes em "newest" e 3 vezes em "widest".

Após as iterações do BPE, é possível observar a formação de tokens mais significativos, como o sufixo est</w>.

---

## Frase de Teste

Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar.

---

## WordPiece e o significado de ##

No WordPiece, tokens iniciados com ## indicam que aquela sub-palavra não começa uma nova palavra, mas sim continua a anterior.

Isso permite que o modelo lide com palavras desconhecidas, quebrando-as em partes menores já presentes no vocabulário, evitando falhas por termos fora do vocabulário.

---

## Saída Esperada

Durante a execução, o programa imprime:

- Frequência dos pares adjacentes
- Par mais frequente em cada iteração
- Vocab atualizado após cada merge
- Tokens gerados pelo WordPiece

---

## Versionamento

Versão final marcada com a tag:

v1.0

---

## Uso de IA

Foi utilizada assistência de IA como apoio na organização e revisão da implementação, especialmente na construção da função de substituição com expressões regulares. Todo o conteúdo foi revisado e validado antes da entrega.

---

## Autor

Lucas César
