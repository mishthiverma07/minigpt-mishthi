| Tokenizer | Vocab | bytes/token | tokens for 200664 B | encode time (s) | round-trip ok? |
|---|---|---|---|---|---|
| char (TinyStories) | 77 | 1.00 | 200663 | 0.02 | False |
| BPE-4k (yours) | 4096 | 4.45 | 45113 | 0.60 | True |
| BPE-8k (yours) | 8192 | 4.81 | 41749 | 0.60 | True |
| tiktoken gpt2 | 50257 | 3.96 | 50623 | 0.03 | True |

| Language | #sent | UTF-8 bytes | BPE-4k (yours) bytes/token | BPE-8k (yours) bytes/token | tiktoken gpt2 bytes/token |
|---|---|---|---|---|---|
| Hindi | 7 | 466 | 1.00 | 1.00 | 1.66 |
| Tamil | 6 | 536 | 1.00 | 1.00 | 1.00 |
| Bengali | 7 | 406 | 1.00 | 1.00 | 1.38 |