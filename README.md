# Libras-Computer-Vision

Protótipo de visão computacional com webcam, MediaPipe e pós-processamento por LLM local para explorar tradução de sinais em texto.

## O que existe hoje
- Captura de webcam em tempo real
- Rastreamento de mãos com MediaPipe
- Pipeline básica com OpenCV
- Pós-processamento textual via modelo compatível com OpenAI / LM Studio

## Estado real do projeto
- O rastreamento visual existe
- A parte semântica de reconhecimento ainda é experimental
- O projeto hoje é um protótipo exploratório, não um sistema robusto de tradução de Libras

## Estrutura principal
- `src/main.py` — execução do loop principal
- `src/vision_tracker.py` — rastreamento de mãos e heurísticas
- `src/gemma_motor.py` — decodificação textual local

## Como rodar
```bash
pip install -r requirements.txt
python src/main.py
```

## O que esperar
- Janela com webcam
- Desenho de landmarks das mãos
- Geração experimental de sinais e frase associada

## Limitações atuais
- O classificador de sinais ainda não é robusto
- Parte da interpretação atual usa heurística e lógica experimental
- Deve ser apresentado como protótipo de pesquisa
