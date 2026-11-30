# Sistema Preditivo de Realocação de Atividades para Organização Autônoma de Eventos Científicos

> **Disciplina:** CCF726 - Engenharia de Aprendizado de Máquina  
> **Instituição:** Universidade Federal de Viçosa (UFV) – Campus Florestal  
> **Professor:** Fabrício A. Silva  
> **Autor:** Matheus Nascimento Peixoto

📄 O artigo final está em [`VersaoFinalArtigo/`](VersaoFinalArtigo/), e a especificação do trabalho, em
[`Projeto-CCF726-2026-02.pdf`](Projeto-CCF726-2026-02.pdf).

---

## 📌 Visão Geral do Problema

A gestão em tempo real de grandes eventos científicos e conferências acadêmicas (ex: CSBC, simpósios e semanas acadêmicas) é sujeita a imprevistos dinâmicos constantes, como atrasos de palestrantes, choque de capacidade física em salas e cancelamentos de sessões.

Embora ecossistemas baseados em sistemas multi-agentes e interfaces conversacionais identifiquem a necessidade de remanejar a agenda, a escolha de um novo horário e espaço físico demanda inteligência analítica. Uma alocação inadequada gera saturação em salas, esvaziamento de sessões e sobreposição temática.

Este projeto desenvolve um **motor de recomendação e predição orientado a dados tabulares**. O modelo recebe um conflito de cronograma e prevê o score de viabilidade de diferentes hipóteses de realocação (sala e faixa de horário). Ele serve como núcleo analítico de decisão para agentes autônomos: em vez de usar o primeiro horário livre, o agente escolhe a opção com maior viabilidade prevista.

---

## 🚀 Metodologia e Pipeline

1. **Coleta de Dados (*Data Collection*):**
   - Web scraping das páginas públicas de programação do SBRC 2025 e do IHC 2024 (`requests` + `BeautifulSoup`).
   - Base curada com **42 sessões reais** de 6 eventos acadêmicos:
     CSBC/WIT 2025, XII SECOM UFV Florestal, Manna Quantum Festival,
     Semana Acadêmica EEL-USP, XI Mostra Bioeconomia e Fórum CPAs UFPB.
   - Fusão em uma base de **172 sessões** (22 grades evento × dia). Nas sessões raspadas, capacidade
     e público são valores padrão. A extração inclui pelo menos 18 atividades de apoio (como
     *coffee break*), e alguns nomes de sala são, na verdade, nomes de trilhas ou atividades.
   - Persistência em nuvem via **Amazon S3** (AWS Academy Learner Lab).

2. **Geração de Incidentes e Engenharia de Atributos:**
   - Unidade de análise: **incidente de realocação**. Sobre uma grade real, uma sessão sofre um
     imprevisto (atraso, choque de sala ou saturação) e recebe **20 opções candidatas**
     (sala, horário) realmente livres naquela grade.
   - **2.500 incidentes × 20 candidatos = 50.000 instâncias.**
   - O alvo `score_viabilidade` [0–100] vem de um **simulador de impacto com variáveis latentes**
     que o modelo não observa (comparecimento real, afinidade de público entre trilhas,
     sensibilidade ao deslocamento, atratividade do horário) + ruído. Assim, o alvo não é uma
     função determinística das features.
   - Limiar de classificação: score ≥ 60 → **alocação viável**; < 60 → **conflito crítico**.

3. **Análise Exploratória (EDA):** correlação de Spearman, distribuições do alvo e da ocupação,
   relação ocupação × sobreposição × score e score por tipo de imprevisto.

4. **Modelagem Supervisionada e Persistência:**
   - **Random Forest** e **XGBoost** (regressão do score).
   - Split 80/20 **agrupado por incidente** e `RandomizedSearchCV` com `GroupKFold(5)`.
   - Modelo final escolhido pelo RMSE da validação cruzada (o teste não entra na escolha) e
     persistido via `joblib`, junto com hiperparâmetros, limiar e versões das bibliotecas.

5. **Validação vs. Baselines:**
   - **Avaliação por candidato:** RMSE, MAE, R² e, pelo limiar, Acurácia, Precisão, Recall,
     F1 e Matriz de Confusão.
   - **Avaliação da decisão por incidente:** cada estratégia escolhe uma opção, e mede-se o score
     realizado dessa escolha. Estratégias comparadas:
     - **Perturbação Mínima** — baseline da literatura, adaptada do *Minimal Perturbation
       Problem* (Müller, Rudová & Barták, 2005): respeita a restrição forte de capacidade e
       escolhe a opção mais próxima da alocação original (menor deslocamento; prefere a mesma sala);
     - **Baseline Gulosa** (primeiro horário livre em ordem cronológica);
     - Aleatória;
     - Menor sala que cabe;
     - Modelo de ML;
     - Oráculo (teto teórico).
   - Teste de Wilcoxon pareado e IC 95% por bootstrap.

6. **Implantação (produção):** o modelo persistido é servido por uma API REST (FastAPI) e por
   uma CLI. Os atributos são calculados pela **mesma função** usada no treino, o que evita
   divergência entre treino e produção (*training/serving skew*). Isso é verificado por teste
   automatizado.

---

## 📈 Principais Resultados (conjunto de teste)

O modelo final é escolhido **só pelo RMSE da validação cruzada** (GroupKFold no treino). O
conjunto de teste não participa de nenhuma escolha. O XGBoost foi o selecionado e é o modelo
persistido e servido pela API.

| Modelo | RMSE-CV (treino) | RMSE | MAE | R² | F1 (conflito crítico) |
|---|---|---|---|---|---|
| Média (Dummy) | — | 26,27 | 19,73 | −0,01 | 0,000 |
| Regras manuais (v1) | — | 21,69 | 15,98 | 0,31 | 0,713 |
| Perturbação Mínima (restrição de capacidade) | — | — | — | — | 0,559 |
| Random Forest | 11,33 | 11,40 | 8,18 | 0,81 | 0,813 |
| **XGBoost (selecionado)** | **11,20** | 11,41 | 8,23 | 0,81 | 0,813 |

| Estratégia (500 incidentes) | Score médio da escolha | % com conflito crítico |
|---|---|---|
| Aleatória | 66,9 | 29,2% |
| Baseline Gulosa | 67,7 | 31,4% |
| Menor sala que cabe | 77,9 | 16,0% |
| Perturbação Mínima (Müller et al., 2005) | 84,0 | 7,8% |
| Random Forest | 91,4 | 0,0% |
| **XGBoost (selecionado)** | **91,3** | **0,2%** |
| Oráculo (teto) | 94,2 | 0,0% |

Ganho do XGBoost por incidente (Wilcoxon p < 0,001 nos dois casos):
- sobre a **Perturbação Mínima** (baseline da literatura): **+7,3 pontos** (IC 95% [+6,0; +8,7]);
- sobre a **Baseline Gulosa**: **+23,6 pontos** (IC 95% [+21,1; +26,2]).

> Referência da baseline: T. Müller, H. Rudová, R. Barták. *Minimal Perturbation Problem in Course
> Timetabling*. PATAT 2004, LNCS 3616, pp. 126–146. Springer, 2005. DOI: 10.1007/11593577_8.

### Robustez e generalização (`python -m src.analysis.robustez`)

Os hiperparâmetros ficam fixos nos do tuning principal; não há novo tuning em cada cenário.

- **Eventos deixados de fora (leave-one-event-out):** o modelo é treinado sem um evento e testado
  nele (os hiperparâmetros, porém, foram ajustados com incidentes de todos os eventos). O XGBoost
  supera, em média, a Perturbação Mínima nos **8 de 8** eventos, por +1,5 a +9,1 pontos, com R²
  entre 0,62 (SBRC) e 0,84 (Manna). Figura: `rob_01_loeo.png`.
- **5 sementes** (dataset, split e modelo regenerados): R² = 0,801 ± 0,006, F1 = 0,800 ± 0,006 e
  ganho sobre a Perturbação Mínima de **+5,9 ± 1,0** pontos. A semente 42 (+7,3) fica no topo
  da faixa, por isso o artigo também apresenta a média das 5 sementes.
- **Ruído do simulador** (σ = 0, 4, 8, 12): o R² cai de 0,83 para 0,70, mas o ganho na decisão
  sobre a Perturbação Mínima fica estável (+7,1 a +7,4). Mesmo sem esse ruído (σ = 0), o R² é de
  0,83. A parte não explicada pode vir das variáveis latentes, de outra variação aleatória do
  simulador e de limitações do modelo; o experimento não separa essas causas.
  Figura: `rob_02_ruido.png`.
- **Limiar de viabilidade** (50, 60, 70): F1 do XGBoost entre 0,79 e 0,82, contra 0,50 a 0,62 da
  Perturbação Mínima.

### Latência em produção (`python -m src.analysis.latencia`)

| Ambiente (100 requisições, 63 opções avaliadas) | p50 | p95 | Tempo no servidor (p50) |
|---|---|---|---|
| Em processo (sem HTTP) | 11,7 ms | 24,3 ms | — |
| API local (FastAPI) | 31,4 ms | 38,9 ms | 12,9 ms |
| AWS EC2 t3.small (cliente no Brasil, us-east-1) | 286,9 ms | 310,1 ms | 17,0 ms |

Na AWS, a requisição leva cerca de 17 ms no servidor; o restante inclui principalmente a comunicação
pela rede. São medições sequenciais, sem teste de carga.

---

## 📂 Estrutura do Repositório

```text
Projeto-CCF726/
├── data/
│   ├── raw/
│   │   └── eventos_base_reais.json        <- Base com 172 sessões (versionado)
│   └── processed/
│       └── eventos_processados.csv        <- 50.000 candidatos com features e alvo (não versionado)
├── docs/
│   ├── figures/                           <- Figuras da EDA e dos resultados (300 DPI)
│   ├── resultados_experimentos.csv        <- Métricas por candidato
│   ├── resultados_decisao.csv             <- Métricas de decisão por incidente
│   ├── resultados_latencia.csv            <- Medições de latência
│   ├── robustez_*.csv                     <- Eventos de fora, sementes, ruído e limiar
│   ├── melhores_hiperparametros.json      <- Hiperparâmetros escolhidos no tuning
│   └── estatisticas_descritivas.csv
├── models/                                <- best_relocation_model.joblib (não versionado)
├── src/
│   ├── config.py                          <- Caminhos, seed (42), features e limiar
│   ├── crawler/event_crawler.py           <- Scraping (requests + BS4) + base curada
│   ├── simulation/incident_generator.py   <- Incidentes + simulador do score (variáveis latentes)
│   ├── preprocessing/
│   │   ├── feature_engineering.py         <- Gera o dataset processado
│   │   └── eda_visualizations.py          <- Figuras exploratórias
│   ├── baseline/greedy_baseline.py        <- Perturbação Mínima, Gulosa e estratégias de referência
│   ├── models/train_evaluate.py           <- Tuning, avaliação, figuras e persistência
│   ├── inference/
│   │   ├── recommender.py                 <- Carrega o modelo e ranqueia as opções de um imprevisto
│   │   ├── recommend.py                   <- CLI de recomendação
│   │   └── demo.py                        <- Demonstração com cenários prontos
│   ├── api/app.py                         <- API REST (FastAPI): /saude, /modelo, /recomendar
│   ├── deploy/aws_deploy.py               <- Implantação na AWS (ECR + EC2)
│   ├── analysis/
│   │   ├── v1_vs_v2.py                    <- Comparação do alvo v1 (degenerado) × v2
│   │   ├── robustez.py                    <- Leave-one-event-out, sementes, ruído e limiar
│   │   └── latencia.py                    <- Latência da recomendação (processo, API local, AWS)
│   ├── legacy/feature_engineering_v1.py   <- Código v1 arquivado (apenas registro)
│   └── utils/
│       ├── s3_client.py                   <- Cliente AWS S3 (credenciais temporárias)
│       └── plot_style.py                  <- Estilo padrão dos gráficos
├── tests/test_inferencia.py               <- Consistência treino/produção e contrato da API
├── exemplos/
│   ├── requisicao_saturacao.json          <- Corpo de exemplo para POST /recomendar
│   └── cenarios/                          <- Cenários prontos da demonstração
├── demo.bat                               <- Atalho da demonstração (Windows)
├── VersaoFinalArtigo/                     <- Versão final do artigo
├── Projeto-CCF726-2026-02.pdf             <- Especificação do trabalho
├── Dockerfile                             <- Imagem da API
├── requirements.txt                       <- Dependências do projeto
├── requirements-api.txt                   <- Dependências da API, com versões fixas
├── .env                                   <- Credenciais AWS (não versionado)
└── README.md
```

---

## ⚙️ Como Executar

### Pré-requisitos

O projeto foi testado com Python 3.13.

```bash
python -m venv venv
.\venv\Scripts\activate          # Windows CMD  (PowerShell: .\venv\Scripts\Activate.ps1)
source venv/bin/activate         # Linux/macOS
pip install -r requirements.txt
```

> **PowerShell:** se o `Activate.ps1` for bloqueado pela política de execução do Windows, não é
> preciso ativar o venv: troque `python` por `.\venv\Scripts\python.exe` nos comandos. Sem isso,
> o `python` do sistema é usado e aparece `ModuleNotFoundError`.

### Variáveis de Ambiente (`.env`)

```env
S3_BUCKET_NAME=seu-bucket-s3
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_SESSION_TOKEN=...            # Obrigatório para AWS Academy Learner Lab
AWS_DEFAULT_REGION=us-east-1
```

As credenciais do Learner Lab expiram a cada ~4 h. Se estiverem expiradas, o upload ao S3 é
ignorado com um aviso e o pipeline local continua normalmente.

### Pipeline (a partir da raiz do repositório)

A base de sessões já está no repositório. Depois de clonar, os passos **2 e 4** bastam para gerar o
dataset e o modelo usados na demonstração, na API e nos testes. O passo 1 consulta os sites de novo e
substitui a base; se as páginas tiverem mudado, os resultados também podem mudar.

| Passo | Comando | Saída | Tempo |
|---|---|---|---|
| 1. Coleta (opcional) | `python -m src.crawler.event_crawler` | `data/raw/eventos_base_reais.json` | ~1 min |
| 2. Dataset | `python -m src.preprocessing.feature_engineering` | `data/processed/eventos_processados.csv` (+ upload S3) | ~10 s |
| 3. EDA | `python -m src.preprocessing.eda_visualizations` | `docs/figures/eda_*.png` | ~10 s |
| 4. Modelos e validação | `python -m src.models.train_evaluate` | `docs/resultados_*.csv`, `docs/figures/res_*.png`, `models/best_relocation_model.joblib` | ~9 min |
| 5. Comparação v1 × v2 (opcional) | `python -m src.analysis.v1_vs_v2` | `docs/figures/hist_00_alvo_v1_vs_v2.png` | ~10 s |
| 6. Robustez | `python -m src.analysis.robustez` | `docs/robustez_*.csv`, `docs/figures/rob_*.png` | ~3 min |
| 7. Latência | `python -m src.analysis.latencia` | `docs/resultados_latencia.csv` | ~10 s |

O experimento principal usa `random_state = 42`. As métricas dos modelos podem variar um pouco entre
execuções ou computadores, por exemplo, por causa do número de *threads* ou das versões das bibliotecas.

---

## 🛰️ Modelo em Produção

Pré-requisito: `models/best_relocation_model.joblib`, gerado pelo passo 4 do pipeline.

### Demonstração automática (Windows)

```powershell
.\demo.bat
```

Lê cenários prontos de `exemplos/cenarios/` (problema na sala, atraso e superlotação, montados
sobre grades reais do WIT/CSBC 2025; os imprevistos e as salas extras são hipotéticos). Para cada
um, mostra a grade do dia, a tabela de scores e a decisão. Não precisa ativar o venv.

| Comando | O que faz |
|---|---|
| `.\demo.bat 1` | Só o cenário 1 |
| `.\demo.bat caminho\meu_cenario.json` | Um arquivo próprio, no mesmo formato |
| `.\demo.bat 1 --completa` | Todas as opções na tabela |
| `.\demo.bat 1 --api http://<IP>` | Usa a API (local ou na AWS) em vez do modelo local |

Os scores da tela são **previstos** pelo modelo, então a escolha dele sempre tem o maior valor.
A comparação de desempenho usa o score **realizado** no simulador (`docs/resultados_decisao.csv`).

### CLI

```bash
# Sessão superlotada no WIT/CSBC 2025: o público subiu para 140, e há duas salas extras livres
python -m src.inference.recommend --evento "CSBC - WIT 2025" --data 2025-07-24 \
    --atividade "Sessão Técnica 06" --tipo saturacao --participantes 140 \
    --sala-extra "Anfiteatro Central=180" --sala-extra "Sala Seminários A=60"
```

A saída mostra o ranking das opções livres pelo score previsto, a recomendação final e a
posição das escolhas da Baseline Gulosa e da Perturbação Mínima nesse ranking.

### API REST

```bash
uvicorn src.api.app:app --port 8000
# Documentação interativa: http://localhost:8000/docs
curl -X POST localhost:8000/recomendar -H "Content-Type: application/json" \
     --data-binary @exemplos/requisicao_saturacao.json
```

| Rota | Descrição |
|---|---|
| `GET /saude` | Verificação de vida (modelo carregado?) |
| `GET /modelo` | Algoritmo, atributos, limiar, hiperparâmetros e versões das bibliotecas de treino |
| `POST /recomendar` | Recebe a grade do dia, a atividade afetada, o tipo de imprevisto (`atraso`, `choque_sala`, `saturacao`) e, opcionalmente, o público atualizado e salas extras. Devolve o ranking `top_k` |

Docker: `docker build -t realocacao-api .` e depois `docker run --rm -p 8000:8000 realocacao-api`.
A imagem instala só o `requirements-api.txt`, com as versões **fixas** usadas no treino, porque
um `.joblib` pode quebrar quando a versão do scikit-learn muda. Ela roda sem root e tem
*healthcheck* em `/saude`. O `.env` fica fora da imagem por causa do `.dockerignore`.

### Implantação na AWS (ECR + EC2)

```text
docker build (local) ──push──▶ Amazon ECR "realocacao-api"
                                   │ pull a cada boot
EC2 t3.small (Amazon Linux 2023, LabInstanceProfile, Elastic IP)
  └─ serviço systemd → contêiner na porta 80 → http://<IP>/docs
```

O script [`src/deploy/aws_deploy.py`](src/deploy/aws_deploy.py) usa `boto3` e as credenciais do
`.env`. Ele não precisa de SSH nem de chave PEM, porque a instância se configura sozinha pelo
*user-data*.

| Comando | O que faz |
|---|---|
| `python -m src.deploy.aws_deploy imagem` | Build da imagem e push para o ECR |
| `python -m src.deploy.aws_deploy instancia` | Cria a EC2 (ou religa a existente) e espera a API responder |
| `python -m src.deploy.aws_deploy atualizar` | Reinicia a EC2 para baixar a imagem nova do ECR |
| `python -m src.deploy.aws_deploy status` | Estado da instância e verificação da API |
| `python -m src.deploy.aws_deploy destruir` | Apaga EC2, Elastic IP, security group e repositório ECR |

No AWS Academy a EC2 é **parada** quando a sessão do Learner Lab termina. Ao reabrir o lab ela
volta, e o serviço sobe a API sozinho em cerca de 15 s. O Elastic IP mantém o endereço fixo.

### Testes

```bash
python -m pytest -q
```

Os testes conferem que os atributos calculados na inferência são idênticos aos do dataset de
treino e validam as rotas e as entradas inválidas da API.

---

## 📊 Dataset Processado

| Coluna | Tipo | Descrição |
|---|---|---|
| `incidente_id` | id | Identificador do incidente (agrupa os 20 candidatos) |
| `evento`, `data`, `atividade`, `trilha` | contexto | Sessão real afetada |
| `tipo_cenario` / `tipo_cenario_cod` | feature | Imprevisto: atraso (0), choque_sala (1), saturacao (2) |
| `sala_original`, `horario_original` | contexto | Alocação original |
| `sala`, `horario_inicio`, `horario_fim` | contexto | Opção candidata |
| `duracao_minutos` | feature | Duração da atividade |
| `capacidade_sala` | feature | Capacidade da sala candidata |
| `participantes_estimados` | feature | Público estimado |
| `fator_ocupacao_sala` | feature | Público estimado ÷ capacidade |
| `indice_sobreposicao_trilha` | feature | Sessões reais da mesma trilha em paralelo |
| `sessoes_concorrentes` | feature | Total de sessões em paralelo |
| `densidade_bloco` | feature | Sessões em paralelo ÷ nº de salas |
| `horario_pico` | feature | 1 se o início está entre 10–12h ou 14–16h |
| `hora_inicio_min` | feature | Início em minutos desde 0h |
| `deslocamento_minutos` | feature | Distância do horário original |
| `mesma_sala` | feature | 1 se usa a sala original |
| `score_viabilidade` | **alvo** | Score realizado [0–100] (simulado) |
| `viavel` | alvo binário | 1 se score ≥ 60 |

### Histórico: dataset v1

A primeira versão do dataset (cenários isolados + fórmula determinística) produzia um **alvo
degenerado**: 99,4% das instâncias tinham score 0. A causa era que a sobreposição de trilha era
contada entre 50 mil cenários sintéticos que nunca coexistiriam na mesma grade. A versão atual (v2)
corrige isso. O bruto v1 está arquivado em `s3://<bucket>/archive/v1/` e o código original em
`src/legacy/`.
