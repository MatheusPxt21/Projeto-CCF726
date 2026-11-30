"""
Serviço REST do modelo de realocação (implantação / "colocar em produção").

Executar (a partir da raiz, com o venv ativo):
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

Rotas:
    GET  /saude        -> verificação de vida (o modelo está carregado?)
    GET  /modelo       -> metadados do modelo persistido (algoritmo, atributos, limiar)
    POST /recomendar   -> ranking das opções (sala, horário) para um imprevisto
    GET  /docs         -> documentação interativa (Swagger) gerada pela FastAPI

O agente do sistema multi-agente chama POST /recomendar com a grade do dia e a
atividade afetada; exemplo de corpo em exemplos/requisicao_saturacao.json.
"""
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.inference.recommender import Recomendador, RequisicaoInvalida

estado: dict = {}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    estado["rec"] = Recomendador()  # carrega o .joblib uma única vez, na subida
    yield
    estado.clear()


app = FastAPI(
    title="Recomendador de Realocação de Atividades",
    description="Prevê o score de viabilidade de opções (sala, horário) para realocar uma "
                "sessão de evento científico após um imprevisto. Projeto CCF726 / UFV.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


@app.middleware("http")
async def tempo_de_processamento(request: Request, call_next):
    """Expõe o tempo gasto no servidor, separando-o da latência de rede do cliente."""
    t0 = time.perf_counter()
    resposta = await call_next(request)
    resposta.headers["X-Tempo-Processamento-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return resposta


class Sessao(BaseModel):
    atividade: str
    sala: str
    horario_inicio: str = Field(examples=["10:40"], description="HH:MM")
    horario_fim: str = Field(examples=["12:00"], description="HH:MM")
    capacidade_sala: Optional[int] = Field(None, gt=0)
    participantes_estimados: Optional[int] = Field(None, ge=0)
    trilha: str = "Geral"
    evento: Optional[str] = None
    data: Optional[str] = None


class Requisicao(BaseModel):
    grade: list[Sessao] = Field(min_length=1, description="Sessões do dia do evento")
    atividade: str = Field(description="Nome exato da sessão afetada (deve estar na grade)")
    tipo: Literal["atraso", "choque_sala", "saturacao"] = "atraso"
    participantes: Optional[int] = Field(None, gt=0, description="Público atualizado (padrão: o da grade)")
    salas_extras: dict[str, int] = Field(default_factory=dict, description="Salas livres além das da grade")
    top_k: int = Field(5, ge=1, le=50)


@app.get("/saude")
def saude():
    return {"status": "ok", "modelo_carregado": "rec" in estado}


@app.get("/modelo")
def modelo():
    return estado["rec"].info()


@app.post("/recomendar")
def recomendar(req: Requisicao):
    try:
        return estado["rec"].recomendar(
            [s.model_dump() for s in req.grade], req.atividade, req.tipo,
            participantes=req.participantes, salas_extras=req.salas_extras, top_k=req.top_k)
    except RequisicaoInvalida as e:
        raise HTTPException(status_code=422, detail=str(e))
