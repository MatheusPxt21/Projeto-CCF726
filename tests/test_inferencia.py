"""
Testes da camada de produção.

  * Consistência treino/produção: os atributos calculados na inferência são
    idênticos aos do dataset de treino para os mesmos candidatos.
  * Contrato da API: rotas, validação de entrada e formato da resposta.

Executar: python -m pytest -q   (requer o modelo treinado e o dataset processado)
"""
import json
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.api.app import app
from src.simulation.incident_generator import atributos_candidato, carregar_grades

EXEMPLO = os.path.join(config.ROOT, "exemplos", "requisicao_saturacao.json")
pytestmark = pytest.mark.skipif(not os.path.exists(config.MODEL_FILE), reason="modelo não treinado")


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def requisicao():
    with open(EXEMPLO, encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.skipif(not os.path.exists(config.PROCESSED_FILE), reason="dataset não gerado")
def test_atributos_iguais_aos_do_treino():
    """Recalcula os atributos de 200 candidatos do dataset com a função de produção."""
    df = pd.read_csv(config.PROCESSED_FILE).sample(200, random_state=config.RANDOM_STATE)
    grades = carregar_grades(config.BASE_EVENTS_FILE)
    for _, r in df.iterrows():
        grade = grades[(r["evento"], str(r["data"]))]
        ini = int(r["horario_original"][:2]) * 60 + int(r["horario_original"][3:5])
        alvo = next(s for s in grade if s["atividade"] == r["atividade"] and s["ini"] == ini)
        outras = [s for s in grade if s is not alvo]
        # n_salas não está no CSV: é recuperado de densidade = concorrentes / n_salas
        n_salas = round(r["sessoes_concorrentes"] / r["densidade_bloco"]) if r["densidade_bloco"] else 1
        f = atributos_candidato(alvo, outras, r["sala"], int(r["capacidade_sala"]), int(r["hora_inicio_min"]),
                                int(r["participantes_estimados"]), n_salas, r["tipo_cenario"])
        for col in config.FEATURES:
            if col == "densidade_bloco" and not r["densidade_bloco"]:
                continue
            assert f[col] == pytest.approx(r[col], abs=1e-9), (col, r["incidente_id"])


def test_saude_e_modelo(cliente):
    assert cliente.get("/saude").json() == {"status": "ok", "modelo_carregado": True}
    info = cliente.get("/modelo").json()
    assert info["features"] == config.FEATURES
    assert info["limiar_viavel"] == config.LIMIAR_VIAVEL


def test_recomendar(cliente, requisicao):
    r = cliente.post("/recomendar", json=requisicao)
    assert r.status_code == 200
    body = r.json()
    scores = [o["score_previsto"] for o in body["ranking"]]
    assert len(scores) == requisicao["top_k"]
    assert scores == sorted(scores, reverse=True)
    assert body["recomendacao"] == body["ranking"][0]
    assert all(0 <= s <= 100 for s in scores)
    assert set(body["baselines"]) == {"baseline_gulosa", "perturbacao_minima"}
    # a recomendação nunca é pior (no score previsto) que a escolha das baselines
    assert all(body["recomendacao"]["score_previsto"] >= b["score_previsto"] for b in body["baselines"].values())


def test_saturacao_respeita_slot_original(cliente, requisicao):
    body = cliente.post("/recomendar", json={**requisicao, "top_k": 50}).json()
    inc = body["incidente"]
    assert not any(o["sala"] == inc["sala_original"] and o["horario_inicio"] == inc["horario_original"]
                   for o in body["ranking"])


@pytest.mark.parametrize("alteracao, trecho", [
    ({"atividade": "Inexistente"}, "não está na grade"),
    ({"tipo": "terremoto"}, "tipo"),
    ({"top_k": 0}, "top_k"),
])
def test_entradas_invalidas(cliente, requisicao, alteracao, trecho):
    r = cliente.post("/recomendar", json={**requisicao, **alteracao})
    assert r.status_code == 422
    assert trecho in json.dumps(r.json(), ensure_ascii=False)
