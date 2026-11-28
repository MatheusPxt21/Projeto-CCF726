"""
Camada de produção — recomendação de realocação com o modelo persistido.

Fluxo de uma requisição (o que o agente do MAS envia e recebe):

  1. Entrada: a grade do dia (sessões no mesmo formato de `eventos_base_reais.json`),
     o nome da atividade afetada, o tipo de imprevisto e, opcionalmente, o público
     atualizado e salas extras disponíveis.
  2. As opções (sala, horário) livres são enumeradas com as MESMAS regras do
     gerador de dados (`listar_opcoes_livres`).
  3. Os atributos de cada opção são calculados pela MESMA função usada no
     treinamento (`atributos_candidato`), evitando divergência treino/produção.
  4. O modelo persistido (`models/best_relocation_model.joblib`) prevê o
     `score_viabilidade` de cada opção; a resposta traz o ranking, a recomendação
     e, para comparação, a escolha das baselines Gulosa e Perturbação Mínima.

Uso como biblioteca:
    from src.inference import Recomendador
    rec = Recomendador()
    resposta = rec.recomendar(grade, atividade="TP8", tipo="choque_sala")
"""
from __future__ import annotations

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from src import config
from src.baseline.greedy_baseline import escolher_gulosa, escolher_perturbacao_minima
from src.simulation.incident_generator import (TIPOS, atributos_candidato, listar_opcoes_livres,
                                               normalizar_sessao)


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


class RequisicaoInvalida(ValueError):
    """Erro de entrada do usuário (vira HTTP 422 na API)."""


class Recomendador:
    def __init__(self, caminho_modelo: str = config.MODEL_FILE):
        if not os.path.exists(caminho_modelo):
            raise FileNotFoundError(
                f"Modelo não encontrado em {caminho_modelo}. "
                "Execute antes: python -m src.models.train_evaluate")
        pacote = joblib.load(caminho_modelo)
        self.modelo = pacote["modelo"]
        self.nome = pacote["nome"]
        self.features = list(pacote["features"])
        self.limiar = float(pacote["limiar_viavel"])
        self.params = pacote.get("params", {})
        self.versoes = pacote.get("versoes", {})
        self._checar_versoes()
        faltando = set(self.features) - set(config.FEATURES)
        if faltando:
            raise ValueError(f"Modelo usa atributos desconhecidos pelo código atual: {faltando}")

    def _checar_versoes(self) -> None:
        """Modelos serializados podem mudar de comportamento entre versões das bibliotecas."""
        import importlib.metadata as md
        for pacote, versao in self.versoes.items():
            try:
                atual = md.version(pacote)
            except md.PackageNotFoundError:
                continue
            if atual != versao:
                warnings.warn(f"{pacote} {atual} difere da versão de treino ({versao}); "
                              "retreine o modelo ou instale a mesma versão.", stacklevel=3)

    def info(self) -> dict:
        return {
            "modelo": self.nome,
            "versoes_treino": self.versoes,
            "features": self.features,
            "limiar_viavel": self.limiar,
            "hiperparametros": {k: (v.item() if hasattr(v, "item") else v) for k, v in self.params.items()},
            "tipos_imprevisto": list(TIPOS),
        }

    def pontuar(self, X: pd.DataFrame) -> np.ndarray:
        """Score de viabilidade previsto (0–100) para uma tabela de atributos."""
        return np.clip(self.modelo.predict(X[self.features]), 0, 100)

    def recomendar(self, grade: list[dict], atividade: str, tipo: str, *,
                   participantes: int | None = None, salas_extras: dict[str, int] | None = None,
                   top_k: int = 5) -> dict:
        if tipo not in TIPOS:
            raise RequisicaoInvalida(f"tipo deve ser um de {list(TIPOS)}, recebido: {tipo!r}")

        sessoes = []
        for i, e in enumerate(grade):
            s = normalizar_sessao(e)
            if s is None:
                raise RequisicaoInvalida(f"sessão {i} ({e.get('atividade')!r}) tem horário inválido")
            sessoes.append(s)

        idx = [i for i, s in enumerate(sessoes) if s["atividade"] == atividade]
        if not idx:
            raise RequisicaoInvalida(f"atividade {atividade!r} não está na grade")
        if len(idx) > 1:
            raise RequisicaoInvalida(f"atividade {atividade!r} aparece {len(idx)} vezes na grade")
        alvo = sessoes[idx[0]]
        outras = [s for i, s in enumerate(sessoes) if i != idx[0]]

        salas = {s["sala"]: s["cap"] for s in sessoes}
        for nome, cap in (salas_extras or {}).items():
            salas.setdefault(nome, int(cap))
        demanda = int(participantes) if participantes else alvo["publico"]

        incidente = {
            "atividade": alvo["atividade"], "trilha": alvo["trilha"], "tipo": tipo,
            "sala_original": alvo["sala"], "horario_original": _hhmm(alvo["ini"]),
            "duracao_minutos": alvo["fim"] - alvo["ini"], "participantes_estimados": demanda,
            "salas_consideradas": len(salas),
        }
        opcoes = listar_opcoes_livres(alvo, outras, salas, tipo)
        if not opcoes:
            return {"incidente": incidente, "modelo": self.nome, "n_opcoes_avaliadas": 0,
                    "recomendacao": None, "ranking": [], "baselines": {},
                    "mensagem": "Nenhuma opção livre na grade para este imprevisto."}

        feats = pd.DataFrame([atributos_candidato(alvo, outras, sala, cap, t, demanda, len(salas), tipo)
                              for sala, cap, t in opcoes])
        dur = alvo["fim"] - alvo["ini"]
        cand = pd.DataFrame({
            "sala": [o[0] for o in opcoes],
            "horario_inicio": [_hhmm(o[2]) for o in opcoes],
            "horario_fim": [_hhmm(o[2] + dur) for o in opcoes],
        }).join(feats)
        cand["score_previsto"] = self.pontuar(cand).round(2)
        cand["viavel"] = cand["score_previsto"] >= self.limiar

        # As baselines usam as mesmas funções da avaliação offline (1 incidente).
        cand[config.GROUP] = 0
        cand["horario_original"] = _hhmm(alvo["ini"])
        cand["_idx"] = cand.index
        baselines = {
            "baseline_gulosa": int(escolher_gulosa(cand).iloc[0]),
            "perturbacao_minima": int(escolher_perturbacao_minima(cand).iloc[0]),
        }

        ordem = cand.sort_values(["score_previsto", "hora_inicio_min"], ascending=[False, True])
        ranking = [self._opcao(cand.loc[i], pos) for pos, i in enumerate(ordem.index[:top_k], start=1)]
        posicao = {i: p for p, i in enumerate(ordem.index, start=1)}
        return {
            "incidente": incidente,
            "modelo": self.nome,
            "n_opcoes_avaliadas": len(cand),
            "recomendacao": ranking[0],
            "ranking": ranking,
            "baselines": {nome: self._opcao(cand.loc[i], posicao[i]) for nome, i in baselines.items()},
        }

    @staticmethod
    def _opcao(linha: pd.Series, posicao: int) -> dict:
        return {
            "posicao_no_ranking": posicao,
            "sala": linha["sala"],
            "horario_inicio": linha["horario_inicio"],
            "horario_fim": linha["horario_fim"],
            "score_previsto": float(linha["score_previsto"]),
            "viavel": bool(linha["viavel"]),
            "capacidade_sala": int(linha["capacidade_sala"]),
            "fator_ocupacao_sala": float(linha["fator_ocupacao_sala"]),
            "indice_sobreposicao_trilha": int(linha["indice_sobreposicao_trilha"]),
            "sessoes_concorrentes": int(linha["sessoes_concorrentes"]),
            "deslocamento_minutos": int(linha["deslocamento_minutos"]),
        }
