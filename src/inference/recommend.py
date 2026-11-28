"""
CLI de recomendação — consulta o modelo persistido para um imprevisto.

Exemplos (a partir da raiz do repositório):

  # Grade real do dataset: sessão superlotada, público subiu para 140
  python -m src.inference.recommend --evento "CSBC - WIT 2025" --data 2025-07-24 \
      --atividade "Sessão Técnica 06" --tipo saturacao --participantes 140 \
      --sala-extra "Anfiteatro Central=180" --sala-extra "Sala Seminários A=60"

  # Mesma requisição enviada à API (corpo JSON idêntico ao do POST /recomendar)
  python -m src.inference.recommend --requisicao exemplos/requisicao_saturacao.json

Opções úteis: --top 5 (tamanho do ranking), --json (saída bruta),
--salvar-requisicao arq.json (exporta o corpo da requisição para usar na API).
"""
import argparse
import json
import sys

from src import config
from src.inference.recommender import Recomendador, RequisicaoInvalida


def _requisicao_do_dataset(a: argparse.Namespace) -> dict:
    with open(config.BASE_EVENTS_FILE, encoding="utf-8") as f:
        base = json.load(f)
    grade = [e for e in base if e["evento"] == a.evento and e["data"] == a.data]
    if not grade:
        dias = sorted({(e["evento"], e["data"]) for e in base})
        sys.exit("Grade não encontrada. Opções (evento, data):\n  " + "\n  ".join(map(str, dias)))
    nomes = [e["atividade"] for e in grade]
    achados = [n for n in nomes if a.atividade == n] or [n for n in nomes if a.atividade.lower() in n.lower()]
    if len(achados) != 1:
        sys.exit(f"A atividade '{a.atividade}' deve identificar exatamente uma sessão "
                 f"({len(achados)} encontradas). Sessões do dia:\n  " + "\n  ".join(nomes))
    extras = {}
    for item in a.sala_extra:
        nome, _, cap = item.rpartition("=")
        if not nome or not cap.isdigit():
            sys.exit(f"--sala-extra deve ter o formato 'Nome=capacidade' (recebido: {item!r})")
        extras[nome.strip()] = int(cap)
    campos = ("evento", "data", "horario_inicio", "horario_fim", "sala", "capacidade_sala",
              "trilha", "atividade", "participantes_estimados")
    return {"grade": [{k: e.get(k) for k in campos} for e in grade], "atividade": achados[0],
            "tipo": a.tipo, "participantes": a.participantes, "salas_extras": extras, "top_k": a.top or 5}


def _imprimir(r: dict) -> None:
    inc = r["incidente"]
    print(f"\nImprevisto: {inc['tipo']} | {inc['atividade']}")
    print(f"  Original: {inc['sala_original']} às {inc['horario_original']} "
          f"({inc['duracao_minutos']} min, público {inc['participantes_estimados']})")
    print(f"  {r['n_opcoes_avaliadas']} opções livres avaliadas em {inc['salas_consideradas']} salas | modelo: {r['modelo']}")
    if not r["recomendacao"]:
        print("  " + r.get("mensagem", "Sem recomendação."))
        return
    cab = f"  {'#':>3}  {'sala':<28} {'horário':<13} {'score':>6}  {'situação':<9} {'ocup.':>5} {'trilha':>6} {'desloc.':>7}"
    print("\nRanking do modelo:\n" + cab)

    def linha(o, rotulo=None):
        sit = "viável" if o["viavel"] else "CRÍTICO"
        pos = rotulo or f"{o['posicao_no_ranking']:>3}"
        print(f"  {pos}  {o['sala'][:28]:<28} {o['horario_inicio']}–{o['horario_fim']}  "
              f"{o['score_previsto']:>6.1f}  {sit:<9} {o['fator_ocupacao_sala']:>5.2f} "
              f"{o['indice_sobreposicao_trilha']:>6} {o['deslocamento_minutos']:>5}min")
    for o in r["ranking"]:
        linha(o)
    print("\nO que as baselines escolheriam (posição no ranking do modelo):")
    for nome, o in r["baselines"].items():
        print(f"  {nome}: #{o['posicao_no_ranking']}")
        linha(o, rotulo="   ")
    rec = r["recomendacao"]
    print(f"\n>> Recomendação: {rec['sala']}, {rec['horario_inicio']}–{rec['horario_fim']} "
          f"(score previsto {rec['score_previsto']:.1f})")


def main(argv=None):
    p = argparse.ArgumentParser(description="Recomenda a melhor realocação (sala, horário) para um imprevisto.")
    p.add_argument("--requisicao", help="arquivo JSON no formato do corpo de POST /recomendar")
    p.add_argument("--evento"), p.add_argument("--data", help="AAAA-MM-DD")
    p.add_argument("--atividade", help="nome (ou trecho único do nome) da sessão afetada")
    p.add_argument("--tipo", choices=["atraso", "choque_sala", "saturacao"], default="atraso")
    p.add_argument("--participantes", type=int, help="público atualizado (padrão: o da grade)")
    p.add_argument("--sala-extra", action="append", default=[], help="'Nome=capacidade' (repetível)")
    p.add_argument("--top", type=int, help="tamanho do ranking (padrão: 5 ou o top_k do arquivo)")
    p.add_argument("--json", action="store_true", help="imprime a resposta JSON bruta")
    p.add_argument("--salvar-requisicao", help="salva o corpo da requisição em JSON e sai")
    a = p.parse_args(argv)

    if a.requisicao:
        with open(a.requisicao, encoding="utf-8") as f:
            req = json.load(f)
    elif a.evento and a.data and a.atividade:
        req = _requisicao_do_dataset(a)
    else:
        p.error("informe --requisicao OU --evento, --data e --atividade")
    if a.top:
        req["top_k"] = a.top

    if a.salvar_requisicao:
        with open(a.salvar_requisicao, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False, indent=2)
        print(f"Requisição salva em {a.salvar_requisicao}")
        return

    try:
        r = Recomendador().recomendar(req["grade"], req["atividade"], req.get("tipo", "atraso"),
                                      participantes=req.get("participantes"),
                                      salas_extras=req.get("salas_extras"), top_k=req.get("top_k", 5))
    except RequisicaoInvalida as e:
        sys.exit(f"Requisição inválida: {e}")
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        _imprimir(r)


if __name__ == "__main__":
    main()
