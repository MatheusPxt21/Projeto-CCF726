"""
Demonstração automática: lê cenários prontos, mostra a tabela de scores e a decisão.

Para cada arquivo de cenário (exemplos/cenarios/*.json):
  1. mostra a grade do dia e o imprevisto informado;
  2. mostra a tabela das opções (sala, horário) com o score previsto pelo modelo,
     indicando também qual opção cada baseline escolheria;
  3. mostra a decisão final.

No Windows, use o atalho da raiz do projeto (dispensa ativar o venv):
    .\\demo.bat                                   todos os cenários, em sequência
    .\\demo.bat 1                                 só o cenário 1
    .\\demo.bat caminho\\meu_cenario.json         um arquivo seu
    .\\demo.bat 1 --completa                      tabela com todas as opções
    .\\demo.bat 1 --api http://127.0.0.1:8000     usa a API em vez do modelo local

O arquivo tem o mesmo formato do corpo de POST /recomendar, mais os campos
opcionais "titulo" e "descricao", usados apenas na tela.
"""
import argparse
import glob
import json
import os
import sys
import urllib.error
import urllib.request

from src import config

PASTA = os.path.join(config.ROOT, "exemplos", "cenarios")
NOMES = {"baseline_gulosa": "Gulosa", "perturbacao_minima": "Perturbação Mínima"}
TIPOS = {"atraso": "atraso", "choque_sala": "sala indisponível", "saturacao": "superlotação"}
LIMITE_API = 50  # maior top_k aceito por POST /recomendar
LARGURA = 108


def _localizar(itens: list[str]) -> list[str]:
    prontos = sorted(glob.glob(os.path.join(PASTA, "*.json")))
    if not itens:
        if not prontos:
            sys.exit(f"Nenhum cenário encontrado em {PASTA}")
        return prontos
    arquivos = []
    for item in itens:
        por_numero = [p for p in prontos if os.path.basename(p).startswith(f"{item}_")]
        if os.path.isfile(item):
            arquivos.append(item)
        elif item.isdigit() and por_numero:
            arquivos.append(por_numero[0])
        else:
            lista = "\n  ".join(os.path.basename(p) for p in prontos)
            sys.exit(f"Cenário não encontrado: {item}\nCenários prontos:\n  {lista}")
    return arquivos


def _carregar(caminho: str) -> dict:
    try:
        with open(caminho, encoding="utf-8-sig") as f:  # aceita arquivos salvos pelo Bloco de Notas
            c = json.load(f)
    except json.JSONDecodeError as e:
        sys.exit(f"{caminho}: JSON inválido na linha {e.lineno}: {e.msg}")
    faltando = [k for k in ("grade", "atividade", "tipo") if k not in c]
    if faltando:
        sys.exit(f"{caminho}: faltam os campos {faltando}")
    return c


def _via_api(url: str, c: dict, top_k: int) -> dict:
    corpo = {k: v for k, v in c.items() if k not in ("titulo", "descricao")}
    corpo["top_k"] = min(top_k, LIMITE_API)
    req = urllib.request.Request(url.rstrip("/") + "/recomendar", data=json.dumps(corpo).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"A API recusou o cenário (HTTP {e.code}): {e.read().decode('utf-8', 'replace')}")
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"Não foi possível acessar {url} ({e}).\n"
                 "Se for a AWS, confira se o Learner Lab está ligado. Sem --api, a demo roda localmente.")


def _via_modelo_local(rec, c: dict, top_k: int) -> dict:
    from src.inference.recommender import RequisicaoInvalida
    try:
        return rec.recomendar(c["grade"], c["atividade"], c["tipo"], participantes=c.get("participantes"),
                              salas_extras=c.get("salas_extras"), top_k=top_k)
    except RequisicaoInvalida as e:
        sys.exit(f"Cenário inválido: {e}")


def _mesma(a: dict, b: dict) -> bool:
    return a["sala"] == b["sala"] and a["horario_inicio"] == b["horario_inicio"]


def _linha(o: dict, escolhida_por: str) -> str:
    situacao = "viável" if o["viavel"] else "CRÍTICO"
    horario = f"{o['horario_inicio']}-{o['horario_fim']}"
    return (f"{o['posicao_no_ranking']:>3}  {o['sala'][:22]:<22} {horario:<11} {o['score_previsto']:>6.1f}  "
            f"{situacao:<8} {o['fator_ocupacao_sala']:>6.0%} {o['indice_sobreposicao_trilha']:>7} "
            f"{o['deslocamento_minutos']:>6} min  {escolhida_por}").rstrip()


def mostrar(c: dict, r: dict, linhas: int | None) -> None:
    inc = r["incidente"]
    print("\n" + "=" * LARGURA)
    print(f"CENÁRIO: {c.get('titulo', TIPOS.get(inc['tipo'], inc['tipo']))}")
    print("=" * LARGURA)

    print("\n[1] GRADE DO DIA E IMPREVISTO\n")
    for s in sorted(c["grade"], key=lambda s: (s["horario_inicio"], s["sala"])):
        marca = ">>" if s["atividade"] == c["atividade"] else "  "
        print(f" {marca} {s['horario_inicio']}-{s['horario_fim']}  {s['sala'][:18]:<18}  {s['atividade'][:70]}")
    if c.get("descricao"):
        print(f"\n  Problema: {c['descricao']}")
    print(f"  Tipo: {TIPOS.get(inc['tipo'], inc['tipo'])} | Público: {inc['participantes_estimados']} pessoas | "
          f"Duração: {inc['duracao_minutos']} min")

    if not r["recomendacao"]:
        print("\n  " + r.get("mensagem", "Nenhuma opção livre."))
        return

    ranking, base = r["ranking"], r["baselines"]
    visiveis = ranking if linhas is None else ranking[:linhas]
    print(f"\n[2] SCORES PREVISTOS PELO MODELO ({r['modelo']}): "
          f"{r['n_opcoes_avaliadas']} opções livres, {len(visiveis)} melhores na tabela\n")
    print(f"{'#':>3}  {'Sala':<22} {'Horário':<11} {'Score':>6}  {'Situação':<8} {'Ocup.':>6} "
          f"{'Trilha':>7} {'Desloc.':>10}  Escolhida por")
    print("-" * LARGURA)

    def quem(o):
        nomes = ["MODELO"] if o["posicao_no_ranking"] == 1 else []
        return " + ".join(nomes + [NOMES.get(n, n) for n, b in base.items() if _mesma(o, b)])

    for o in visiveis:
        print(_linha(o, quem(o)))
    # Escolhas das baselines que ficaram fora da parte visível da tabela (sem repetir opções)
    fora = {(b["sala"], b["horario_inicio"]): b for b in base.values()
            if not any(_mesma(b, o) for o in visiveis)}
    if fora:
        print("  ...")
    for b in sorted(fora.values(), key=lambda b: b["posicao_no_ranking"]):
        print(_linha(b, quem(b)))
    print("\n  Ocup. = público / capacidade | Trilha = sessões da mesma trilha ao mesmo tempo | "
          "Desloc. = distância\n  do horário original")

    rec = r["recomendacao"]
    print("\n[3] DECISÃO\n")
    print(f"  De:   {inc['sala_original']}, {inc['horario_original']}")
    print(f"  Para: {rec['sala']}, {rec['horario_inicio']}-{rec['horario_fim']}  "
          f"(score previsto {rec['score_previsto']:.1f}, {'viável' if rec['viavel'] else 'CRÍTICO'})")
    for nome, b in base.items():
        if _mesma(rec, b):
            print(f"  {NOMES.get(nome, nome)}: escolheria a mesma opção")
        else:
            print(f"  {NOMES.get(nome, nome)}: escolheria {b['sala']}, {b['horario_inicio']} "
                  f"(score previsto {b['score_previsto']:.1f})")
    print("\n  Obs.: todos os scores acima são previsões do próprio modelo, então a escolha dele sempre tem\n"
          "  o maior valor. Esta tela ilustra a decisão; a comparação de desempenho, feita com o score\n"
          "  realizado no simulador, está em docs/resultados_decisao.csv.")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="demo", description="Mostra a tabela de scores e a decisão para cenários prontos.")
    p.add_argument("cenarios", nargs="*", help="número do cenário (1, 2, 3) ou caminho de um JSON (padrão: todos)")
    p.add_argument("--completa", action="store_true",
                   help=f"mostra todas as opções (com --api, no máximo {LIMITE_API})")
    p.add_argument("--top", type=int, default=10, help="quantas opções mostrar na tabela (padrão: 10)")
    p.add_argument("--api", metavar="URL", help="usa a API nesse endereço em vez do modelo local")
    a = p.parse_args(argv)
    if a.top < 1:
        p.error("--top deve ser pelo menos 1")

    arquivos = _localizar(a.cenarios)
    rec = None
    if not a.api:
        from src.inference.recommender import Recomendador
        try:
            rec = Recomendador()
        except FileNotFoundError as e:
            sys.exit(str(e))
    print(f"Origem da decisão: {'API em ' + a.api if a.api else 'modelo local'}")

    top_k = 10_000 if a.completa else a.top
    for i, arq in enumerate(arquivos):
        c = _carregar(arq)
        r = _via_api(a.api, c, top_k) if a.api else _via_modelo_local(rec, c, top_k)
        mostrar(c, r, None if a.completa else a.top)
        if i < len(arquivos) - 1 and sys.stdin.isatty():
            try:
                input("\nEnter para o próximo cenário... ")
            except EOFError:  # no Windows, NUL conta como terminal mas não tem teclado
                print()


if __name__ == "__main__":
    main()
