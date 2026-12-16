import argparse
from pathlib import Path
import numpy as np
import pandas as pd
VARIAVEIS_PADRAO = {'nivel': 'Cota_Adotada', 'chuva': 'Chuva_Adotada', 'vazao': 'Vazao_Adotada'}
VARIAVEIS_EXTRAS = {'pressao': 'Pressao_Atmosferica', 'temperatura_agua': 'Temperatura_Agua', 'temperatura_interna': 'Temperatura_Interna'}

def ler_base(caminho):
    df = pd.read_csv(caminho, low_memory=False)
    df['dt'] = pd.to_datetime(df['Data_Hora_Medicao'])
    df = df.sort_values('dt').reset_index(drop=True)
    df['dia'] = df['dt'].dt.normalize()
    return df

def achar_lacunas(df, coluna, freq, limite_h):
    ini_serie, fim_serie = (df['dt'].min(), df['dt'].max())
    v = df.loc[df[coluna].notna(), 'dt'].reset_index(drop=True)
    lacunas = []
    if v.empty:
        return [(ini_serie, fim_serie, 'Variável sem dados na base')]
    if v.iloc[0] > ini_serie:
        ini, fim = (ini_serie, v.iloc[0] - freq)
        dur_h = (fim - ini + freq) / pd.Timedelta(hours=1)
        tipo = 'Anterior ao primeiro dado' if dur_h >= limite_h else 'Medição ausente'
        lacunas.append((ini, fim, tipo))
    salto = v.diff()
    for i in np.where(salto > freq)[0]:
        lacunas.append((v[i - 1] + freq, v[i] - freq, 'Medição ausente'))
    if v.iloc[-1] < fim_serie:
        lacunas.append((v.iloc[-1] + freq, fim_serie, 'Medição ausente'))
    return lacunas

def classificar(tipo, dur_h, limite_h):
    if tipo in ('Variável sem dados na base', 'Anterior ao primeiro dado'):
        return tipo
    return 'Curto período' if dur_h <= limite_h else 'Longo período'

def acao_sugerida(classe, variavel):
    if classe == 'Variável sem dados na base':
        return 'Buscar outra fonte de dados'
    if classe == 'Anterior ao primeiro dado':
        return 'Decisão de escopo: não imputar; treinar a partir do 1º dado ou buscar outra fonte'
    if classe == 'Curto período':
        return 'Investigar recuperação na fonte' if variavel == 'chuva' else 'Candidata à interpolação (com flag)'
    return 'Exige outra fonte de dados (não interpolar)'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='resultado_final_sinos2.csv')
    ap.add_argument('--limite-horas', type=float, default=24.0, help='limite entre curto e longo período')
    ap.add_argument('--saida', default='saida_dias_faltantes')
    ap.add_argument('--todas', action='store_true', help='inclui pressão e temperaturas')
    args = ap.parse_args()
    variaveis = dict(VARIAVEIS_PADRAO)
    if args.todas:
        variaveis.update(VARIAVEIS_EXTRAS)
    df = ler_base(args.base)
    freq = df['dt'].diff().dropna().mode().iloc[0]
    esperado_dia = int(pd.Timedelta(days=1) / freq)
    print(f"Base: {len(df):,} registros, {df['dt'].min()} a {df['dt'].max()}")
    print(f'Frequência (moda): {freq} -> {esperado_dia} leituras esperadas por dia')
    print(f'Limite curto/longo: {args.limite_horas} h\n')
    dias = pd.date_range(df['dia'].min(), df['dia'].max(), freq='D')
    registros_dia = df.groupby('dia').size().reindex(dias, fill_value=0)
    linhas_intervalos, linhas_dias = ([], [])
    contador = 0
    for var, col in variaveis.items():
        lac = achar_lacunas(df, col, freq, args.limite_horas)
        ini_arr = np.array([np.datetime64(a) for a, _, _ in lac])
        ids = []
        for ini, fim, tipo in lac:
            contador += 1
            dur_h = (fim - ini + freq) / pd.Timedelta(hours=1)
            classe = classificar(tipo, dur_h, args.limite_horas)
            lid = f'INT-{contador:04d}'
            ids.append(lid)
            linhas_intervalos.append({'id_intervalo': lid, 'variavel': var, 'coluna': col, 'tipo_lacuna': tipo, 'inicio_lacuna': ini, 'fim_lacuna': fim, 'duracao_horas': round(dur_h, 2), 'classificacao': classe, 'acao_sugerida': acao_sugerida(classe, var), 'dias_sem_valor': 0})
        validos_dia = df.groupby('dia')[col].count().reindex(dias, fill_value=0)
        for dia in validos_dia[validos_dia == 0].index:
            i = np.searchsorted(ini_arr, np.datetime64(dia + pd.Timedelta(days=1) - freq), side='right') - 1
            ini, fim, tipo = lac[i]
            assert fim >= dia, f'dia {dia} não está dentro de nenhuma lacuna ({var})'
            reg = int(registros_dia[dia])
            linhas_dias.append({'variavel': var, 'coluna': col, 'dia_faltante': dia.date(), 'situacao_encontrada': 'Sem registros' if reg == 0 else 'Valores totalmente ausentes', 'registros_no_dia': reg, 'valores_validos_no_dia': 0, 'id_intervalo': ids[i]})
            linhas_intervalos[-len(lac) + i]['dias_sem_valor'] += 1
    intervalos = pd.DataFrame(linhas_intervalos)
    detalhe = pd.DataFrame(linhas_dias)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    detalhe.to_csv(saida / 'dias_faltantes_detalhe.csv', index=False, encoding='utf-8-sig')
    intervalos.to_csv(saida / 'intervalos_lacunas.csv', index=False, encoding='utf-8-sig')
    print('RESUMO POR VARIÁVEL')
    for var in variaveis:
        iv = intervalos[intervalos.variavel == var]
        n_dias = int((detalhe.variavel == var).sum()) if len(detalhe) else 0
        cont = iv.classificacao.value_counts().to_dict()
        print(f'  {var:20s} dias sem valor: {n_dias:5d} | lacunas: {len(iv):4d} | {cont}')
    print(f'\nArquivos gravados em: {saida.resolve()}')
if __name__ == '__main__':
    main()
