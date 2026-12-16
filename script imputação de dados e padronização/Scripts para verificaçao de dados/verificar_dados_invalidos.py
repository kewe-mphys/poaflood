import argparse
from pathlib import Path
import numpy as np
import pandas as pd
F = pd.Timedelta('15min')
VARS = {'nivel': ('Cota_Adotada', 'Cota_Adotada_Status'), 'chuva': ('Chuva_Adotada', 'Chuva_Adotada_Status'), 'vazao': ('Vazao_Adotada', 'Vazao_Adotada_Status')}
NOME_CRITERIO = {'C1': 'C1 Faixa física', 'C2': 'C2 Congelamento', 'C3': 'C3 Pico isolado', 'C4': 'C4 Salto >= 20 cm sem reversão', 'C5': 'C5 Chuva_Adotada != variação de Chuva_Acumulada', 'C6': 'C6 Vazão fora da curva local da mesma cota', 'C7': 'C7 Status do provedor != 0'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='resultado_final_sinos2.csv')
    ap.add_argument('--saida', default='saida_invalidos')
    a = ap.parse_args()
    df = pd.read_csv(a.base, low_memory=False)
    df['dt'] = pd.to_datetime(df['Data_Hora_Medicao'])
    df = df.sort_values('dt').reset_index(drop=True)
    n = len(df)
    gap = df['dt'].diff()
    ocorr = {}

    def add(var, i, crit, texto):
        d = ocorr.setdefault((var, int(i)), {'crit': [], 'ev': []})
        if crit not in d['crit']:
            d['crit'].append(crit)
        d['ev'].append(texto)
    codigos_erro = {9999, 99999, 6553, 65535, -9999}
    for var, (col, _) in VARS.items():
        s = df[col]
        ruim = s.isin(codigos_erro) | (s < 0) | (s == 0) & (var != 'chuva')
        for i in df.index[ruim.fillna(False)]:
            add(var, i, 'C1', f'Valor {s[i]} fora da faixa física/código de erro.')
    s = df[['dt', 'Cota_Adotada']].dropna().reset_index()
    bloco = ((s['Cota_Adotada'].diff() != 0) | (s['dt'].diff() != F)).cumsum()
    for _, g in s.groupby(bloco):
        if len(g) >= 96:
            for i in g['index']:
                add('nivel', i, 'C2', f"Cota idêntica ({g['Cota_Adotada'].iloc[0]}) por {len(g)} leituras seguidas.")
    x = df['Cota_Adotada']
    prev, nxt = (x.shift(1), x.shift(-1))
    grade_ok = (gap == F) & (df['dt'].shift(-1) - df['dt'] == F)
    dx = (x - prev).abs()
    pico = grade_ok & (dx >= 15) & ((nxt - prev).abs() <= 0.35 * dx)
    picos = list(df.index[pico.fillna(False)])
    for i in picos:
        add('nivel', i, 'C3', f'Cota {prev[i]:.0f} -> {x[i]:.0f} ({x[i] - prev[i]:+.0f} cm) e voltou a {nxt[i]:.0f} cm.')
        if pd.notna(df.loc[i, 'Vazao_Adotada']):
            add('vazao', i, 'C3', f'Vazão herda o pico da cota ({prev[i]:.0f} -> {x[i]:.0f} -> {nxt[i]:.0f} cm).')
    retornos = {i + 1 for i in picos}
    for i in df.index[(dx.fillna(0) >= 20) & (gap == F)]:
        if i in picos or i in retornos:
            continue
        add('nivel', i, 'C4', f'Salto de {x[i] - prev[i]:+.0f} cm em 15 min e a cota não volta ao patamar anterior.')
    dacc = df['Chuva_Acumulada'].diff()
    ok = (gap == F) & df['Chuva_Adotada'].notna() & dacc.notna()
    difere = ok & ~np.isclose(dacc, df['Chuva_Adotada'], atol=0.05)
    for i in df.index[difere]:
        if abs(dacc[i]) >= 6000 or df.loc[i, 'Chuva_Acumulada'] == 6553 or df.loc[i - 1, 'Chuva_Acumulada'] == 6553:
            continue
        add('chuva', i, 'C5', f"Chuva_Adotada={df.loc[i, 'Chuva_Adotada']:.1f} mm; variação do acumulado={dacc[i]:.1f} mm.")
    xx = df.dropna(subset=['Cota_Adotada', 'Vazao_Adotada'])[['dt', 'Cota_Adotada', 'Vazao_Adotada']].copy()
    xx['i'] = xx.index
    base = xx.set_index('dt')
    antes = base.groupby('Cota_Adotada')['Vazao_Adotada'].rolling('45D', closed='left').median().reset_index().rename(columns={'Vazao_Adotada': 'antes'})
    inv = base[['Cota_Adotada', 'Vazao_Adotada']].iloc[::-1].copy()
    inv.index = pd.Timestamp('2000-01-01') + (inv.index.max() - inv.index)
    depois = inv.groupby('Cota_Adotada')['Vazao_Adotada'].rolling('45D', closed='left').median().reset_index().rename(columns={'Vazao_Adotada': 'depois'})
    depois['dt'] = base.index.max() - (depois['dt'] - pd.Timestamp('2000-01-01'))
    m = xx.merge(antes, on=['Cota_Adotada', 'dt'], how='left').merge(depois, on=['Cota_Adotada', 'dt'], how='left').dropna(subset=['antes', 'depois'])
    n_comparaveis = len(m)
    m = m[((m.Vazao_Adotada / m.antes - 1).abs() > 0.03) & ((m.Vazao_Adotada / m.depois - 1).abs() > 0.03)]
    for r in m.itertuples():
        add('vazao', r.i, 'C6', f'Vazão {r.Vazao_Adotada:.2f} p/ cota {r.Cota_Adotada:.0f}; mediana antes={r.antes:.2f}, depois={r.depois:.2f}.')
    for var, (col, st) in VARS.items():
        for i in df.index[df[st] == 1]:
            add(var, i, 'C7', 'Status do provedor = 1.')
    linhas = []
    for (var, i), d in ocorr.items():
        c = set(d['crit'])
        if len(c & {'C3', 'C5', 'C7'}) >= 2:
            cl = 'Inválido'
        elif 'C3' in c:
            cl = 'Suspeito'
        elif 'C7' in c:
            cl = 'Sinalizado'
        else:
            cl = 'Inconclusivo'
        col = VARS[var][0]
        linhas.append({'variavel': var, 'coluna': col, 'data_hora': df.dt[i], 'valor': df.loc[i, col], 'classificacao': cl, 'criterios': '; '.join((NOME_CRITERIO[k] for k in sorted(c))), 'evidencia': ' | '.join(dict.fromkeys(d['ev']))})
    det = pd.DataFrame(linhas)
    det['ord'] = det['variavel'].map({v: k for k, v in enumerate(VARS)})
    det = det.sort_values(['ord', 'data_hora']).drop(columns='ord').reset_index(drop=True)
    chave = det['variavel'] + det['classificacao'] + det['criterios']
    novo = (chave != chave.shift()) | (det['data_hora'].diff() != F)
    det['id_evento'] = ['EV-%04d' % k for k in novo.cumsum()]
    eventos = det.groupby('id_evento', sort=False).agg(variavel=('variavel', 'first'), classificacao=('classificacao', 'first'), criterios=('criterios', 'first'), inicio=('data_hora', 'min'), fim=('data_hora', 'max'), n_leituras=('data_hora', 'size'), valor_min=('valor', 'min'), valor_max=('valor', 'max')).reset_index()
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    det.to_csv(saida / 'invalidos_detalhe.csv', index=False, encoding='utf-8-sig')
    eventos.to_csv(saida / 'invalidos_eventos.csv', index=False, encoding='utf-8-sig')
    print(f'Base: {n:,} registros\n')
    print('Ausentes (vazios): ' + ', '.join((f'{v}={int(df[c].isna().sum())}' for v, (c, _) in VARS.items())))
    print('\nCLASSIFICAÇÃO (leituras)')
    print(pd.crosstab(det['variavel'], det['classificacao']).reindex(list(VARS)).fillna(0).astype(int).to_string())
    print(f'\nC6 (vazão x cota): {n_comparaveis:,} leituras testadas, {len(m)} divergentes dos dois lados')
    print(f'Eventos agrupados: {len(eventos)}')
    print(f'Arquivos gravados em: {saida.resolve()}')
if __name__ == '__main__':
    main()
