import requests, pandas as pd
resp = requests.get('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies', headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
dfs = pd.read_html(resp.text)
found = [df for df in dfs if 'Symbol' in df.columns]
print('SUCCESSO: ' + str(len(found[0]['Symbol'].tolist()))) if found else print('FALLITO')
