"""Download/parse official CSRC 2021-Q3 industry snapshot for test identifiers."""
import hashlib
import json
import pickle
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
URL = 'https://www.csrc.gov.cn/csrc/c100103/c1558619/1558619/files/1638277734844_11692.pdf'
SOURCE_PAGE = 'https://www.csrc.gov.cn/csrc/c100103/c1558619/content.shtml'


def main():
    cache = HERE/'.cache'
    cache.mkdir(exist_ok=True)
    pdf = cache/'csrc_2021q3.pdf'
    if not pdf.exists():
        response = requests.get(URL, timeout=30)
        response.raise_for_status()
        pdf.write_bytes(response.content)
    text = cache/'csrc_2021q3.txt'
    subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True)
    records, industry = {}, None
    for line in text.read_text().splitlines():
        stock = re.search(r'(?<!\d)(\d{6})(?!\d)\s+(\S+)',line)
        if not stock: continue
        prefix = line[:stock.start()]
        transition = re.search(r'(?<!\d)(\d{2})(?!\d)',prefix)
        if transition: industry = transition.group(1)
        assert industry is not None
        code = stock.group(1)
        instrument = ('SH' if code.startswith(('6','9')) else 'SZ')+code
        assert instrument not in records, instrument
        records[instrument] = {'industry':industry,'name':stock.group(2)}
    with (HERE.parent/'milestone_work/data/opensource/csi300_dl_test.pkl').open('rb') as stream:
        sampler = pickle.load(stream)
    index = sampler.get_index()
    dates = index.get_level_values('datetime')
    selected = index[(dates >= '2020-07-01') & (dates <= '2022-12-31')]
    stocks = sorted(set(selected.get_level_values('instrument')))
    pd.DataFrame([{'instrument':s,'name':records.get(s,{}).get('name',''),
                   'industry':records.get(s,{}).get('industry','')} for s in stocks]).to_csv(
                       HERE/'stock_industries.csv',index=False)
    metadata = {'source':URL,'source_page':SOURCE_PAGE,'provider':'China Securities Regulatory Commission (CSRC)',
        'snapshot':'2021 Q3','publication_date':'2021-11-10',
        'retrieved_utc':datetime.now(timezone.utc).isoformat(),
        'source_pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'parsed_records':len(records),'parser':'pdftotext -layout; carry forward two-digit industry code through subsequent stock rows',
        'limitations':'Fixed 2021-Q3 classification applied retrospectively over 2020-2022, not date-by-date historical labels. Not used in features, training, neighbor construction or model selection. Missing stocks unclassified. Official public factual classification; no research code imported.'}
    (HERE/'sector_sources.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'{len(records)} official records; {sum(s in records for s in stocks)}/{len(stocks)} test identifiers matched')
    print('Unmatched:',[s for s in stocks if s not in records])


if __name__ == '__main__': main()
