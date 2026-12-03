"""Mesmos24atributos lexicais; contagem de subdomínios corrigida com PSL fixa."""
from pathlib import Path
from urllib.parse import urlsplit
import tldextract
from experimento_urls import url_features as atributos_historicos
P=Path(__file__).resolve().parent
EXT=tldextract.TLDExtract(suffix_list_urls=((P/'dados/public_suffix_list.dat').as_uri(),),cache_dir=str(P/'dados/cache_psl'),include_psl_private_domains=True)
def url_features(raw):
 d=atributos_historicos(raw);s=urlsplit(raw if '://' in raw else 'https://'+raw);e=EXT(s.hostname or '')
 d['subdomains']=len(e.subdomain.split('.')) if e.subdomain else 0
 return d
