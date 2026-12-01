"""Bounded, server-side Foursquare Places enrichment. Credentials stay in memory.

API contract: places-api.foursquare.com, version 2025-06-17. No old v2/v3 API.
Only confident matches enrich existing OSM POIs; FSQ coordinates never move them.
"""
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import json
import math
import os
import re
import threading
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from business_hours import NY, parse

BASE='https://places-api.foursquare.com/places/search'
FIELDS='fsq_place_id,name,latitude,longitude,location,hours,date_closed,date_refreshed,website,tel'
THEMES={'coffee':'coffee','art':'art gallery','food':'restaurant','books':'bookstore','shopping':'shop',
        'green':'park','museum':'museum','heritage':'historic site','market':'market','dessert':'dessert',
        'bars':'bar','vintage':'vintage shop','viewpoint':'scenic viewpoint','street_art':'public art'}
DAYS=('周一','周二','周三','周四','周五','周六','周日')


class ProviderError(Exception):
    pass


def norm(value):
    value=unicodedata.normalize('NFKD',value or '').casefold().replace('&',' and ')
    return ' '.join(re.findall(r'[a-z0-9]+',value))


def distance(a,b):
    lon,lat=a;lon2,lat2=b
    return math.hypot((lon-lon2)*111320*math.cos(math.radians((lat+lat2)/2)),(lat-lat2)*111320)


def match_places(pois,records):
    """Require similar names, nearby coordinates, consistent house numbers; reject ties."""
    proposals=[]
    for p in pois:
        pn=norm(p['name']);candidates=[]
        if not pn:continue
        for r in records:
            try:xy=(float(r['longitude']),float(r['latitude']))
            except (KeyError,TypeError,ValueError):continue
            d=distance(p['coords'],xy)
            if not math.isfinite(d) or d>100 or not r.get('fsq_place_id'):continue
            rn=norm(r.get('name'));similarity=SequenceMatcher(None,pn,rn).ratio()
            if similarity<.88:continue
            pa=norm(p.get('address'));ra=norm((r.get('location') or {}).get('address'))
            ph=re.match(r'^\d+\b',pa);rh=re.match(r'^\d+\b',ra)
            if ph and rh and ph[0]!=rh[0]:continue
            same_address=bool(pa and ra and pa==ra)
            # Chain names alone are weak evidence when entrances are close together.
            if pn in ('starbucks','dunkin','subway','mcdonald s','walgreens','cvs') and not same_address and d>25:continue
            score=similarity+.12*same_address-.0015*d
            candidates.append((score,r,d))
        candidates.sort(key=lambda v:-v[0])
        if not candidates:continue
        if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.06:continue
        score,r,d=candidates[0];proposals.append((score,p['id'],r,round(d,1)))
    matches={};used=set()
    for score,pid,r,d in sorted(proposals,key=lambda v:(-v[0],v[1])):
        if r['fsq_place_id'] in used:continue
        used.add(r['fsq_place_id']);matches[pid]={'record':r,'distance_m':d,'confidence':round(min(1,max(0,score)),3)}
    return matches


def minutes(value):
    value=str(value)
    if not re.fullmatch(r'\d{4}',value):raise ValueError('invalid time')
    h,m=int(value[:2]),int(value[2:])
    if m>59 or h>24 or h==24 and m:raise ValueError('invalid time')
    return h*60+m


def regular_periods(record):
    rows=(record.get('hours') or {}).get('regular')
    if not isinstance(rows,list) or not rows:return None
    result=[]
    try:
        for row in rows:
            day=int(row['day']);a,b=minutes(row['open']),minutes(row['close'])
            if not 1<=day<=7 or a>=1440:raise ValueError('invalid day')
            if b<=a:b+=1440
            result.append((day,a,b))
    except (KeyError,TypeError,ValueError):return None
    return result


def hours_text(record):
    periods=regular_periods(record)
    if not periods:return '营业时间待确认'
    fmt=lambda m:f'{m//60:02d}:{m%60:02d}'
    return '；'.join(f'{DAYS[d-1]} {fmt(a)}–{fmt(b%1440)}'+(' 次日' if b>=1440 else '') for d,a,b in periods)


def evaluate_hours(record,start,end):
    """Evaluate all weekly intervals, including previous-day overnights and DST.

    Never substitute open_now for a future interval. Weekly hours cannot confirm
    US public-holiday exceptions; mark such windows unknown, not open.
    """
    unknown=lambda reason:{'status':'unknown','label':'营业时间待确认','source':'foursquare','reason':reason}
    if record.get('date_closed'):
        try:closed=datetime.fromisoformat(record['date_closed'][:10]).date()
        except (ValueError,TypeError):closed=None
        if closed and closed<=start.date():
            return {'status':'closed','source':'foursquare','label':'记录为已停业','reason':'Foursquare 标记此地点已停业'}
    periods=regular_periods(record)
    if periods is None:return None  # Missing/unusable API hours: preserve OSM fallback.
    day=start.date();last=(end.astimezone(timezone.utc)-timedelta(microseconds=1)).astimezone(NY).date()
    holiday=parse('24/7; PH off',40.75,-73.99)
    while day<=last:
        if holiday is not None and str(holiday.state(datetime.combine(day,datetime.min.time(),NY)+timedelta(hours=12))[0])=='closed':
            return unknown('Foursquare 仅有每周常规时间，所选节假日的特殊时间待确认')
        day+=timedelta(days=1)
    intervals=[];day=start.date()-timedelta(days=1)
    while day<=end.date():
        midnight=datetime.combine(day,datetime.min.time(),NY)
        for dow,a,b in periods:
            if day.isoweekday()==dow:
                x,y=midnight+timedelta(minutes=a),midnight+timedelta(minutes=b)
                # Reject a nonexistent DST boundary instead of silently moving it.
                if any(t.astimezone(timezone.utc).astimezone(NY).replace(tzinfo=None)!=t.replace(tzinfo=None) for t in (x,y)):
                    return unknown('营业时间涉及夏令时跳时边界，需确认')
                intervals.append((x.astimezone(timezone.utc),y.astimezone(timezone.utc)))
        day+=timedelta(days=1)
    cursor=start.astimezone(timezone.utc);target=end.astimezone(timezone.utc)
    for a,b in sorted(intervals):
        if b<=cursor:continue
        if a>cursor:break
        cursor=max(cursor,b)
        if cursor>=target:return {'status':'open','source':'foursquare','label':'常规时间内营业 · Foursquare','basis':'weekly_schedule','reason':'按每周常规时间推算，特殊调整未确认'}
    return {'status':'closed','source':'foursquare','label':'未覆盖所选完整时段','basis':'weekly_schedule','reason':'Foursquare 常规营业时间未覆盖完整所选时段'}


class FoursquareProvider:
    def __init__(self,api_key=None,transport=None,max_requests=100):
        self._key=api_key if api_key is not None else os.environ.get('FOURSQUARE_API_KEY','')
        self._transport=transport;self._lock=threading.RLock();self._cache={};self._calls=0
        self.max_requests=max_requests;self.last_error=None

    def status(self):
        return {'provider':'foursquare','configured':bool(self._key),'state':'not_configured' if not self._key else 'error' if self.last_error else 'configured',
                'message':self.last_error or ('Foursquare 已配置，按候选片区补充营业时间' if self._key else 'Foursquare 尚未连接，当前使用 OSM 营业记录'),
                'requests_used':self._calls,'request_limit':self.max_requests,'hours_permission':'Premium hours 字段需有账户权限'}

    def _request(self,params):
        if self._transport:return self._transport(params)
        request=Request(BASE+'?'+urlencode(params),headers={'Authorization':'Bearer '+self._key,
                        'X-Places-Api-Version':'2025-06-17','Accept':'application/json','User-Agent':'PACE-course-demo/1.0'})
        try:
            with urlopen(request,timeout=5) as response:data=json.load(response)
        except HTTPError as e:
            # Provider response bodies and request headers may contain private data.
            raise ProviderError({400:'Foursquare 请求字段或参数被拒绝',401:'Foursquare Key 无效或已过期',403:'Foursquare 账户权限不足，请检查 Premium hours 字段权限',429:'Foursquare 配额或限流已触发'}.get(e.code,'Foursquare 服务暂时不可用')) from None
        except (URLError,TimeoutError,OSError,ValueError):raise ProviderError('Foursquare 暂时无法连接，继续使用 OSM 记录') from None
        if not isinstance(data,dict) or not isinstance(data.get('results'),list):raise ProviderError('Foursquare 返回格式无法识别')
        return data

    def search(self,coords,radius,query=''):
        # Serialise cache misses so concurrent identical queries are billed once.
        cache_key=(tuple(round(v,5) for v in coords),int(radius),query)
        with self._lock:
            hit=self._cache.get(cache_key)
            if hit and time.monotonic()-hit[0]<600:return hit[1]
            if not self._key:raise ProviderError('Foursquare 尚未连接')
            if self._calls>=self.max_requests:raise ProviderError('本次服务的 Foursquare 请求上限已用完，继续使用 OSM 记录')
            self._calls+=1
            params={'ll':f'{coords[1]:.5f},{coords[0]:.5f}','radius':max(100,min(100000,int(radius))),
                    'limit':50,'sort':'DISTANCE','fields':FIELDS}
            if query:params['query']=query
            try:data=self._request(params)
            except ProviderError as e:
                self.last_error=str(e);raise
            self.last_error=None
            self._cache[cache_key]=(time.monotonic(),data['results'])
            if len(self._cache)>100:self._cache.pop(next(iter(self._cache)))
            return data['results']

    def enrich(self,pois,coords,radius,theme,start,end):
        meta={'provider':'foursquare','state':'not_configured','matched':0,'hours_applied':0,'requests':0,
              'message':'Foursquare 尚未连接，当前使用 OSM 营业记录'}
        if not self._key:return {},meta
        records={};before=self._calls;failure=None
        for query in ('',THEMES[theme]):
            try:
                for r in self.search(coords,radius,query):
                    if isinstance(r,dict) and r.get('fsq_place_id'):records[r['fsq_place_id']]=r
            except ProviderError as e:failure=str(e);break
        matches=match_places(pois,list(records.values()));overrides={}
        for p in pois:
            match=matches.get(p['id'])
            if not match:continue
            record=match['record'];availability=evaluate_hours(record,start,end)
            info={k:record.get(k) for k in ('fsq_place_id','name','date_refreshed','website','tel')}
            info.update({'address':(record.get('location') or {}).get('address'),'match_distance_m':match['distance_m'],
                         'match_confidence':match['confidence'],'retrieved_at':datetime.now(timezone.utc).isoformat(),
                         'source_url':'https://foursquare.com/placemakers/review-place/'+str(record['fsq_place_id'])})
            patch={'foursquare':info}
            if availability is not None:
                patch.update({'hours':availability,'opening_hours':hours_text(record),'hours_source':'foursquare'})
            overrides[p['id']]=patch
        meta.update({'state':'partial' if failure else 'connected','message':failure or 'Foursquare 已连接；覆盖范围内的可信匹配参与片区重算',
                     'matched':len(matches),'hours_applied':sum('hours' in v for v in overrides.values()),'requests':self._calls-before,
                     'search_results':len(records),'scope':'两次附近检索，每次最多 50 条；未匹配店铺回退 OSM，不代表完整商业名录'})
        return overrides,meta
