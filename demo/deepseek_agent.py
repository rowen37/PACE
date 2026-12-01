"""Optional sourced place research for a route fixed by PACE's local graph."""
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ENDPOINT = 'https://api.deepseek.com/chat/completions'
MODEL = 'deepseek-flash'
RATING_SITES={'google.com':'google','maps.google.com':'google','yelp.com':'yelp',
              'tripadvisor.com':'tripadvisor','foursquare.com':'foursquare',
              'opentable.com':'opentable'}


def local_key(root):
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if key:return key
    path = Path(root) / '.env.local'
    if not path.is_file():return ''
    for line in path.read_text().splitlines():
        if line.startswith('DEEPSEEK_API_KEY='):
            return line.partition('=')[2].strip().strip('"\'')
    return ''


def safe_url(value):
    if not isinstance(value,str) or len(value)>500:return None
    p=urlparse(value.strip())
    if p.scheme not in ('https','http') or not p.hostname or p.username or p.password:return None
    if p.hostname in ('localhost','127.0.0.1','0.0.0.0') or p.hostname.endswith('.local'):return None
    return value.strip()


def source_urls(message):
    urls=set()
    for step in message.get('server_tool_calls',[]):
        for call in step.get('calls',[]):
            for item in call.get('sources',[]) or []:
                url=safe_url(item.get('url'))
                if url:urls.add(url)
            page=call.get('page') or {}
            url=safe_url(page.get('url'))
            if url and call.get('status')=='completed':urls.add(url)
    for note in message.get('annotations',[]) or []:
        url=safe_url((note.get('url_citation') or {}).get('url'))
        if url:urls.add(url)
    return urls


def _fallback(plan, reason):
    notes={'missing_key':'Agent is not configured; showing recorded place data.',
           'auth_error':'Agent authentication failed; showing recorded place data.',
           'upstream_error':'Web research is unavailable; showing recorded place data.',
           'invalid_reply':'Web research could not be verified; showing recorded place data.'}
    return {**plan,'agent_status':reason,'notice':plan['notice']+' '+notes[reason]}


def _short(value,limit):
    return value.strip()[:limit] if isinstance(value,str) and value.strip() else None


def _json_object(content):
    try:return json.loads(content)
    except json.JSONDecodeError:
        first,last=content.find('{'),content.rfind('}')
        if first<0 or last<=first:raise
        return json.loads(content[first:last+1])


def _structured_reply(content,approved,stops,key,opener):
    """Repair a sourced but non-JSON web answer without granting it new evidence."""
    prompt={'places':stops,'web_answer':content[:7000],
            'allowed_source_urls':sorted(approved)}
    payload={'model':MODEL,'thinking':{'type':'disabled'},
             'response_format':{'type':'json_object'},'max_tokens':1500,
             'messages':[{'role':'system','content':
                 'Convert the web answer to English JSON: {"places":{"place_id":{"keywords":[],"keywords_url":null,'
                 '"subtype":null,"subtype_url":null,"hours":null,"rating":null,"website":null}}}. '
                 'Use only facts supported by web_answer and exact URLs in allowed_source_urls. Unknown fields are null.'},
                         {'role':'user','content':json.dumps(prompt,ensure_ascii=False)}]}
    request=Request(ENDPOINT,data=json.dumps(payload,ensure_ascii=False).encode(),
                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with opener(request,timeout=25) as response:
        return _json_object(json.loads(response.read())['choices'][0]['message']['content'])


def enhance(result,plan,key,opener=urlopen):
    """Research chosen stops; accept external facts only with URLs returned by web tools."""
    if not key or not plan['stops']:
        return _fallback(plan,'missing_key') if not key else plan
    all_rows=plan['stops']+plan.get('alternatives',[])
    stops=[{'id':row['poi']['id'],'name':row['poi']['name'],'address':row['poi'].get('address'),
            'coordinates':row['poi']['coords'],'category':row['poi'].get('category'),
            'cuisine':row['poi'].get('cuisines',[]),'osm_hours':row['poi'].get('opening_hours'),
            'osm_website':row['poi'].get('website')} for row in all_rows]
    system=(
        'You research place details for a Manhattan area plan. Search the web for every supplied place. '
        'Match the exact place by name, address and coordinates. Do not add places or invent facts. '
        'Return only JSON: {"places":{"place_id":{"keywords":["specific keywords"],"keywords_url":"source URL",'
        '"subtype":"specific place type","subtype_url":"source URL",'
        '"hours":{"text":"regular hours","url":"source URL","open_at_visit":null},'
        '"rating":{"value":"4.5/5","provider":"review platform","url":"source URL"},'
        '"website":{"url":"official site URL","evidence_url":"source URL"}}}}. '
        'Every external fact needs a URL returned by this search. Unknown fields must be null. '
        'Only real user ratings count; health grades and confidence scores do not. '
        'Use English for all text. Regular hours do not guarantee holiday or temporary availability.'
    )
    context={'theme':result['theme_name'],'time_budget_minutes':plan['budget_minutes'],
             'visit_start':result['visit']['start'],'visit_end':result['visit']['end'],
             'stops':stops}
    payload={'model':MODEL,'thinking':{'type':'disabled'},
             'tools':[{'type':'deepseek_web_search'},{'type':'deepseek_read_url'}],
             'max_tokens':2600,
             'messages':[{'role':'system','content':system},
                         {'role':'user','content':json.dumps(context,ensure_ascii=False)}]}
    request=Request(ENDPOINT,data=json.dumps(payload,ensure_ascii=False).encode(),
                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    try:
        with opener(request,timeout=45) as response:
            message=json.loads(response.read())['choices'][0]['message']
        approved=source_urls(message)
        try:output=_json_object(message['content'])
        except (ValueError,TypeError):output=_structured_reply(message.get('content') or '',approved,stops,key,opener)
        if not isinstance(output,dict) or not isinstance(output.get('places'),dict):
            output=_structured_reply(message.get('content') or '',approved,stops,key,opener)
        if not isinstance(output.get('places'),dict):raise ValueError('missing places')
        enriched=[];researched=0;closed_ids=set()
        for row in all_rows:
            poi=row['poi'];info={**row['place_info']};entry=output['places'].get(poi['id']) or {}
            if not isinstance(entry,dict):entry={}
            used=[]
            subtype=_short(entry.get('subtype'),70);subtype_url=safe_url(entry.get('subtype_url'))
            if subtype and subtype_url in approved:
                info['subtype']=subtype;used.append({'label':'Place type source','url':subtype_url});researched+=1
            keywords=entry.get('keywords')
            keyword_url=safe_url(entry.get('keywords_url'))
            if keyword_url in approved and isinstance(keywords,list):
                clean=[_short(v,35) for v in keywords[:3]]
                if clean and all(clean):
                    info['keywords']=clean;used.append({'label':'Description source','url':keyword_url});researched+=1
            hours=entry.get('hours') or {}
            if isinstance(hours,dict):
                url=safe_url(hours.get('url'));value=_short(hours.get('text'),120)
                if url in approved and value:
                    info['hours']=value;info['hours_source']='web';used.append({'label':'Hours source','url':url});researched+=1
                    if hours.get('open_at_visit') is False:closed_ids.add(poi['id'])
            rating=entry.get('rating') or {}
            if isinstance(rating,dict):
                url=safe_url(rating.get('url'));value=_short(rating.get('value'),20);provider=_short(rating.get('provider'),35)
                hostname=(urlparse(url).hostname or '').removeprefix('www.') if url else ''
                trusted=next((name for domain,name in RATING_SITES.items() if hostname==domain or hostname.endswith('.'+domain)),None)
                if url in approved and value and provider and trusted and trusted in provider.casefold() and re.fullmatch(r'(?:[0-5](?:\.\d)?/5|10(?:\.0)?/10|[0-9](?:\.\d)?/10)',value):
                    info['rating']={'value':value,'provider':provider,'url':url};used.append({'label':'Rating source','url':url});researched+=1
            site=entry.get('website') or {}
            if isinstance(site,dict):
                url=safe_url(site.get('url'));evidence=safe_url(site.get('evidence_url'))
                if url and evidence in approved and urlparse(url).hostname not in ('google.com','maps.google.com','yelp.com','foursquare.com'):
                    info['website']=url;used.append({'label':'Official site source','url':evidence});researched+=1
            if info.get('website') and not safe_url(info['website']):info['website']=None
            info['sources']=used
            enriched.append({**row,'place_info':info})
        enriched=[row for row in enriched if row['poi']['id'] not in closed_ids]
        stop_ids={row['poi']['id'] for row in plan['stops']}
        route=[row for row in enriched if row['poi']['id'] in stop_ids]
        alternatives=[row for row in enriched if row['poi']['id'] not in stop_ids]
        title=f"{result['theme_name']} · {plan['budget_minutes']:g} min area plan"
        summary='Explore these nearby places at your own pace.' if route else 'No suitable stop was confirmed for this time. Try another time or theme.'
        closed_note=f' Web sources indicate {len(closed_ids)} places closed during the selected window; removed from plan.' if closed_ids else ''
        return {**plan,'mode':'deepseek_web','model':MODEL,'agent_status':'ok',
                'title':title,'summary':summary,'stops':route,'alternatives':alternatives,
                'walking_minutes':plan['walking_minutes'] if route else 0,
                'remaining_minutes':plan['remaining_minutes'] if route else plan['budget_minutes'],
                'notice':plan['notice']+f' Agent added {researched} sourced facts; confirm temporary hours before visiting.'+closed_note}
    except HTTPError as error:
        return _fallback(plan,'auth_error' if error.code in (401,403) else 'upstream_error')
    except (URLError,TimeoutError,OSError):return _fallback(plan,'upstream_error')
    except (ValueError,KeyError,IndexError,TypeError):return _fallback(plan,'invalid_reply')


def refine(result,plan,instruction,key,opener=urlopen):
    """Let the agent revise the plan using only POIs inside the selected area."""
    if not key:return _fallback(plan,'missing_key')
    candidates=result['pois']
    selected=sorted(candidates,key=lambda p:(p['hours']['status']!='open',
                                           result['theme'] not in p['themes'],p['name']))[:90]
    rows=[{'id':p['id'],'name':p['name'],'type':p.get('category'),
           'function':p['function'],'cuisine':p.get('cuisine_names',[]),
           'hours':p.get('opening_hours'),'status':p['hours']['status']} for p in selected]
    system=('You are a local citywalk agent. Reply in English. Follow the user’s new instruction freely. '
            'Choose and order places only from the supplied selected area. '
            'The ids array is the actual sequence; alternative_ids are choices that replace a food stop, not additional stops. '
            'If the user asks for several food choices, list one food place in ids and put other food choices in alternative_ids. '
            'Only put several food places in ids if the user explicitly asks to visit several restaurants. '
            'Use the supplied function and type to identify places. A name mentioning books does not make a cafe a bookshop. '
            'If the user requests a bookshop and no candidate has function=books, state that no bookshop is available in this area; do not substitute a cafe. '
            'If any requested place type is absent, say so honestly in the summary. Do not invent facts. '
            'Return JSON: {"title":"...","summary":"...","ids":["place id",...],"alternative_ids":["food place id",...]}.' )
    payload={'model':MODEL,'thinking':{'type':'disabled'},'response_format':{'type':'json_object'},
             'max_tokens':1000,'messages':[{'role':'system','content':system},
                 {'role':'user','content':json.dumps({'instruction':instruction,'area':result['title'],
                   'budget_minutes':result['budget'],'previous_ids':[s['poi']['id'] for s in plan['stops']],
                   'available_functions':sorted({p['function'] for p in candidates}),
                   'candidates':rows},ensure_ascii=False)}]}
    request=Request(ENDPOINT,data=json.dumps(payload,ensure_ascii=False).encode(),
                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    try:
        with opener(request,timeout=35) as response:
            output=_json_object(json.loads(response.read())['choices'][0]['message']['content'])
        allowed={p['id']:p for p in candidates};seen=set();chosen=[]
        for id in output.get('ids',[]):
            if id in allowed and id not in seen:chosen.append(allowed[id]);seen.add(id)
        if not chosen:raise ValueError('no place ids')
        alternative_pois=[]
        for id in output.get('alternative_ids',[]):
            if id in allowed and id not in seen and allowed[id]['function']=='food':
                alternative_pois.append(allowed[id]);seen.add(id)
        def row(p):
            return {'poi':p,'walk_minutes':None,'remaining_minutes':None,
                'place_info':{'keywords':(p.get('cuisines') or [p['function']])[:3],
                  'subtype':p.get('category','').replace('_',' '),'hours':p.get('opening_hours'),
                  'hours_source':p.get('hours_source','osm'),'rating':None,
                  'website':safe_url(p.get('website')),'sources':[]}}
        return {**plan,'mode':'agent_refined','agent_status':'ok','title':_short(output.get('title'),70) or 'Updated area plan',
                'summary':_short(output.get('summary'),500) or 'Updated for your request.',
                'stops':[row(p) for p in chosen],'alternatives':[row(p) for p in alternative_pois],
                'walking_minutes':None,'remaining_minutes':None,
                'notice':'Agent revised this plan within the selected area. Travel times have not been recalculated.'}
    except (HTTPError,URLError,TimeoutError,OSError,ValueError,KeyError,IndexError,TypeError):
        return _fallback(plan,'invalid_reply')
