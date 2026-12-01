"""Source gating for web researched shop facts."""
import io
import json
from deepseek_agent import enhance


def run():
    poi={'id':'n1','name':'Sample Cafe','coords':[-74.0,40.72],
         'category':'cafe','cuisine_names':[],'opening_hours':None,'website':None}
    plan={'budget_minutes':30,'walking_minutes':5,'remaining_minutes':25,'notice':'本地路线。','stops':[{'poi':poi,'place_info':{
        'keywords':['咖啡'],'subtype':'cafe','hours':None,'hours_source':'osm',
        'rating':None,'website':None,'sources':[]}}]}
    result={'theme_name':'咖啡','visit':{'start':'2026-12-01T12:00:00-05:00',
                                       'end':'2026-12-01T12:30:00-05:00'}}
    good='https://example.com/sample';bad='https://ratings.invalid/sample'
    message={'content':json.dumps({'places':{'n1':{
        'keywords':['手冲咖啡'],'keywords_url':good,'subtype':'咖啡馆','subtype_url':good,
        'hours':{'text':'每日 09:00–17:00','url':good},
        'rating':{'value':'4.8/5','provider':'Unknown','url':bad},
        'website':{'url':'https://sample.example','evidence_url':bad}}}}),
        'server_tool_calls':[{'calls':[{'status':'completed','sources':[{'url':good}]}]}]}
    def opener(request,timeout):return io.BytesIO(json.dumps({'choices':[{'message':message}]}).encode())
    output=enhance(result,plan,'test-key',opener=opener)
    info=output['stops'][0]['place_info']
    assert info['hours']=='每日 09:00–17:00' and info['subtype']=='咖啡馆'
    assert info['keywords']==['手冲咖啡']
    assert info['rating'] is None and info['website'] is None
    assert len(info['sources'])==3
    calls=[]
    def repair_opener(request,timeout):
        calls.append(json.loads(request.data))
        if len(calls)==1:
            web={'content':'网页找到了咖啡馆营业时间。','server_tool_calls':message['server_tool_calls']}
            return io.BytesIO(json.dumps({'choices':[{'message':web}]}).encode())
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':message['content']}}]}).encode())
    repaired=enhance(result,plan,'test-key',opener=repair_opener)
    assert len(calls)==2 and repaired['stops'][0]['place_info']['hours']=='每日 09:00–17:00'
    closed=json.loads(message['content'])
    closed['places']['n1']['hours']['open_at_visit']=False
    closed_message={**message,'content':json.dumps(closed)}
    def closed_opener(request,timeout):return io.BytesIO(json.dumps({'choices':[{'message':closed_message}]}).encode())
    excluded=enhance(result,{**plan,'walking_minutes':5,'remaining_minutes':25},'test-key',opener=closed_opener)
    assert not excluded['stops'] and excluded['walking_minutes']==0 and excluded['remaining_minutes']==30
    print('PASS web facts require returned source URLs; untrusted rating and website rejected')


if __name__=='__main__':run()
