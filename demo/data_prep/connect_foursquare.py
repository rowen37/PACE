"""Connect a key to the running local demo without putting it in a file/history."""
import argparse
from getpass import getpass
import json
import os
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8795)
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('请选择有效的本地端口')
    key=os.environ.get('FOURSQUARE_API_KEY') or getpass('Foursquare API Key（输入隐藏，仅保留在服务内存）: ')
    base=f'http://127.0.0.1:{args.port}'
    request=Request(base+'/api/providers/foursquare',data=json.dumps({'api_key':key.strip()}).encode(),
                    headers={'Content-Type':'application/json','Origin':base},method='POST')
    try:
        with urlopen(request,timeout=15) as response:result=json.load(response)
    except HTTPError as e:
        try:message=json.load(e).get('error','连接失败')
        except ValueError:message='连接失败，请确认本地服务已更新'
        raise SystemExit(message)
    except (URLError,TimeoutError):raise SystemExit('无法连接本地 PACE 服务，请先启动 demo/serve.py')
    print('Foursquare 认证和营业时间字段请求已通过。刷新 PACE 即可重新推荐。')
    print('Key 仅保留在当前服务内存，重启服务后需要重新连接。')
