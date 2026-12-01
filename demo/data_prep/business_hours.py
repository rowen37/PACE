"""Conservative OSM opening-hours evaluation in New York's actual timezone."""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import sys
from zoneinfo import ZoneInfo
sys.path.insert(0,'/private/tmp/pace_manhattan_deps')
from opening_hours import OpeningHours, ParserError

NY=ZoneInfo('America/New_York')


def local_datetime(value):
    result=datetime.fromisoformat(value)
    if result.tzinfo is not None:return result.astimezone(NY)
    result=result.replace(tzinfo=NY)
    if result.astimezone(timezone.utc).astimezone(NY).replace(tzinfo=None)!=result.replace(tzinfo=None):
        raise ValueError('This New York local time falls in a daylight-saving gap. Choose another time.')
    return result


def visit_window(depart_at,budget,end_at=None):
    start=datetime.now(NY).replace(second=0,microsecond=0) if depart_at in (None,'','now') else local_datetime(depart_at)
    end=local_datetime(end_at) if end_at else start+timedelta(minutes=float(budget))
    minutes=(end.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds()/60
    if not 1<=minutes<=1440:raise ValueError('Choose a visit window from 1 minute to 24 hours; for overnight visits, select the next day as the end.')
    return start,end


@lru_cache(maxsize=12000)
def parse(expression,lat,lon):
    try:return OpeningHours(expression,timezone=NY,country='US',coords=(lat,lon),auto_country=False,auto_timezone=False,max_interval_days=366)
    except (SyntaxError,ValueError,ParserError):return None


def evaluate(poi,start,end):
    expression=poi.get('opening_hours')
    if not expression:return {'status':'unknown','label':'营业时间待确认','reason':'OSM 未提供营业时间'}
    obj=parse(expression,poi['coords'][1],poi['coords'][0])
    if obj is None:return {'status':'unknown','label':'营业时间待确认','reason':'现有营业时间格式暂无法可靠解析'}
    try:
        state,comment=obj.state(start);state=str(state)
        change=obj.next_change(start)
        if state=='open' and (change is None or change>=end):
            return {'status':'open','label':'所选时段营业 · OSM记录','until':change.isoformat() if change else None,'reason':comment or None}
        if state=='unknown':return {'status':'unknown','label':'营业时间待确认','reason':comment or '当前记录未明确营业状态'}
        return {'status':'closed','label':'未覆盖所选完整时段','reason':'所选时段内有关闭时间，已从片区推荐中排除',
                'at_start':state,'next_change':change.isoformat() if change else None}
    except (ValueError,OverflowError,RuntimeError):
        return {'status':'unknown','label':'营业时间待确认','reason':'这条记录暂时无法在所选日期可靠判断'}
