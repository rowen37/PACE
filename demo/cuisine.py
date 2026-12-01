"""Small, explicit OSM cuisine vocabulary used by the walking demo."""
import re

LABELS = {
    'chinese': '中餐', 'italian': '意大利菜', 'mexican': '墨西哥菜',
    'japanese': '日料', 'american': '美式', 'indian': '印度菜',
    'thai': '泰国菜', 'korean': '韩餐', 'mediterranean': '地中海菜',
    'french': '法餐', 'vietnamese': '越南菜', 'pizza': '披萨',
    'burger': '汉堡', 'sushi': '寿司', 'seafood': '海鲜',
    'middle_eastern': '中东菜', 'turkish': '土耳其菜',
    'greek': '希腊菜', 'spanish': '西班牙菜', 'caribbean': '加勒比菜',
    'taiwanese': '台湾菜', 'ramen': '拉面', 'sandwich': '三明治',
    'vegetarian': '素食', 'vegan': '纯素', 'breakfast': '早餐',
    'diner': '美式简餐', 'bakery': '烘焙', 'ice_cream': '冰淇淋',
    'asian': '亚洲菜', 'donut': '甜甜圈', 'chicken': '鸡肉料理',
    'salad': '沙拉', 'juice': '果汁', 'bagel': '贝果',
    'coffee_shop': '咖啡',
}

FILTERS = ('chinese', 'italian', 'mexican', 'japanese', 'american',
           'indian', 'thai', 'korean', 'mediterranean', 'french',
           'vietnamese', 'pizza', 'burger', 'sushi', 'seafood')


def tokens(raw):
    return list(dict.fromkeys(
        part.strip().lower().replace(' ', '_')
        for part in re.split(r'[;,]', raw or '') if part.strip()
    ))


def names(raw):
    return [LABELS.get(t, t.replace('_', ' ').title()) for t in tokens(raw)
            if t not in ('pub', 'bar', 'restaurant')][:3]
