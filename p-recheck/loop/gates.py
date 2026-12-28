"""Advancement requires every named check, signed-off evidence hashes and all predecessors."""
import hashlib,json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
PLAN=[
 ('六角静态身份','前脸 左前 左侧 左后 车尾 右侧'),
 ('单车侧跟','轮相 悬挂 接地 车漆玻璃 快门 座舱 时序'),
 ('单车操控','急刹停稳 转向 甩尾 高速 多机同步 反打回正'),
 ('双车接触','身份 超车 并线 逼迫 侧碰与近失可辨 追尾反馈'),
 ('车损与运动耦合','分区 承力与屈服 卸载冻结 表面一致 侧碰 追尾 反事实'),
 ('结构破坏','承力结构 部件脱落 钣金 玻璃 旧伤继承 单镜可辨'),
 ('连续碰撞与翻覆','二次接触 旧伤 轮地载荷 翻滚 顶压 滑行 底盘 破坏可读'),
 ('四秒联合精修','实测三维与座舱 轮胎接触 材料外观与损伤 机位一致 双索金库与动作因果 主镜和独立机位 实拍观感'),
 ('十三秒连续动作','入场至滑停 双车松索 金库与警车 独立机位'),
 ('六十四秒追逐','剧情 动作连续 人物与车辆 声音 主镜和剪辑'),
 ('跨模板复验','冻结工艺 日间城市 连续弯道 夜间街口'),
 ('五分钟叙事','剧情因果 车辆和人物 跨镜车损 对白声音 完整片与慢放 禁止循环凑时长')
]
def digest(file):
    p=(ROOT/file).resolve()
    if not p.is_relative_to(ROOT) or not p.is_file():raise ValueError(file)
    return hashlib.sha256(p.read_bytes()).hexdigest()
def evaluate(records,verify=digest):
    out=[];parent=None
    for i,(title,checks) in enumerate(PLAN,1):
        key=f'P{i}';d=records.get(key,{})
        missing=[c for c in checks.split() if d.get('check',{}).get(c)!='pass']
        reasons=[]
        if missing:reasons.append('未通过或缺证据 '+'、'.join(missing))
        if not d.get('files') or not d.get('review') or not d.get('assets'):reasons.append('缺少审片或源媒体')
        else:
            files=d['files']
            if d['review'] not in files or not d['review'].endswith('.md') or not set(d['assets'])<=files.keys():reasons.append('复核记录未绑定')
            if len(set(d['assets']))<(6 if i==1 else 2):reasons.append('缺少独立媒体')
            if i!=1 and not (any('slow' in p for p in d['assets']) and any('slow' not in p for p in d['assets'])):reasons.append('缺少原速或慢放')
            if i!=1:
                pairs=set(d['assets'])
                def partner(path):
                    p=Path(path)
                    if p.name in ('normal.mp4','slow.mp4'):
                        return str(p.with_name('slow.mp4' if p.name=='normal.mp4' else 'normal.mp4'))
                    tag=p.stem
                    return str(p.with_name((tag[:-5] if tag.endswith('-slow') else tag+'-slow')+p.suffix))
                if any(partner(p) not in pairs for p in pairs):reasons.append('非同名原速与慢放配对')
            for p in d['assets']:
                if not p.lower().endswith(('.jpg','.png') if i==1 else '.mp4'):reasons.append('媒体类型不符')
            for p,h in files.items():
                try:
                    if verify(p)!=h:reasons.append('发生变化 '+p)
                except (ValueError,OSError):reasons.append('缺失 '+p)
        if d.get('verdict')!='pass':reasons.append('尚无整阶段通过裁定')
        if parent is not None:status='blocked'
        elif reasons:status='rework';parent=key
        else:status='passed'
        out.append(dict(phase=key,title=title,status=status,blocked_by=parent if status=='blocked' else None,reasons=reasons))
    return dict(total=len(PLAN),passed=sum(x['status']=='passed' for x in out),active=parent,remaining=sum(x['status']!='passed' for x in out),phases=out)
if __name__=='__main__':
    d=evaluate(json.loads((BASE/'decisions.json').read_text()))
    print(json.dumps(d,ensure_ascii=False,indent=2))
    if '--require-complete' in sys.argv and d['active']:sys.exit(1)
