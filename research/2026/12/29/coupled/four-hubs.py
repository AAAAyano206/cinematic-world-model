"""Export every wheel-center displacement and the complete persistent post-contact roof history."""
import project as p
s=(p.r/'code/project.py').read_text().split("if __name__")[0]
s=s[s.index('def build'):].replace("314 if tag=='scan' else 316","339")
i=s.index('  if start[0]<i');j=s.index('  if i>start[1]')
s=s[:i]+'''  if start[0]<i<=start[0]+60:
   for wh,(x0,y0) in enumerate([(1.47,.775),(1.47,-.775),(-1.28,.775),(-1.28,-.775)]):
    c=np.array([x0,y0,-.25]);x=uv(c);u=uv(c+mount[i,wh])
    if np.linalg.norm(u-x)>.01:events.append(dict(kind='wheel',wheel=wh,token=k,frame=i,window=[a,b],xy=u.tolist(),vector=(u-x).tolist(),weight=1.))
'''+s[j:]
s=s.replace("tag=='margin'","tag=='cushion'").replace("'bridge'","'pressure'").replace("inputs/null.json","inputs/passive.json").replace("name='null'","name='passive'")
s=s.replace('steps=[13],strength=1.,bound=.40','steps=[11,12,13],strength=1.25,bound=.45')
exec(compile(s,'four-hubs','exec'),p.__dict__)
p.build('cushion')
