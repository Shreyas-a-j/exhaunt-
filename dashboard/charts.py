"""Interactive charts of saved arrays; no cleaning, detection or ranking here."""
import numpy as np
import pandas as pd

from . import data_access as da

COLOURS = ['#2876b8','#cc7c19','#319283','#9b6989']


def base(height=290, zoom=False):
    spec = {'height':height, 'width':'container', 'config':{'view':{'stroke':None},
        'axis':{'labelFontSize':12,'titleFontSize':12,'gridOpacity':.15}}}
    if zoom:
        spec['params'] = [{'name':'zoom','select':{'type':'interval','encodings':['x','y']},'bind':'scales'}]
    return spec


def values(frame):
    clean = frame.replace([np.inf,-np.inf],np.nan)
    return clean.astype(object).where(pd.notna(clean),None).to_dict('records')


def signal(curve, stage):
    if stage == 'input':
        frame = pd.DataFrame({'time':curve.get('time_in',curve['time']),
                              'flux':curve.get('flux_in',curve['flux_raw'])})
        codes = np.asarray(curve.get('stage',np.zeros(len(frame))),int)
        frame['status'] = np.choose(np.clip(codes,0,2),['Retained','Quality / invalid drop','Clipped bright outlier'])
        colour = {'field':'status','type':'nominal','scale':{
            'domain':['Retained','Quality / invalid drop','Clipped bright outlier'],
            'range':['#2876b8','#8993a3','#d48a24']},'title':None}
    else:
        frame = pd.DataFrame({'time':curve['time'], 'flux':curve['flux_flat' if stage=='flat' else 'flux_raw']})
        frame['status'] = 'Flattened' if stage=='flat' else 'Screened raw'
        colour = {'value':'#319283' if stage=='flat' else '#2876b8'}
    enc = {'x':{'field':'time','type':'quantitative','title':'Time (days)','scale':{'zero':False}},
           'y':{'field':'flux','type':'quantitative','title':'Relative brightness','scale':{'zero':False}},
           'color':colour,'tooltip':[{'field':'time','format':'.5f'},{'field':'flux','format':'.6f'},{'field':'status'}]}
    marks = [{'data':{'values':values(frame)},'mark':{'type':'point','aria':False,'size':12,'opacity':.55,'clip':True},'encoding':enc}]
    if stage == 'input':
        marks[0]['encoding']['shape'] = {'field':'status','type':'nominal','scale':{
            'domain':['Retained','Quality / invalid drop','Clipped bright outlier'],
            'range':['circle','cross','triangle-up']},'legend':{'orient':'top','title':None,'columns':1,'labelLimit':220}}
        missing = frame[np.isfinite(frame.time)&~np.isfinite(frame.flux)].copy()
        marks.append({'data':{'values':values(missing)},'mark':{'type':'tick','color':'#8993a3','size':10},
                      'encoding':{'x':enc['x'],'y':{'datum':1.},'tooltip':{'value':'Invalid brightness · axis marker only'}}})
    if stage == 'screened' and 'trend' in curve:
        trend = pd.DataFrame({'time':curve['time'],'flux':curve.get('trend',np.ones(len(curve['time'])))})
        marks.append({'data':{'values':values(trend)},'mark':{'type':'line','color':'#d48a24','strokeWidth':2,'clip':True},
                      'encoding':{'x':enc['x'],'y':enc['y'],'tooltip':[{'field':'time'},{'field':'flux','title':'Wotan trend'}]}})
    marks[0]['params'] = base(zoom=True)['params']
    return {**base(290),'layer':marks}


def folded(curve, candidate, close=True):
    period, duration = float(candidate['period']),float(candidate['duration'])
    phase, flux = da.fold(curve['time'],curve['flux_flat'],period,candidate['t0'])
    half = min(.5,max(.02,3*duration/period)) if close else .5
    valid = np.isfinite(phase)&np.isfinite(flux)&(np.abs(phase)<=half)
    frame = pd.DataFrame({'phase':phase[valid],'flux':flux[valid]})
    edges = np.linspace(-half,half,81)
    bins = np.digitize(frame.phase,edges)-1
    binned = []
    for i in range(80):
        sample = frame.flux[bins==i]
        if len(sample):
            binned.append({'phase':float((edges[i]+edges[i+1])/2),'flux':float(sample.mean()),'points':len(sample)})
    x = {'field':'phase','type':'quantitative','title':'Phase · transit centre = 0', 'scale':{'domain':[-half,half]}}
    y = {'field':'flux','type':'quantitative','title':'Relative brightness','scale':{'zero':False}}
    spec = {**base(320),'layer':[
        {'data':{'values':[{'lo':-.5*duration/period,'hi':.5*duration/period}]},'mark':{'type':'rect','opacity':.16,'color':'#d48a24'},
         'encoding':{'x':{'field':'lo','type':'quantitative'},'x2':{'field':'hi'}}},
        {'data':{'values':values(frame)},'mark':{'type':'point','aria':False,'size':10,'opacity':.28,'color':'#9b6989','clip':True},
         'encoding':{'x':x,'y':y,'tooltip':[{'field':'phase'},{'field':'flux'}]}},
        {'data':{'values':binned},'mark':{'type':'line','point':True,'color':'#9b437b','strokeWidth':2,'clip':True},
         'encoding':{'x':x,'y':y,'tooltip':[{'field':'phase'},{'field':'flux'},{'field':'points'}]}}]}
    spec['layer'][1]['params'] = base(zoom=True)['params']
    return spec


def retention(curve):
    if not da.has_level_strip(curve):
        return None
    c = da.level_counts(curve)
    rows = [{'stage':label,'points':count} for label,count in [
        ('Input',c['n_in']),('Quality drops',c['n_quality']),('Invalid rows',c['n_nan']),
        ('Bright outliers',c['n_clipped']),('Retained',c['n_kept'])]]
    return {**base(170),'data':{'values':rows},'mark':{'type':'bar','cornerRadiusEnd':3},'encoding':{
        'y':{'field':'stage','type':'nominal','sort':None,'title':None},
        'x':{'field':'points','type':'quantitative','title':'Measurements'},
        'color':{'field':'stage','scale':{'range':['#2876b8','#8993a3','#b7bdc8','#d48a24','#319283']},'legend':None},
        'tooltip':[{'field':'stage'},{'field':'points'}]}}


def spectrum(curve, candidate):
    p, power = np.asarray(curve.get('periods',[])),np.asarray(curve.get('power',[]))
    if len(p)!=len(power) or not len(p):
        return None
    data = pd.DataFrame({'period':p,'power':power})
    spec = {**base(280),'layer':[
        {'data':{'values':values(data)},'mark':{'type':'line','color':'#2876b8','strokeWidth':1,'clip':True},'encoding':{
            'x':{'field':'period','type':'quantitative','title':'Trial period (days)','scale':{'zero':False}},
            'y':{'field':'power','type':'quantitative','title':'Saved search strength','scale':{'zero':False}},
            'tooltip':[{'field':'period','format':'.6f'},{'field':'power','format':'.3f'}]}},
        {'data':{'values':[{'period':candidate['period']}]},'mark':{'type':'rule','color':'#d48a24','strokeDash':[5,4]},
         'encoding':{'x':{'field':'period','type':'quantitative'}}}]}
    spec['layer'][0]['params'] = base(zoom=True)['params']
    return spec


def metric_bars(comparison):
    rows = []
    for method,name in [('tls_gp','TLS + GP'),('bls','Standard BLS')]:
        for key,title in [('period_search_recovery','Known planets: period found'),
                          ('recall','Known planets: accepted at 1% FAP'),('aligned_recovered_at_1pct_fap','Injected period + phase'),
                          ('held_out_false_alarm','Held-out noise alarms'),('eb_rejected','Binary rejection'),
                          ('quiet_false_alarm','Observed quiet-star alarms')]:
            metric = comparison.get('methods',{}).get(method,{}).get(key,{})
            if metric.get('value') is not None and metric.get('n',0)>0:
                rows.append(dict(method=name,measure=title,value=100*metric['value'],
                    lo=100*metric['ci'][0],hi=100*metric['ci'][1],count=f"{metric['k']}/{metric['n']}"))
    y = {'field':'measure','type':'nominal','title':None,'sort':None,'axis':{'labelLimit':220}}
    offset = {'field':'method','type':'nominal'}
    colour = {'field':'method','scale':{'domain':['TLS + GP','Standard BLS'],'range':['#2876b8','#d48a24']},'title':None}
    return {**base(440),'data':{'values':rows},'layer':[
        {'mark':{'type':'bar','cornerRadiusEnd':2},'encoding':{'y':y,'yOffset':offset,
         'x':{'field':'value','type':'quantitative','title':'Percent','scale':{'domain':[0,100]}},
         'color':colour,'tooltip':[{'field':'method'},{'field':'measure'},{'field':'count'},
            {'field':'value'},{'field':'lo','title':'95% lower'},{'field':'hi','title':'95% upper'}]}},
        {'mark':{'type':'rule','color':'#8993a3','strokeWidth':2},'encoding':{
         'y':y,'yOffset':offset,'x':{'field':'lo','type':'quantitative'},'x2':{'field':'hi'}}}]}


def null_histogram(table, threshold):
    if table is None or not {'statistic_top','sde_top'}.intersection(table.columns):
        return None
    column = 'statistic_top' if 'statistic_top' in table else 'sde_top'
    frame = table[[column]].rename(columns={column:'statistic'}).copy()
    frame['split'] = table['split'] if 'split' in table else 'Calibration'
    layers = [{'data':{'values':values(frame)},'mark':{'type':'bar','opacity':.55},'encoding':{
        'x':{'field':'statistic','type':'quantitative','bin':{'maxbins':45},'title':'Null search statistic'},
        'y':{'aggregate':'count','type':'quantitative','title':'Noise simulations'},
        'color':{'field':'split','scale':{'range':['#2876b8','#d48a24']},'title':'Split'},
        'tooltip':[{'field':'split'},{'aggregate':'count','title':'Simulations'}]}}]
    if threshold is not None and np.isfinite(threshold):
        layers.append({'data':{'values':[{'threshold':threshold}]},'mark':{'type':'rule','color':'#9b437b','strokeWidth':2},
                       'encoding':{'x':{'field':'threshold','type':'quantitative'},'tooltip':{'field':'threshold'}}})
    return {**base(),'layer':layers}


def vetting(candidate):
    rows=[]
    for name,entry in (candidate.get('flags') or {}).items():
        entry=entry or {}
        status=('Not evaluated' if not entry or str(entry.get('note','')).lower()=='not evaluated'
                else 'Flag raised' if entry.get('flag') else 'No flag raised')
        rows.append(dict(check=name.replace('_',' '),result=status,severity=entry.get('severity','unknown'),
                         value=entry.get('value'),threshold=entry.get('threshold'),note=entry.get('note','')))
    if not rows:
        return None
    return {**base(250),'data':{'values':rows},'mark':{'type':'point','filled':True,'size':125},'encoding':{
        'x':{'field':'result','type':'nominal','title':'Recorded outcome','sort':['No flag raised','Flag raised','Not evaluated']},
        'y':{'field':'check','type':'nominal','title':None,'sort':None},
        'color':{'field':'result','scale':{'domain':['No flag raised','Flag raised','Not evaluated'],
                  'range':['#2876b8','#cc7c19','#8993a3']},'legend':None},
        'shape':{'field':'result','scale':{'range':['circle','triangle-up','cross']},'legend':None},
        'tooltip':[{'field':key} for key in ['check','result','severity','value','threshold','note']]}}
